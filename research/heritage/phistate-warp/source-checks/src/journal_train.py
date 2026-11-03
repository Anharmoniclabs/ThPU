"""Resumable, identity-bound PhiState training journal. Parent is always read only."""
import argparse
from collections import Counter
import contextlib
import gc
import json
import math
from pathlib import Path
import signal
import time
import uuid

import torch
from a100_run_guard import guarded_run
from chat_recovery_data import sha, TEMPLATE
from chat_recovery_train import atomic_json
from data_mixture_comparison import _fixed_json
from dolly_extra import add_dolly
from journal_data import inputs,plan,examples_at,shaobj,PARENT_SHA,TOKEN_SHA,BASE_ID,HF_ID
from journal_state import restore_progress,save
from journal_eval import evaluate,final_decision,export_candidate,replay_metrics,verify_dev_cohort
from warp_gate import parity_and_timing,restore
from warp_update import update

HERE=Path(__file__).resolve().parent


@contextlib.contextmanager
def stop_signals():
    flag={"stop":False}
    def stop(sig,frame):
        flag["stop"]=True
        print("Stop requested. Finishing the optimizer update and verifying a checkpoint.",flush=True)
    saved={s:signal.signal(s,stop) for s in (signal.SIGINT,signal.SIGTERM)}
    try:yield flag
    finally:
        for s,fn in saved.items():signal.signal(s,fn)


def verify_parent(parent):
    checks=[parent["format"]=="PhiStateMoE-v1",parent["training_stage"]=="chat_recovery_v1",
            parent["pretrain_step"]==65000,parent["sft_steps"]==4000,
            parent["source_sha256"]!="",parent["tokenizer_sha256"]==TOKEN_SHA,
            parent["sft_data_fingerprint"]==HF_ID,parent["data_fingerprint"]==BASE_ID,
            parent["train_args"]["optimizer"]=="adafactor",parent["config"]["vocab"]==8192,
            parent["chat_template"]==TEMPLATE,"optimizer_state" in parent]
    if not all(checks):raise ValueError("Parent architecture/tokenizer/optimizer/lineage mismatch")


def run(args):
    root=Path(args.root).resolve()
    if not root.is_dir():raise FileNotFoundError(f"Missing PhiState Drive project: {root}")
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("This training profile needs a GPU. Select an A100 and reconnect.")
    if args.device=="cuda" and "A100" not in torch.cuda.get_device_name():
        print("Alternate GPU; label all speed results separately:",torch.cuda.get_device_name())
    if args.updates<1 or args.save_every<1 or args.repeats<1 or args.pause_after<0:
        raise ValueError("Invalid training budget")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    name=f"{args.profile}_{args.updates if args.profile=='balanced' else 'pass'}_s{args.seed}_d{int(args.dolly)}_{args.policy}"
    out=root/"phistate_warp_hf_v1"/name;out.mkdir(parents=True,exist_ok=True)
    cache=Path(args.local_cache).resolve()/name;cache.mkdir(parents=True,exist_ok=True)
    if cache==root or root in cache.parents:raise ValueError("Local checkpoint staging must be outside Drive")
    print("OUTPUT",out,"| safe STOP file:",out/"STOP",flush=True)
    print("SOURCE",root/"coherence_execution_v1/source.pt",flush=True)
    with guarded_run(out,recover=args.recover) as owner:
        if (out/"STOP").exists():
            print("Paused: STOP marker exists. Remove only this marker to resume.");return
        data=inputs(root,cache,out)
        verify_dev_cohort(data)
        data["extra"]=add_dolly(data,cache) if args.dolly else {}
        schedule=plan(data["counts"],args.profile,args.updates,args.seed)
        total=math.ceil(len(schedule)/4)
        request=dict(version="phistate-warp-hf-v1",source=PARENT_SHA,tokenizer=TOKEN_SHA,hf=HF_ID,base=BASE_ID,
                     seed=args.seed,profile=args.profile,plan_sha256=shaobj(schedule),planned_updates=total,
                     extra=data["extra"],source_counts=data["counts"],policy=args.policy,dtype="fp32",
                     software={p.name:sha(p) for p in sorted(HERE.glob("*.py"))},
                     controls_sha256=sha(HERE/"controls.json"),weights="equal examples, mean supervised tokens per example",
                     optimizer="restored parent Adafactor including optimizer state and learning rate",
                     torch_version=str(torch.__version__),cuda_build=torch.version.cuda,
                     device=torch.cuda.get_device_name() if args.device=="cuda" else "CPU")
        _fixed_json(out/"request.json",request)
        signature=shaobj(request)
        budget=Counter(k for k,i in schedule)
        print("Planned update count:",total,"| example/window visits:",dict(budget),flush=True)
        # Save reproducibility files once. Exclude evaluation messages and raw data.
        src=out/"run_sources";src.mkdir(exist_ok=True)
        for f in [*HERE.glob("*.py"),HERE/"controls.json"]:
            if not (src/f.name).exists():(src/f.name).write_bytes(f.read_bytes())
            if sha(src/f.name)!=sha(f):raise RuntimeError("Archived source mismatch: "+f.name)
        _fixed_json(out/"data_manifest.json",dict(hf_manifest=data["manifest"],extra=data["extra"],
                    base_manifest_sha256=sha(root/"corpus_repaired_v1/manifest.json"),
                    visits=dict(budget),train_schedule_sha256=request["plan_sha256"]))
        parent=torch.load(data["parent"],map_location="cpu",weights_only=True)
        verify_parent(parent)
        start,slot,latest=restore_progress(out,signature)
        report_file=out/"report.json"
        if report_file.exists():
            prev=json.loads(report_file.read_text())
            if prev["signature"]!=signature:raise RuntimeError("Report identity mismatch")
            if prev["status"]=="complete" and not (args.open_final and prev["decision"]["status"]=="dev_passed_final_unopened"):
                model_dir=Path(prev["inference_folder"])
                if sha(model_dir/"candidate.pt")!=json.loads((model_dir/"model_card.json").read_text())["candidate_sha256"]:
                    raise RuntimeError("Exported checkpoint checksum changed")
                print("Already complete:",prev["decision"]["status"],"|",model_dir);return prev
        if start<total:
            # Same genuine training rows for both arms. This is disposable and never changes parent.
            group_count=total
            get=lambda j:examples_at(data,schedule,(j%group_count)+1,args.device)
            gate=parity_and_timing(parent,get,args.device,args.repeats)
            gate.update(signature=signature,torch=str(torch.__version__),hardware=(
                torch.cuda.get_device_name() if args.device=="cuda" else "CPU"),cuda_build=torch.version.cuda)
            gp=out/("warp_gate_"+uuid.uuid4().hex[:12]+".json");atomic_json(gp,gate)
            print("WARP parity PASS | throughput ratio",round(gate["throughput_ratio"],3),
                  "| 10% speed gate",gate["speed_gate_10pct"],"|",gp,flush=True)
            if args.policy=="require_10pct" and not gate["speed_gate_10pct"]:
                print("Required speed gate failed. No production optimizer update.")
                return {"status":"speed_gate_failed","signature":signature}
        model,opt=restore(parent,args.device)
        stats=dict(input_tokens=0,supervised_tokens=0,examples=0,train_seconds=0.,per_source={})
        if latest:
            state=torch.load(latest,weights_only=True,map_location="cpu")
            if state["journal_signature"]!=signature or state["update"]!=start:raise ValueError("Checkpoint binding mismatch")
            model.load_state_dict(state["state_dict"],strict=True)
            opt.load_state_dict(state["optimizer_state"])
            torch.set_rng_state(state["torch_rng_state"])
            if args.device=="cuda" and state["cuda_rng"] is not None:torch.cuda.set_rng_state(state["cuda_rng"])
            stats=state["journal_stats"];del state
        print(f"Training from journal update {start}/{total}; WARP enabled for all real updates",flush=True)
        parent_replay=out/"parent_replay.json"
        if not parent_replay.exists():
            if start:raise ValueError("Parent retention receipt missing after training")
            atomic_json(parent_replay,replay_metrics(model,data))
        with stop_signals() as flag:
            for step in range(start+1,total+1):
                owner.check()
                tick=time.perf_counter()
                batches=examples_at(data,schedule,step,args.device)
                loss,_,_=update(model,opt,batches,"warp",clip=parent["train_args"]["clip"])
                for (key,idx),(x,y) in zip(schedule[(step-1)*4:step*4],batches):
                    seen=stats["per_source"].setdefault(key,{"examples":0,"supervised_tokens":0})
                    nt=int((y!=-100).sum())
                    seen["examples"]+=1;seen["supervised_tokens"]+=nt
                    stats["supervised_tokens"]+=nt;stats["input_tokens"]+=x.numel();stats["examples"]+=1
                stats["train_seconds"]+=time.perf_counter()-tick
                pause=flag["stop"] or (out/"STOP").exists() or (args.pause_after and step-start>=args.pause_after)
                if step==start+1 or step%20==0 or step==total:
                    speed=stats["input_tokens"]/max(stats["train_seconds"],1e-6)
                    rate=stats["examples"]/max(stats["train_seconds"],1e-6)
                    eta=(len(schedule)-stats["examples"])/rate/60
                    print(f"{step}/{total} | objective {loss:.4f} | {speed:.0f} input tok/s | ~{eta:.1f} train min left",flush=True)
                if step%args.save_every==0 or step==total or pause:
                    slot,latest=save(out,cache,owner,signature,slot,step,model,opt,parent,stats,parent["train_args"])
                    atomic_json(out/"progress.json",dict(update=step,total=total,
                                status="paused" if pause and step<total else "saved",stats=stats,path=str(latest)))
                if pause and step<total:
                    print("Paused at a verified update boundary. Rerun with the same profile to resume.")
                    return {"status":"paused","update":step,"total":total}
        owner.check()
        if latest is None:raise RuntimeError("Final checkpoint missing")
        # Larger benchmark suite only at the frozen endpoint; no selecting by loss alone.
        candidate,screen=evaluate(model,data,out,owner)
        if sha(root/"coherence_execution_v1/source.pt")!=PARENT_SHA:
            raise RuntimeError("Source changed during run")
        decision=final_decision(root,out,candidate,screen,data,latest,args.open_final,owner,args.device)
        folder=export_candidate(model,parent,data,out,cache,owner,decision,total,signature)
        report=dict(status="complete",signature=signature,decision=decision,
                    inference_folder=str(folder),checkpoint=str(latest),stats=stats,
                    parent_replay_bpt=json.loads(parent_replay.read_text()),candidate_replay_bpt=candidate["replay_bpt"],
                    gate_runs=sorted(p.name for p in out.glob("warp_gate_*.json")))
        owner.check();atomic_json(report_file,report)
        print("FINISHED",decision["status"],"| model and tokenizer:",folder,flush=True)
        return report


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True)
    p.add_argument("--profile",choices=["balanced","coverage"],default="balanced")
    p.add_argument("--updates",type=int,default=768,help="balanced only; coverage derives its budget from the data")
    p.add_argument("--seed",type=int,default=602)
    p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--policy",choices=["warp_verified","require_10pct"],default="warp_verified")
    p.add_argument("--local-cache",default="/content/phistate_warp_local")
    p.add_argument("--save-every",type=int,default=50)
    p.add_argument("--repeats",type=int,default=7)
    p.add_argument("--pause-after",type=int,default=0,help="session-only step cap; zero runs to the target")
    p.add_argument("--dolly",action="store_true");p.add_argument("--recover",action="store_true")
    p.add_argument("--open-final",action="store_true")
    return p


if __name__=="__main__":
    run(parser().parse_args())
