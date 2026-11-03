"""Bounded, two-generation checkpoints: verify a complete new file before rotating receipts."""
import json
import os
from pathlib import Path
import re
import torch
from chat_recovery_data import sha
from chat_recovery_train import atomic_json
from phistate_checkpoint_io import atomic_checkpoint, publish_file


def checkpoint_dir(out):
    p=Path(out)/"checkpoints";p.mkdir(exist_ok=True)
    return p


def restore_progress(out, signature):
    p=checkpoint_dir(out); valid=[]; broken=[]
    for slot in (0,1):
        f=p/f"slot{slot}.json"
        if not f.is_file():continue
        try:
            row=json.loads(f.read_text())
            if row["signature"]!=signature:
                raise PermissionError("Checkpoint identity differs; use a different run folder")
            if not re.fullmatch(r"u\d{8}-[0-9a-f]{64}\.pt",row["name"]):
                raise ValueError("Invalid checkpoint name")
            path=p/row["name"]
            if path.stat().st_size!=row["bytes"] or sha(path)!=row["sha256"]:
                raise ValueError("Checksum mismatch")
            valid.append((row["update"],slot,path))
        except (OSError,ValueError,KeyError) as e:
            if isinstance(e,PermissionError):raise
            broken.append((slot,str(e)))
    if broken: print("INVALID checkpoint receipt(s):",broken, flush=True)
    if not valid and (broken or any(p.glob("u*.pt"))):
        raise RuntimeError("No valid commit receipt; preserve files and recover before continuing")
    if not valid:return 0,-1,None
    return max(valid,key=lambda r:r[0])


def save(out, cache, owner, signature, previous_slot, step, model, opt, parent, stats, train_args):
    owner.check()
    slot=1 if previous_slot==0 else 0
    p=checkpoint_dir(out); manifest=p/f"slot{slot}.json"
    old={}
    if manifest.exists():
        try:old=json.loads(manifest.read_text())
        except (ValueError,OSError):pass
    record=dict(format="PhiStateMoE-v1",training_stage="warp_hf_full_v1",
                state_dict=model.state_dict(),config=vars(model.cfg),optimizer_state=opt.state_dict(),
                data_fingerprint=parent["data_fingerprint"],tokenizer="bpe",
                tokenizer_sha256=parent["tokenizer_sha256"],chat_template=parent["chat_template"],
                train_args=train_args,pretrain_step=parent["pretrain_step"],sft_steps=parent["sft_steps"]+step,
                step=parent["step"]+step,trained_tokens=parent["trained_tokens"]+stats["input_tokens"],
                update=step,journal_signature=signature,journal_stats=stats,
                torch_rng_state=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state() if next(model.parameters()).device.type=="cuda" else None)
    local=Path(cache)/"checkpoint.local.pt"
    receipt=atomic_checkpoint(local,record)
    name=f"u{step:08d}-{receipt['sha256']}.pt"
    target=p/name
    durable=publish_file(local,target,owner.check)
    row=dict(signature=signature,update=step,name=name,sha256=durable["sha256"],bytes=durable["bytes"])
    owner.check();atomic_json(manifest,row)
    if json.loads(manifest.read_text())!=row: raise IOError("Slot pointer readback failed")
    # Retain the other slot and only remove an older file owned by this slot.
    if (old.get("signature")==signature and old.get("name")!=name
            and re.fullmatch(r"u\d{8}-[0-9a-f]{64}\.pt",old.get("name",""))):
        (p/old["name"]).unlink(missing_ok=True)
    print(f"SAVED update {step} | {target} | {row['sha256'][:12]}",flush=True)
    return slot,target
