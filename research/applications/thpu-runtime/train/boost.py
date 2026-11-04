"""Continue a verified pilot locally on reply-supervised conversation and coding data."""
import argparse
import fcntl
import os
import random
import signal
from pathlib import Path

import torch
from torch.nn import functional as F

import chat7b
from engine import Engine
from train import CONFIG, FORMAT, Model, PATTERN, checksum

CFG = dict(CONFIG, context=1024, vocab=260, batch=1)
VERSION = "thpu-pilot-replies-v1"
DOMAINS = dict(chat7b.SUBSETS, general="openhermes-100k")
MIX = ("chat", "instructions", "general", "code", "code")


def atomic_save(directory, prefix, data):
    tmp = directory / ".writing.pt"
    try:
        torch.save(data, tmp)
        path = directory / f"{prefix}-{checksum(tmp, 'sha256')}.pt"
        os.replace(tmp, path)
        return path
    finally:
        tmp.unlink(missing_ok=True)


def verified(path):
    if checksum(path, "sha256") != path.stem.rsplit("-", 1)[-1]:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


def import_parent(model, parent, engine):
    if parent["format"] != FORMAT or parent["config"] != CONFIG:
        raise ValueError("Expected the original 128-byte pilot training checkpoint")
    pilot = Model(CONFIG)
    pilot.load_state_dict(parent["model"], strict=True)
    # Preserve every learned value. Longer lags start at zero. New role symbols
    # retain their random initialization in the input embedding and output head.
    with torch.no_grad():
        for name, target in model.named_parameters():
            source = parent["model"][name]
            if target.shape == source.shape:
                target.copy_(source)
            elif name.endswith(".taps"):
                target.zero_()
                target[:len(source)].copy_(source)
            elif name in ("emb.weight", "head.1.weight", "head.1.bias"):
                target[:len(source)].copy_(source)
            else:
                raise ValueError(f"Unexpected model change at {name}")
        x = torch.arange(CONFIG["context"]).unsqueeze(0)
        torch.testing.assert_close(model(x, engine)[..., :256], pilot(x, engine),
                                   rtol=1e-5, atol=1e-5)


def batch_loss(model, engine, records, rng):
    _, turns = rng.choice(records)
    ids, targets = chat7b.labels(turns)
    logits = model(torch.tensor([ids]), engine)[0]
    return F.cross_entropy(logits, torch.tensor(targets), ignore_index=-100)


@torch.inference_mode()
def answer(model, engine, prompt, limit):
    ids = [chat7b.USER, *prompt.encode(), chat7b.END, chat7b.ASSISTANT]
    if len(ids) >= CFG["context"]:
        raise ValueError("Shorten the prompt to fit the 1024-symbol context")
    out = bytearray()
    for _ in range(min(limit, CFG["context"]-len(ids))):
        symbol = int(model(torch.tensor([ids]), engine)[0, -1].argmax())
        if symbol >= 256:
            return out.decode(errors="replace"), symbol
        ids.append(symbol)
        out.append(symbol)
    return out.decode(errors="replace"), None


def run(args):
    torch.set_num_threads(3)
    torch.manual_seed(CFG["seed"])
    model = Model(CFG)
    engine = Engine(args.lib)
    checkpoints = sorted(args.out.glob("phase-?????????-*.pt"))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    if checkpoints:
        state = verified(checkpoints[-1])
        if state["format"] != VERSION or state["config"] != CFG:
            raise ValueError("Incompatible phase checkpoint")
        model.load_state_dict(state["model"])
        parent_info, data_name, step = state["parent"], state["data"], state["step"]
        if not args.ask:
            opt.load_state_dict(state["optimizer"])
        del state
        print(f"Loaded phase step {step} from parent step {parent_info['step']}", flush=True)
    elif args.ask:
        raise ValueError("Train the reply phase first")
    else:
        markers = sorted(m for m in args.parent.glob("*.pt.ok") if PATTERN.fullmatch(m.name))
        if not markers:
            raise ValueError(f"No verified parent checkpoint under {args.parent}")
        path = markers[-1].with_suffix("")
        parent = verified(path)
        if parent["step"] != int(PATTERN.fullmatch(markers[-1].name)[1]):
            raise ValueError("Parent filename and saved step disagree")
        import_parent(model, parent, engine)
        parent_info = dict(step=parent["step"], file=path.name)
        del parent
        print(f"Imported verified step {parent_info['step']}. Original byte logits checked.", flush=True)
        from huggingface_hub import HfApi
        rev = HfApi().dataset_info("HuggingFaceTB/smoltalk").sha
        docs = chat7b.prepare(CFG["context"], DOMAINS, args.mib*2**20, revision=rev)
        data_name = atomic_save(args.out, "corpus", dict(docs=docs, revision=rev)).name
        step = 0
    if args.ask:
        text, stop = answer(model, engine, args.ask, args.max_new)
        print(f"Reply: {text!r}\nStop symbol: {stop} (258 = learned end of turn)")
        return
    if checkpoints:
        docs = verified(args.out/data_name)["docs"]

    def save():
        record = dict(format=VERSION, config=CFG, parent=parent_info, data=data_name, step=step,
                      tokenizer=chat7b.TOKENIZER, model=model.state_dict(), optimizer=opt.state_dict())
        atomic_save(args.out, f"phase-{step:09d}", record)
        for old in sorted(args.out.glob("phase-?????????-*.pt"))[:-2]:
            old.unlink()
        print(f"Saved local phase step {step}", flush=True)

    if not checkpoints:
        save()
    stop = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.append(True))
    last_save = step
    while step < args.steps and not stop:
        rng = random.Random(CFG["seed"]+step)
        opt.zero_grad(set_to_none=True)
        total = 0.
        for _ in range(2):
            value = batch_loss(model, engine, docs["train"][rng.choice(MIX)], rng)
            (value/2).backward()
            total += float(value.detach())/2
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        step += 1
        if step == 1 or step % 10 == 0:
            print(f"phase {step} reply loss {total:.4f} native_calls {engine.calls}", flush=True)
        if step % 100 == 0 or stop or step == args.steps:
            with torch.inference_mode():
                for domain, records in docs["valid"].items():
                    rng = random.Random(117)
                    loss = sum(float(batch_loss(model, engine, records, rng)) for _ in range(8))/8
                    print(f"phase {step} {domain} held-out reply loss {loss:.4f}", flush=True)
            save()
            last_save = step
    if step != last_save:
        save()
    if step >= args.steps:
        out = args.out/"finished.pt"
        tmp = args.out/".export.pt"
        torch.save(dict(format=VERSION, config=CFG, model=model.state_dict(), step=step,
                        parent=parent_info, tokenizer=chat7b.TOKENIZER), tmp)
        os.replace(tmp, out)
        print(f"Finished {out}", flush=True)


if __name__ == "__main__":
    root = Path("/workspaces/.thpu-training")
    p = argparse.ArgumentParser()
    p.add_argument("--parent", type=Path, default=root/"knowledge-code-v1")
    p.add_argument("--out", type=Path, default=root/"reply-boost-v1")
    p.add_argument("--lib", type=Path, required=True)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--mib", type=int, default=24, help="initial target MiB of content per training source")
    p.add_argument("--ask")
    p.add_argument("--max-new", type=int, default=128)
    a = p.parse_args()
    if min(a.steps, a.max_new, a.mib) < 1 or a.out.resolve() == a.parent.resolve():
        p.error("Use positive settings and a separate phase directory")
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out/".lock").open("a") as handle:
        fcntl.flock(handle, (fcntl.LOCK_SH if a.ask else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        run(a)
