"""Train or resume the Codespace byte LM with a Google Drive checkpoint."""
import argparse
import fcntl
import hashlib
import json
import math
import random
import re
import signal
import subprocess
import tempfile
from pathlib import Path

import chat7b
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from corpus import prepare
from engine import Engine, tap_gradient, verify

CONFIG = dict(width=400, layers=4, context=128, batch=4, seed=719, vocab=256)
FORMAT = "thpu-byte-lm-v1"
DOMAINS = ("knowledge", "knowledge", "code", "agent")
PATTERN = re.compile(r"step-(\d{9})-([0-9a-f]{64})\.pt\.ok")


class Mix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, taps, engine):
        ctx.engine = engine
        ctx.save_for_backward(x, taps)
        a = x.detach().reshape(-1, x.shape[-1]).double().numpy()
        result = engine.apply(a, taps.detach().numpy())
        return torch.from_numpy(result).to(x.dtype).reshape_as(x)

    @staticmethod
    def backward(ctx, adj):
        x, taps = ctx.saved_tensors
        g = adj.reshape(-1, adj.shape[-1]).contiguous().double().numpy()
        a = x.detach().reshape(g.shape).double().numpy()
        dx = ctx.engine.apply(g, taps.detach().numpy(), True)
        dt = tap_gradient(a, g)
        return torch.from_numpy(dx).to(x.dtype).reshape_as(x), torch.from_numpy(dt).to(taps.dtype), None


class Block(nn.Module):
    def __init__(self, width, context):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.taps = nn.Parameter(torch.randn(context) * (0.2 / math.sqrt(context)))
        self.channels = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width*4),
                                      nn.GELU(), nn.Linear(width*4, width))

    def forward(self, x, engine):
        z = self.norm(x).transpose(1, 2).contiguous()
        x = x + Mix.apply(z, self.taps[:z.shape[-1]], engine).transpose(1, 2)
        return x + self.channels(x)


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        w = cfg["width"]
        self.emb = nn.Embedding(cfg["vocab"], w)
        self.blocks = nn.ModuleList(Block(w, cfg["context"]) for _ in range(cfg["layers"]))
        self.head = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, cfg["vocab"]))

    def forward(self, x, engine):
        x = self.emb(x)
        for block in self.blocks:
            x = block(x, engine)
        return self.head(x)


def check_autograd(engine):
    rng = torch.Generator().manual_seed(81)
    x = torch.randn(2, 7, dtype=torch.float64, generator=rng).requires_grad_()
    taps = torch.randn(7, dtype=torch.float64, generator=rng).requires_grad_()
    g = torch.randn(2, 7, dtype=torch.float64, generator=rng)
    idx = torch.arange(7)
    lag = idx[:, None] - idx
    dense = torch.where(lag >= 0, taps[lag], 0.)
    reference = x @ dense.T
    actual = Mix.apply(x, taps, engine)
    torch.testing.assert_close(actual, reference)
    for left, right in zip(torch.autograd.grad(actual, (x, taps), g),
                           torch.autograd.grad(reference, (x, taps), g)):
        torch.testing.assert_close(left, right)


def loss(model, engine, docs, rng, domain=None):
    samples = []
    for _ in range(CONFIG["batch"]):
        _, record = rng.choice(docs[domain or rng.choice(DOMAINS)])
        n = CONFIG["context"] + 1
        start = rng.randrange(len(record)-n+1)
        samples.append(list(record[start:start+n]))
    batch = torch.tensor(samples, dtype=torch.long)
    logits = model(batch[:, :-1], engine)
    return F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1))


def rclone(*args):
    return subprocess.check_output(["rclone", *map(str, args)], text=True).strip()


def checksum(path, algo):
    with path.open("rb") as f:
        return hashlib.file_digest(f, algo).hexdigest()


def checked_upload(path, target):
    rclone("copyto", "--checksum", path, target)
    if rclone("md5sum", target).split()[0].lower() != checksum(path, "md5"):
        raise IOError(f"Drive verification failed for {target}")


def snapshots(remote):
    return sorted(x for x in rclone("lsf", "--files-only", remote).splitlines() if PATTERN.fullmatch(x))


def train(args, tmp):
    large = args.profile == "chat7b"
    cfg = chat7b.CONFIG if large else CONFIG
    fmt = "thpu-chat-code-7b-v1" if large else FORMAT
    tokenizer = chat7b.TOKENIZER if large else "UTF-8 bytes, ids 0..255"
    objective = chat7b.loss if large else loss
    if large:
        chat7b.check()
    remote = args.drive.rstrip("/") + "/"
    rclone("mkdir", remote)
    marks = snapshots(remote)
    torch.set_num_threads(3)
    torch.manual_seed(cfg["seed"])
    engine = Engine(args.lib)
    verify(engine)
    check_autograd(engine)
    engine.calls = engine.max_owners = 0
    model = Model(cfg)
    if large and sum(p.numel() for p in model.parameters()) != chat7b.parameter_count(cfg):
        raise RuntimeError("7B architecture parameter count mismatch")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003)
    path = tmp/"checkpoint.pt"
    if marks:
        name = marks[-1][:-3]
        rclone("copyto", remote+name, path)
        if checksum(path, "sha256") != PATTERN.fullmatch(marks[-1])[2]:
            raise IOError("Resume checkpoint digest mismatch")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["format"], state["config"]) != (fmt, cfg):
            raise ValueError("Incompatible run directory or model configuration")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, docs = state["step"], state["corpus"]
        del state
        print("Resumed verified step", step, flush=True)
    else:
        docs, step = (chat7b.prepare() if large else prepare()), 0

    saved_step = step if marks else -1

    def save_step():
        nonlocal saved_step
        torch.save(dict(format=fmt, config=cfg, step=step, model=model.state_dict(),
                        optimizer=optimizer.state_dict(), corpus=docs,
                        tokenizer=tokenizer, torch_version=str(torch.__version__)), path)
        name = f"step-{step:09d}-{checksum(path,'sha256')}.pt"
        checked_upload(path, remote+name)
        marker = tmp/"ok"
        marker.write_text(name+"\n")
        checked_upload(marker, remote+name+".ok")
        # Remove only this trainer's older committed snapshots once the new one is durable.
        for old in snapshots(remote)[:-2]:
            rclone("deletefile", remote+old)
            rclone("deletefile", remote+old[:-3])
        saved_step = step
        print("Drive verified step", step, flush=True)

    if not marks:
        save_step()
    stop = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.append(True))
    print("Parameters:", sum(p.numel() for p in model.parameters()), flush=True)
    while step < args.steps and not stop:
        rng = random.Random(cfg["seed"] + step)
        optimizer.zero_grad(set_to_none=True)
        value = objective(model, engine, docs["train"], rng)
        if not torch.isfinite(value):
            raise ArithmeticError(f"Nonfinite training loss at {step}")
        value.backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        step += 1
        if step == 1 or step % 10 == 0:
            print(json.dumps(dict(step=step, loss=float(value.detach()), grad_norm=float(norm),
                                  native_calls=engine.calls, max_owners=engine.max_owners)), flush=True)
        if step % 50 == 0 or step == args.steps or stop:
            with torch.no_grad():
                for domain in sorted(docs["valid"]):
                    valid_rng = random.Random(53)
                    values = [float(objective(model, engine, docs["valid"], valid_rng, domain)) for _ in range(4)]
                    unit = "bits/target-symbol" if large else "bits/byte"
                    print(f"step {step} held-out {domain} {unit} {sum(values)/4/math.log(2):.4f}", flush=True)
            save_step()
    if step != saved_step:
        save_step()
    if step >= args.steps:
        torch.save(dict(format=fmt, config=cfg, step=step, model=model.state_dict(),
                        tokenizer=tokenizer), path)
        checked_upload(path, remote+"finished.pt")
        print("Verified finished model on Drive:", remote+"finished.pt", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--drive", required=True)
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--profile", choices=("pilot", "chat7b"), default="pilot")
    args = parser.parse_args()
    if args.profile == "chat7b":
        args.drive = args.drive.rstrip("/") + "/chat-code-7b-v1"
    if args.steps < 1 or ":" not in args.drive:
        parser.error("Specify a positive target and an rclone Drive destination")
    lock = Path.home()/".cache"/("thpu-train-"+hashlib.sha256(args.drive.rstrip("/").encode()).hexdigest()[:16]+".lock")
    lock.parent.mkdir(exist_ok=True, parents=True)
    with lock.open("a") as handle, tempfile.TemporaryDirectory(dir=lock.parent) as tmp:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train(args, Path(tmp))
