"""7B byte LM profile with complete role-marked dialogue and coding answers."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

GIB = 2**30
USER, ASSISTANT, END, SYSTEM = range(256, 260)
CONFIG = dict(width=4800, layers=38, context=2048, batch=1, seed=719, vocab=260)
TOKENIZER = "UTF-8 bytes 0..255; user=256, assistant=257, end=258, system=259"
SUBSETS = {"chat": "everyday-conversations", "instructions": "smol-magpie-ultra",
           "code": "self-oss-instruct"}


def parameter_count(cfg):
    w, n, v = cfg["width"], cfg["context"], cfg["vocab"]
    return 2*w*v + v + 2*w + cfg["layers"]*(8*w*w + 9*w + n)


def resources():
    params = parameter_count(CONFIG)
    meminfo = dict(line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
    ram = int(meminfo["MemAvailable"].split()[0]) * 1024
    root = Path("/sys/fs/cgroup")
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        if line.startswith("0::"):
            group = root / line[3:].lstrip("/")
            for folder in (group, *group.parents):
                if folder == root.parent:
                    break
                limit = folder/"memory.max"
                if limit.is_file() and limit.read_text().strip().isdigit():
                    ram = min(ram, int(limit.read_text()) - int((folder/"memory.current").read_text()))
    if (root/"memory/memory.limit_in_bytes").is_file():
        ram = min(ram, int((root/"memory/memory.limit_in_bytes").read_text()) -
                  int((root/"memory/memory.usage_in_bytes").read_text()))
    cache = Path.home()/".cache"
    disk = shutil.disk_usage(cache if cache.exists() else Path.home()).free
    return {"trainable_parameters": params, "fp32_weights_GiB": round(params*4/GIB, 2),
            "adamw_state_with_weights_and_grad_GiB": round(params*16/GIB, 2),
            "available_RAM_GiB": round(ram/GIB, 2), "free_staging_disk_GiB": round(disk/GIB, 2),
            "optimizer_checkpoint_GiB_before_corpus": round(params*12/GIB, 2),
            "required_available_RAM_GiB": 176, "required_free_staging_disk_GiB": 84,
            "can_attempt": ram >= 176*GIB and disk >= 84*GIB}


def check(plan=False):
    result = resources()
    print(json.dumps(result, indent=2), flush=True)
    if not plan and not result["can_attempt"]:
        raise SystemExit("7B resource check stopped before allocating weights or fetching data.")


def examples(messages, context):
    """Keep whole user/assistant exchanges. An example ends at a genuine assistant turn."""
    history = []
    pending = []
    for m in messages:
        role, text = m.get("role"), m.get("content")
        if role not in ("user", "assistant", "system") or not isinstance(text, str) or not text.strip():
            return
        if role == "system":
            history = []
            pending = [(SYSTEM, text.encode())]
        elif role == "user":
            pending = [t for t in pending if t[0] == SYSTEM] + [(USER, text.encode())]
        elif any(r == USER for r, _ in pending):
            pair = pending + [(ASSISTANT, text.encode())]
            pending = []
            size = sum(len(body)+2 for _, body in pair)
            if size > context+1:
                history = []
                continue
            while history and sum(len(b)+2 for ex in history for _, b in ex)+size > context+1:
                history.pop(0)
            history.append(pair)
            yield tuple(item for ex in history for item in ex)


def prepare(context=CONFIG["context"], subsets=None, train_bytes=32*2**20, revision=None):
    from corpus import parquet_stream
    docs = {"train": {}, "valid": {}}
    seen = set()
    for split, prefix, budget in (("valid", "test-", 512*1024), ("train", "train-", train_bytes)):
        for domain, subset in (subsets or SUBSETS).items():
            records = []
            total = 0
            for uri, row in parquet_stream("HuggingFaceTB/smoltalk", "data/"+subset, prefix, ["messages"], revision=revision):
                for turns in examples(row["messages"], context):
                    # Prevent repeating the same supervised question/answer across splits.
                    question = next(b for r, b in reversed(turns) if r == USER)
                    key = hashlib.sha256(question + b"\x00" + turns[-1][1]).hexdigest()
                    if key in seen:
                        continue
                    seen.add(key)
                    records.append((uri+"#"+key, turns))
                    total += sum(len(b) for _, b in turns)
                if total >= budget:
                    break
            if not records:
                raise ValueError(f"No complete {domain} replies in {subset}/{prefix}")
            docs[split][domain] = records
            print(split, domain, len(records), "examples", total, "content bytes", flush=True)
    return docs


def labels(turns):
    ids, targets = [], []
    for i, (role, body) in enumerate(turns):
        seq = [role, *body, END]
        ids.extend(seq)
        targets.extend([-100, *body, END] if i == len(turns)-1 and role == ASSISTANT
                       else [-100]*len(seq))
    return ids[:-1], targets[1:]


def loss(model, engine, docs, rng, domain=None):
    import torch
    from torch.nn import functional as F
    _, turns = rng.choice(docs[domain or rng.choice(("chat", "instructions", "code", "code"))])
    ids, targets = labels(turns)
    x = torch.tensor(ids).unsqueeze(0)
    scores = model(x, engine)
    return F.cross_entropy(scores[0], torch.tensor(targets), ignore_index=-100)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", action="store_true")
    check(parser.parse_args().plan)
