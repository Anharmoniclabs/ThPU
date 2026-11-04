"""Bounded, provenance-tagged samples. The training process never executes corpus text."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

MIB = 1024**2


def digest(value):
    return hashlib.sha256(value).hexdigest()


def parquet_stream(repo, directory, prefix, columns, revision=None):
    from huggingface_hub import HfApi, HfFileSystem
    import pyarrow.parquet as pq
    api = HfApi()
    rev = revision or api.dataset_info(repo).sha
    fs = HfFileSystem()
    for entry in api.list_repo_tree(repo, path_in_repo=directory, revision=rev, repo_type="dataset"):
        if not Path(entry.path).name.startswith(prefix) or not entry.path.endswith(".parquet"):
            continue
        uri = f"datasets/{repo}@{rev}/{entry.path}"
        with fs.open(uri, "rb", block_size=4*MIB, cache_type="readahead") as file:
            reader = pq.ParquetFile(file, pre_buffer=False)
            for batch in reader.iter_batches(batch_size=8, columns=columns, use_threads=False):
                for row in batch.to_pylist():
                    yield uri, row


def prepare():
    docs = {s: {d: [] for d in ("knowledge", "code", "agent")} for s in ("train", "valid")}
    used = {s: dict.fromkeys(docs[s], 0) for s in docs}
    seen = set()

    def add(domain, group, text, origin, cap, label=None):
        raw = text.encode()[:24_576]
        if len(raw) < 129 or digest(raw) in seen:
            return
        split = label or ("valid" if int(digest(group.encode())[:8], 16) % 10 == 0 else "train")
        budget = cap if split == "train" else cap // 10
        room = budget - used[split][domain]
        if room < 129:
            return
        raw = raw[:room]
        seen.add(digest(raw))
        docs[split][domain].append((origin, raw))
        used[split][domain] += len(raw)

    def full(domain, cap):
        return all(used[s][domain] >= limit - 128 for s, limit in [('train', cap), ('valid', cap//10)])

    for uri, row in parquet_stream("HuggingFaceTB/smollm-corpus", "fineweb-edu-dedup", "train-",
                                   ["text", "metadata", "id"]):
        url = row["metadata"]["url"] or row["id"]
        add("knowledge", url, row["text"], uri + "#" + url, 4*MIB)
        if full("knowledge", 4*MIB):
            break

    # Group a module with its tests to avoid train/validation leakage.
    modules = "difflib textwrap fractions colorsys calendar heapq bisect fnmatch shlex copy functools enum statistics".split()
    for module in modules:
        for path in [f"Lib/{module}.py", f"Lib/test/test_{module}.py"]:
            url = "https://raw.githubusercontent.com/python/cpython/v3.12.8/" + path
            with urlopen(url, timeout=60) as response:
                source = response.read(2*MIB).decode()
            for i in range(0, len(source), 8192):
                add("code", module, source[i:i+8192], url + f"#{i}", 4*MIB,
                    "valid" if module in ("colorsys", "shlex") else "train")

    seen_cases = set()
    for uri, row in parquet_stream("SWE-bench/SWE-smith-trajectories", "data", "tool-",
                                   ["instance_id", "resolved", "messages", "patch"]):
        key = row["instance_id"]
        if not row["resolved"] or key in seen_cases:
            continue
        seen_cases.add(key)
        messages = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
        turns = [m for m in messages if m.get("role") != "system"]
        # Keep the user request, recent actions/results and the resulting patch.
        chosen = turns[:1] + turns[max(1, len(turns)-7):]
        lines = [json.dumps(m, ensure_ascii=False)[:1800] for m in chosen]
        text = '\n'.join(lines) + '\nPatch:\n' + (row["patch"] or "")[:5000]
        add("agent", key, text, uri + "#" + key, 2*MIB)
        if full("agent", 2*MIB):
            break
    for split, domains in docs.items():
        for domain, records in domains.items():
            if len(records) < 2:
                raise ValueError(f"Insufficient {split} examples for {domain}")
    print("Corpus bytes by split and source:", used, flush=True)
    return docs
