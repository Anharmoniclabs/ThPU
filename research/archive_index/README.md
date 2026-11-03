# Raw result archive

This directory preserves the bytes of measured score vectors, activation snapshots, images, traces, reports and their run-specific sources. Each original ZIP has a SHA-256 fingerprint and each member is listed under its original name with its uncompressed byte size, file hash and category. Multiple ZIPs with exactly the same bytes share one inventory entry. The local directory collections have no original archive hash. Labels separate user-supplied Colab runs from local results and synthetic development fixtures.

## Read or recover a run

From this directory run:

    python3 restore.py list
    python3 restore.py restore ARCHIVE_ID /path/to/new/result-folder
    python3 restore.py verify

The restore command recreates the selected run's directory structure and checks its preserved members against their individual original SHA-256 hashes. The full verification reads every shard and verifies every restored object. It is also possible to inspect the adjacent human-readable research evidence directly.

## Contents and scope

- `originals.json` lists archive fingerprints, source filenames and original members. A local alias denotes an identical original container hash.
- `summary.json` gives unique object and archive counts and exclusions.
- `objects.json` maps each preserved member SHA-256 to ordered chunk hashes and each chunk to its byte range in a shard. Most score arrays share content across cases. Independent lossless deflate, reversible byte shuffling and optional one-level XOR deltas avoid keeping repeated bytes. No scores are rounded or downcast.
- `shards/` contains the byte payloads, split below 8 MiB per file. They are ordinary files, including when stored on GitHub.
- Category `excluded_rebuild` identifies compiled executables, object files and generated Verilator build products. Model weights and detected sensitive credentials are also ineligible. Excluded members have original hashes for audit. Restoration reproduces the selected files rather than the original ZIP metadata or excluded binaries.
- The original ZIP digest fingerprints the complete input before selection. Verification of a preserved score vector establishes identity with that run's bytes. It does not independently reproduce the run or promote synthetic fixture evidence into a measured model result.

A filename alone is insufficient to identify a run. Use the archive ID or source SHA-256.
