# Branch reconciliation · 2026-11-04

Main is the reading and reproduction branch. The table records the tips examined against [the pre-reconciliation main revision](https://github.com/Anharmoniclabs/ThPU/commit/80b7e6de8b5aa0c1cf79ead89691d0662498610a). Commit links remain usable after feature refs are retired.

| Historical branch | Reviewed tip | Resolution |
| --- | --- | --- |
| `codex/green-gram-graphics` | [`a46a73f122`](https://github.com/Anharmoniclabs/ThPU/commit/a46a73f122a01835fb934b6bc23f462c916af127) | Already an ancestor of main. |
| `codex/neon-district-runtime` | [`d711612e61`](https://github.com/Anharmoniclabs/ThPU/commit/d711612e618a9d85ebac8b00b8ea7be3bce1f0cc) | Already an ancestor of main. |
| `codex/optiplex-codespace-no-models` | [`24f462716b`](https://github.com/Anharmoniclabs/ThPU/commit/24f462716bf76c11d0f3e205710f48d09abccd16) | Already an ancestor of main. |
| `codex/optiplex-topology-gfx-findings-20261103` | [`ab041d3fae`](https://github.com/Anharmoniclabs/ThPU/commit/ab041d3fae6984aca3cdcb4e1f449ccd10cb6d64) | Integrated as a history parent after content comparison. |
| `codex/thpu-fabric180` | [`ec9b8554b0`](https://github.com/Anharmoniclabs/ThPU/commit/ec9b8554b02963179890baa825823f64d4fe8e8f) | Already an ancestor of main. |
| `feat/tgpu-native-rtl-jit-wasm` | [`b843cb324d`](https://github.com/Anharmoniclabs/ThPU/commit/b843cb324db8c1a8680a6f87a6687491d9fcdf60) | Integrated as a history parent after content comparison. |
| `feat/thpu-colab-cuda-journal` | [`de9c829dd0`](https://github.com/Anharmoniclabs/ThPU/commit/de9c829dd0209c657e963bc2c54c2d042a66cca5) | Integrated as a history parent after content comparison. |
| `feat/topogpu-codespaces-validation` | [`f3381698d9`](https://github.com/Anharmoniclabs/ThPU/commit/f3381698d91ec8fbe7edc334250cfc0cd0379151) | Integrated as a history parent after content comparison. |
| `feat/warp-torus-green-gram` | [`6a2e92ce50`](https://github.com/Anharmoniclabs/ThPU/commit/6a2e92ce5063898919a33628f3eadc8d1190631d) | Integrated as a history parent after content comparison. |
| `test/topogpu-strict-lint-gate` | [`30c38c5862`](https://github.com/Anharmoniclabs/ThPU/commit/30c38c5862d075295221939ed9495281642eef30) | Integrated as a history parent after content comparison. |

For each divergent tip we compared its paths, Git object IDs and modes against its merge base and main. Across the six branch diffs, 130 path changes already matched main exactly. Eight branch/path comparisons had a later version on main. Three concerned the root README. The others concerned the RTL workflow, host-demo import fix, Green–Gram CI, torus experiment README and hardware README. Main retains the later source, CI steps and documentation. The original snapshots are reachable through the linked commits.

No application or evidence file needed a historical version copied over its current version. The new root README and [audit guide](../research/AUDIT.md) replace the need to navigate branches for the scientific record. For the previous detailed front page, [read the archived README](https://github.com/Anharmoniclabs/ThPU/blob/80b7e6de8b5aa0c1cf79ead89691d0662498610a/README.md).

To retire the recorded remote branch names from an authenticated checkout, run `bash tools/retire-integrated-branches.sh --dry-run`, then `bash tools/retire-integrated-branches.sh --apply`. It verifies ancestry, skips absent names and refuses changed tips. The atomic push uses an exact lease for each deletion. [Retirement script](../tools/retire-integrated-branches.sh)
