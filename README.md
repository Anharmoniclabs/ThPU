# ThPU · AnharmonicLabs

ThPU is a CPU-hosted research runtime for graphics and numerical computing. It explores two questions: when can structure reduce the arithmetic a workload needs, and when can an application use results returned by addressed compute tiles? The repository contains both the implementations and the experiments that distinguish those claims.

**Start on `main`.** [Research and evidence guide](research/AUDIT.md) · [Application catalog](research/README.md) · [Original journals](research/journals/README.md) · [Known limits and future work](research/notes/PROJECT_DIRECTION.md)

## Run the model-free Codespace profile

From the root of this checkout on a supported Linux Codespace:

```bash
/usr/bin/python3 .devcontainer/thpu-cloud.py start --fabric 180
/usr/bin/python3 .devcontainer/thpu-cloud.py status --fabric 180
```

The startup installs and verifies the runtime, tests the matrix operators, starts the resident transform service, and renders a Blender camera frame. It leaves the large model workers parked. The 180 endpoints comprise 144 logical compute owners and 36 controllers sharing host CPU workers. [Runtime layout and reproduction](research/applications/thpu-runtime/fabric180/README.md)

The [native structured tile ABI](research/applications/thpu-runtime/fabric180/STRUCTURED.md) accepts Toeplitz batches and supported Green–Gram solves from C, C++ or ASM callers.

## Find an implementation or measurement

| If you want to… | Start here |
| --- | --- |
| Understand the WARP origins, Toeplitz algorithms and Green–Gram solver | [Design lineage](research/heritage/README.md) · [Mathematical results](docs/findings.md) · [Research solver](research/green-gram/README.md) |
| Run or inspect Blender, games and graphics lighting | [Graphics and language runtime](research/applications/thpu-runtime/README.md) · [OpenArena](research/applications/openarena/README.md) · [Structured lighting](research/applications/thpu-runtime/compute/graphics/README.md) |
| Verify the real language-model and video runs | [Grok inference](research/optiplex-grok314-2026-11-04/README.md) · [Grok CPU/AVX2 comparison](research/optiplex-compact-live-2026-11-04/README.md) · [LTX video and stage clocks](research/optiplex-ltx-2026-11-04/README.md) |
| Reproduce Windows deployment or restore a packaged runtime | [OptiPlex handoff](research/applications/always-on-thpu/LOCAL-CODEX.md) · [Distributions](research/distributions/) |
| Inspect the instruction set, RTL, host bridge and hardware evidence | [Hardware project](hardware/topogpu/README.md) · [Topology and deployment evidence](research/applications/thpu-runtime/topology/ADVANTAGES.md) |
| Check a claim against raw data, including failed experiments | [Claim-to-evidence map](research/AUDIT.md) · [Findings](research/notes/FINDINGS.md) · [Archive manifests](research/archive_index/README.md) |

For repository maintenance, distinguish source, raw evidence and machine-specific deployments. Keep paths used by launchers, notebooks and verification manifests stable. Link new measured claims from the [audit guide](research/AUDIT.md), naming the workload, hardware, comparator and measured output. The [branch reconciliation record](docs/branch-history.md) identifies the historical tips incorporated into main.
