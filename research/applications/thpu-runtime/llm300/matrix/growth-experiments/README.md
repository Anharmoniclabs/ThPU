# ThPU tiling feasibility experiments

Inspected release commit `b05af7414d4c50a5cb6c8a38ddcd3a4b1212ab85` in Anharmoniclabs/ThPU. The experiments below ran in an isolated Linux x86-64 environment. The released full Grok performance and test records come from the OptiPlex. No full Grok model run was performed for these three new operator experiments.

| Folder | Question | Recorded result |
| --- | --- | --- |
| rope | Can eight logical addresses preserve Grok's RoPE outputs? | All 35,840 outputs matched the pinned GGML reference. Zeroing one of eight tiles changed only its assigned 4,480 outputs. |
| packed | Can increasing the worker count or logical width process a real Grok matrix? | Ran all 6,291,456 weight–activation products of layer-zero V through the existing tile ISA with four or eight logical addresses and one to four CPU workers. All partitions produced identical outputs to each other. Relative L2 difference from GGML was 3.28e-7. |
| projection | Does the earlier small-model ThPU dense code transfer to the same real matrix? | Q14 outputs matched its own host integer oracle. Difference from native GGML on that experiment's input was 0.626% relative L2. |

For the OptiPlex, start with the packed operator trial on the original GGUF already on E:. Its timings identify whether tile scheduling helps this CPU. The next model integration would route only `blk.0.attn_v.weight` and measure its outputs on live activations. Compare resulting scores against the existing RoPE-only run at identical token histories. Use per-stage time, CPU time, page faults and bytes read to select further operators. Native expert and attention work and the cost of paging have not been separated in the original two-token run.
