# Original experiment journals

These are dated research protocols. Some use downloads or artifacts produced by an earlier notebook, and several intentionally reproduce a failed control. Start with the results index when looking for measured claims. [Findings and original reports](../notes/FINDINGS.md)

| Topic | Entry | Inputs and use |
|---|---|---|
| Early CUDA Green–Gram | [CUDA journal](ThPU_CUDA_GreenGram_Journal.ipynb) | Small T4 timing and accuracy sweep |
| Reproducing the solver | [Reproducibility journal](AnharmonicLabs_ThPU_Reproducible.ipynb) | CPU package validation, with additional CUDA work on GPU runtimes |
| Application memory | [VRAM experiment](AnharmonicLabs_ThPU_VRAM_Experiment.ipynb) | GPU runtime, graph mixer and GGUF controls |
| Application dispatch | [Dispatch journal](AnharmonicLabs_ThPU_Application_Dispatch_Journal.ipynb) | T4, FFmpeg/OpenCL, SciPy, PyTorch encoder and same-checkpoint GGUF |
| Isolating 7B failures | [Failure isolation](AnharmonicLabs_ThPU_Failure_Isolation.ipynb) | Same T4 dispatch runtime or supplied preceding evidence |
| Heavy checkpoint | [Heavy-model journal](AnharmonicLabs_ThPU_Heavy_Model.ipynb) and [32B parity retest](AnharmonicLabs_ThPU_32B_Parity_Retest.ipynb) | Linux x86-64 or Colab CPU and checkpoint storage |
| Qwen 3B | [Device validation](AnharmonicLabs_ThPU_3B_Device_Validation.ipynb) | CPU with model cache and tile build |
| Command-R route isolation | [A/B/C](ThPU_CommandR_35B_ABC.ipynb) and [live tile cell](ThPU_CommandR_35B_Live_Tile_Cell.py) | CPU and pinned Q2_K GGUF |
| Matched topology and 3B precision | [Four-tile and 3B cell](ThPU_Topology_and_3B_Precision_Cell.py) | CPU, pinned emulator and Qwen checkpoint |
| Matched routing and rotary trace | [Matched routing and RoPE](ThPU_Matched_Routing_and_RoPE.ipynb) | CPU and embedded captured rotary trace |
| 35B scale sweep | [Pair scaling](ThPU_Live35B_Pair_Scaling.ipynb) and [five prompts](ThPU_35B_Five_Prompts_Cell.py) | Five-prompt cell expects the same existing Colab build and model cache |

The source snapshots preserve the harnesses embedded in these notebooks and the supporting historical build scripts. Older packagers may retain original workspace-specific assembly paths. Use the distributed notebooks or their own documented commands for replay. Hardware/software versions and file identities are in the evidence extracts and notebook code.
