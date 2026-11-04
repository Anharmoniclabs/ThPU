# Native ThPU live-model comparison, 2026-11-04 UTC

Four complete Grok-1 314B-class requests compared the previous resident-v2 ThPU runtime with the native compact C++/AVX2 engine. Every request returned ` World!` from `Hello`; all 1,048,576 saved vocabulary logits across the four requests match the archived reference byte-for-byte. The final service uses the **native compact AVX2 runtime** and was left ready with the model open.

## Measured response time

| Run | Runtime | Request wall time (s) | First evaluation (s) | Second evaluation (s) | Routed matrix callbacks (s) |
|---|---|---:|---:|---:|---:|
| 1 | reference | 480.763 | 353.696 | 127.034 | 28.036 |
| 2 | compact | 439.414 | 320.803 | 118.575 | 5.104 |
| 3 | compact | 463.774 | 342.935 | 120.800 | 5.083 |
| 4 | reference | 464.039 | 337.993 | 126.003 | 28.283 |
| Median | reference | 472.401 | 345.845 | 126.519 | 28.159 |
| Median | compact | 451.594 | 331.869 | 119.688 | 5.094 |

The observed median request ratio is **1.046x**, or **4.40% less elapsed time** for compact in these trials. Routed matrix callback time improves **5.528x**. These measurements distinguish component acceleration from response latency. They are a small local comparison, not a claim that every prompt will improve by that amount or that ThPU beats optimized native GGML.

Requests were submitted through the installed Local Studio HTTP API in **reference / compact / compact / reference** order. Each trial starts a fresh native worker, model context and packed-weight cache. Shared Windows/Linux file caches were not flushed, and other desktop applications were preserved. The i5-6600 exposes AVX2/FMA; eight logical matrix addresses use three CPU workers, with a 512 MiB packed-weight cache and one routed expert layer. The approximately 78 GiB checkpoint remains SSD demand-paged under the existing approximately 32 GiB WSL memory limit.

Request wall time is `job.finished - job.created`, including the service handoff and completion processing after the worker was ready. The native generation timer is also preserved; the first/second columns are native graph evaluations, not browser paint timestamps. Worker/model initialization precedes each request and is recorded separately in [timing.json](timing.json). Startup does not read every weight page. Major faults and process CPU seconds are sampled independently in [process-observer.json](process-observer.json); samples can finish just before process exit.

## What ThPU executed

Each request consumed **3,642,753,024 matrix QMUL results**, equally distributed across eight logical addresses. The actual routed matrices are layer zero's value projection (`Q4_K`) and selected experts' gate/up (`IQ2_XXS`) and down (`Q2_K`) products. Four matrix callbacks occur in each of two graph evaluations. The second evaluation records four expert-cache hits. Q/K rotary products in all 64 layers still use the existing four-address ThPU route.

The new native engine executes groups of 16 signed-byte products with AVX2, returning the same integer results, validity/flags and logical completion counts while retaining tile row ownership. Host C++ still performs activation quantization, packing, floating-point reduction and scale/offset application. Other 63 expert layers, remaining projections, attention, normalization, activations and token selection remain in native llama.cpp. The logical tiles share the CPU's execution resources. No SSD-controller or physical-GPU execution is involved.

This comparison uses the previous **ThPU** runtime as its reference. It is not the declined full-model native-CPU baseline. The [prior bounded operator tests](../optiplex-compact-2026-11-04/README.md) establish exact arithmetic and fault controls; optimized native GGML remained faster there. The topology's advantage over native GGML remains unproven.

## Attribution, deployment and reproduction

The read-only observer hashed `/proc/PID/exe` for all four workers and the final deployed worker. Compact runs used `THPU_COMPACT_QMUL=1` (its default). Build manifests, per-request native events, matrix receipts and all full logit vectors are included. The cancelled private reply and its prompt remain only in the local application receipts; this report includes only the public `Hello` test.

The per-user runtime configuration now selects the native compact AVX2 runtime. The existing Windows supervisor and sign-in shortcut are retained. Local Studio remains at **http://127.0.0.1:8741**. Model/context residency persists when the browser closes; weight pages remain subject to memory pressure. The next normal Windows sign-in has not yet been observed. No logout, disk firmware write, WSL limit change or graphics-dispatcher restart was performed.

The [offline compact distribution](../distributions/grok314-compact-runtime/README.md) restored into a fresh directory with every runtime hash matching. `generate` in that package remains the older one-shot reference; `resident-worker` and `matrix-test` contain the new path.

Run `python verify_evidence.py` here to verify source/artifact hashes, all saved logits, tile counts, process attribution, timings and the archive without loading the model. To repeat the actual experiment on the configured idle service, see [live_compare.py](../applications/thpu-runtime/llm300/matrix/fast/live_compare.py) and [observe_compare.py](../applications/thpu-runtime/llm300/matrix/fast/observe_compare.py). Start from the reference runtime; the comparison requires fresh output directories and occupies the service for four requests. It chooses the lower median native-generation time only after every run passes exact-logit checks.
