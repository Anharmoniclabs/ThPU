# ThPU Local Studio

A local browser frontend backed by a persistent Grok-1 314B model process. Open **http://127.0.0.1:8741** or the **ThPU Local Studio** desktop shortcut. The browser can close without unloading the model. The Windows sign-in shortcut starts a hidden supervisor, which starts the WSL service and loads the model automatically.

The same model, context allocation, ThPU fabrics, persistent matrix workers and 512 MiB packed-weight cache are reused across requests. A new request clears KV contents; it does not reload weights. Chat mode builds a plain `User:` / `Assistant:` transcript because this checkpoint is a base model without an instruction template. Completion mode passes your text directly. Chat instruction-following quality is not guaranteed. Limits are 1,024 context tokens, 4,096 prompt bytes and 128 reply tokens. The UI defaults to 16 reply tokens; use 2 for a quick check. Even a few tokens can take minutes on this PC.

## Execution and residency

The validated matrix implementation is unchanged: one of 64 expert layers (gate, up, down), layer-zero value projection, eight logical matrix addresses and three worker threads. Q/K rotations in all 64 layers still consume tile products. Remaining graph operations run in native CPU llama.cpp. All tile instructions are CPU-emulated. This is not SSD-controller execution or a physical GPU.

The approximately 78 GiB checkpoint is memory-mapped and demand-paged from the SSD. WSL has about 32 GiB RAM; the complete checkpoint cannot remain in RAM. “Model loaded” means the native model and context remain open, ready for requests, with cached weights retained subject to the cache budget. It does not mean every weight page is resident. Sign-in startup operates while Windows is signed in and awake. A sleeping or powered-off PC cannot serve inference. This installation does not change sleep settings, WSL limits, the graphics dispatcher, Blender or disk firmware.

## Lifecycle

From Windows PowerShell in this directory:

```powershell
.\Manage-Chat.ps1 Install   # Register startup, create desktop shortcut and start now
.\Manage-Chat.ps1 Open      # Open the frontend; start the service if needed
.\Manage-Chat.ps1 Status
.\Manage-Chat.ps1 Stop      # Intentional stop; suppress automatic restart this session
.\Manage-Chat.ps1 Start
.\Manage-Chat.ps1 Uninstall # Remove owned shortcuts and stop; retain local evidence
```

Install defaults to the existing converted checkpoint on E:, the `thpu-grok314-resident-v2` WSL runtime, and port 8741. Pass `-Runtime`, `-ModelDirectory`, `-Results` or `-Port` at installation if needed. Stop the service before replacing its configuration. Source checkout and runtime must stay at their installed paths.

The native worker is restarted after unexpected exit, with capped backoff. Linux's parent-death signal terminates the worker if its supervising service dies, preventing an orphaned model process. The Windows supervisor restarts the WSL service if it exits and retries a failed startup once per minute. One OS file lock guards the web service, a second guards the Windows supervisor, and the existing model lock prevents a one-shot model runner from overlapping the resident model. Stop Local Studio before using `Run-Matrix.ps1` directly.

The Stop button cancels at a graph boundary and retains the model. It can take time to finish the current matrix work. Only one inference request is accepted at a time. Refreshing a browser page reconnects to an active request. Completed chat history is kept in that page; refreshing starts a new conversation. Individual request receipts, prompts and full logits stay in the local results directory. They are not automatically published. API request data and model weights are never sent to an external inference service.

The service binds only to loopback. It validates Host and Origin, requires a per-process token for mutations, limits request size, serves only three fixed assets, and renders text with `textContent`. This is a single-user local tool, not a public web server. [WSL's localhost forwarding](https://learn.microsoft.com/en-us/windows/wsl/networking#accessing-linux-networking-apps-from-windows-localhost) makes the Linux listener available to the Windows browser.

## Build and checks

The build verifies the existing matrix runtime and exact packed-backend hash, copies its libraries, and compiles a new resident entry point with the validated arithmetic. The one-shot executable is retained in the new runtime; the original runtime is untouched.

```sh
python3 build.py --runtime /path/to/matrix-v6/runtime \
  --llama /path/to/pinned/llama.cpp --out /path/to/new-resident-build
python3 -B test_server.py
```

`browser_test.py --out /path/to/fresh-results` is an opt-in real-model test using Playwright with installed Microsoft Edge. It sends two short completion requests through the actual UI, checks generated text, one model load, unchanged native PID/session, and desktop/mobile rendering. Model-free tests cover validation, request exclusivity, response attribution, UTF-8 assembly and HTTP boundaries. No new full-model CPU baseline is needed.

`lifecycle_test.py --config /path/to/config.json --out /path/to/fresh-results` runs in WSL against an idle installed service. It tests context-limit rejection, cancellation, an exact post-cancel token, and recovery after deliberately terminating the owned worker and then its supervising web service. The Windows supervisor must be running. The test verifies that the old model worker does not remain orphaned. Use this only when no user request is active.

Per-user configuration and supervisor log live under `%LOCALAPPDATA%\AnharmonicLabs\ThPUChat`. Model receipts default to `E:\AI-Models\GGUF\LLM\ThPU-Grok-1-results\resident-chat`. `status.json` records the current model state; session subdirectories contain native events, matrix work, worker logs and per-request logits. The supervisor receipt records each launch and the latest ready heartbeat. A future normal Windows sign-in must actually occur before that sign-in can be reported verified; installation does not force a logout.
