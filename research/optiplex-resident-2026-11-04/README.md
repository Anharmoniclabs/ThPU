# Resident ThPU Local Studio, 2026-11-04 UTC

The OptiPlex now has a local browser frontend at **http://127.0.0.1:8741**, a **ThPU Local Studio** desktop shortcut, and a per-user Windows sign-in supervisor. The model service was left ready with Grok-1's 315,684,820,992 parameters loaded. The native model, context allocation, matrix workers and packed cache persist between requests. Closing or refreshing the browser does not unload the model.

[Source, controls and reproduction](../applications/thpu-runtime/llm300/matrix/resident/README.md) and the [offline native distribution](../distributions/grok314-resident-runtime/README.md) are checked in. The existing Windows graphics dispatcher remained running. Blender, WSL memory settings, SSD firmware and partitions were not changed.

## Browser and numerical checks

Two real requests were submitted through Microsoft Edge using the actual frontend. Both used native worker **437**, the same worker session and **one model load**. The first browser-test attempt hit the page's strict script policy; the harness was changed without weakening that policy. A second harness issue exposed a missing one-token selector option, which was added. The already completed first request was retained and the second was then submitted; no inference result was substituted.

| Request | Prompt | Reply limit | Generated text | Decode time | Matrix QMULs | Cache hits |
|---|---|---:|---|---:|---:|---:|
| 1 | `Hello` | 2 | ` World!` | 474.229 s | 3,642,753,024 | 4 |
| 2, same loaded worker | `Hello` | 1 | ` World` | 240.475 s | 2,428,502,016 | 5 |

Every logical matrix address returned work. Request one's eight counts were 455,344,128 each; request two's were 303,562,752 each. The 393,216 saved logits across these requests are bit-identical to the corresponding archived matrix-run logits. These runs have different reply lengths and uncontrolled paging state; they do not establish an inference speedup.

The final v2 worker adds Linux parent-death signaling to the v1 worker used for the two-browser-request check. Its arithmetic is unchanged. After cancellation, v2 generated another exact ` World` token in 349.477 seconds and matched all **131,072** reference logits. Across all three completed requests, **524,288 logits matched bit-for-bit**. No new full-model CPU baseline was performed. The v1 source and both build manifests are preserved so the two builds are distinguishable.

Evidence: [browser test](browser-test.json), [summary](summary.json), [first reply](request-0-complete.png), [second reply](request-1-complete.png), [narrow-screen layout](mobile.png), [lifecycle checks](lifecycle.json). The browser reported no page errors in the completed check and no horizontal overflow at 390 pixels.

## Residency and recovery

The completed integration test rejected an over-context prompt without reloading the model, cancelled a running request at a graph boundary, and generated the exact token afterward using the same worker. It then deliberately terminated the idle native worker. The service reloaded it automatically: worker 2455 became 3064, and the model load count changed from one to two only because of this deliberate exit.

The test next terminated the owned web service. Windows supervisor 10408 restarted it; the replacement server was 3076 and its model worker was 3084. The previous native worker did not remain orphaned. [Final status](final-status.json) records the ready, idle service. Model-free tests also cover request exclusivity, invalid inputs, UTF-8 assembly, response attribution, recovery of interrupted receipts, and local HTTP boundaries; all five passed.

The sign-in shortcut and desktop launcher were inspected after installation. Startup is registered and current-session startup/recovery is verified. **The next normal Windows sign-in has not yet occurred**, so its verification remains pending. No logout or reboot was forced. The supervisor records its next launch and loaded-model heartbeat under the current user's LocalAppData directory.

The complete checkpoint is about 78 GiB, larger than this WSL instance's 32 GiB RAM. It stays mapped, with weight pages fetched from the SSD as needed. A ready model does not imply that every weight is resident in RAM. The 512 MiB packed-weight cache is reused between requests and is cleared by a worker restart. Inference remains slow, often minutes per token. Windows must remain signed in and awake to serve requests; sleep settings were not changed.

The computational scope remains **one expert layer plus the first value projection**, with Q/K rotations in all 64 layers. All ThPU instructions are CPU-emulated. Other model operations remain native CPU work. Chat mode uses a plain transcript around this base completion model; instruction-following quality is not established by the short completion checks.

## Distribution and verification

The 2,827,763-byte v2 runtime archive was restored into a fresh directory. Every restored executable/library hash matched the installed runtime and its manifest. The release records current app-source hashes separately from the native compilation snapshot. Model weights and private configuration stay outside Git. Only the explicitly selected `Hello` requests and lifecycle-test prompts are published here; future user conversations are not automatically published.

Run `python verify_evidence.py` in this directory to verify artifact hashes, all 524,288 exact logits, token selections, tile work, residency/recovery receipts and the runtime archive without loading the model. [Installation checks](install-validation.json) include preserved graphics-dispatcher status and owned shortcut registration.

Automatic approval review rejected opening a normal browser window, giving only “blocked by policy” as its reason. Browser validation used an isolated headless Edge session. The local URL and desktop shortcut are available for the owner to open.
