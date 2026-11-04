# LTX-2.3 22B video on the OptiPlex — November 4, 2026

The local [ThPU Video Studio](../applications/thpu-runtime/ltx/README.md) generated a real **256×256, 17-frame video** with LTX-2.3 22B Distilled Q4_K_M, Gemma 3 12B QAT and matching LTX connectors/VAEs. It uses eight Euler denoising steps, the official distilled sigmas, CFG 1, seed 42 and 24 fps. The final MP4 contains all 17 distinct frames, lasting 0.708 seconds. The public test prompt describes a tiny red robot walking across a wooden desk.

[Play/download the actual MP4](video.mp4)

![Five frames from the generated clip](contact-sheet.png)

## Measured execution

| Stage or measurement | Result |
|---|---:|
| Native generation, including prompt and VAE stages | 966.682 s |
| Original request through first MP4 export | 967.377 s |
| Prompt conditioning | 151.98 s |
| Eight-step sampling | 741.35 s |
| Audio decoding | 14.98 s |
| Video decoding | 58.18 s |
| Eight ThPU matrix callbacks, included in sampling | 21.174 s |
| Peak native worker RSS | 26.741 GiB |
| Corrected MP4 export from existing frames | 0.334 s |

This is one functional run on an i5-6600 with three CPU workers, not a controlled throughput comparison. Initial weight paging and background development work were not isolated. The model context was already open; its 2.654-second initialization validated metadata and opened lazy mappings rather than physically loading every weight page. Weights occupy 24.110 GiB on E: and remain outside Git.

The first MP4 export used `-shortest`; its 0.69-second audio track truncated the 17-frame video to 16 frames. A decoded-frame check caught this after playback had passed. Audio padding fixed the export without rerunning inference. The corrected artifact became available 1148.443 seconds after the original request, including diagnosis and repair time. `encoding-repair.json` preserves both receipts, hashes and frame counts. A regression test now verifies that even extremely short audio preserves every video frame. `native-result.json` and the raw RGB frames are unchanged.

## Exactly what ThPU handled

The native C++/AVX2 tile engine computed `transformer_blocks.0.attn1.to_q.weight`: the first attention query projection, once in each denoising step. This checkpoint's selected matrix is **Q5_K**, despite the Q4_K_M checkpoint label. The first attempt stopped explicitly on that unsupported format; `first-attempt.json` records the failure. The new Q5_K unpacking and reduction were then validated before the successful run.

Each live call multiplied a 4096×4096 weight matrix by 192 activation vectors. Eight logical tiles partitioned output rows across three persistent workers. The model consumed their returned products: **25,769,803,776 QMUL products total**, or **3,221,225,472 per tile**. Eight logical addresses are two four-address software fabric instances, not eight physical accelerators.

The first live output was independently audited against pinned native GGML: **786,432 values**, relative L2 error **1.38613e-7**, maximum absolute difference **4.76837e-6**. 686,066 values differed, so this is a tolerance pass, not bit identity. Six separate Q4_K/Q5_K matrix cases passed; deliberately zeroing tile 0 changed consumed outputs in every case. The same cases passed after restoring the offline archive.

This route does not establish acceleration over GGML. The first routed callback took 2.680 s; the subsequent native audit took 0.084 s on the same input, with different cache/order conditions. No matched full-video baseline or final-pixel-equivalence claim is made. Prompt encoding, all other transformer matrices, attention, normalization, sampling, VAEs and MP4 encoding remain on the CPU. No physical GPU, SSD controller or general graphics driver executes this model.

## Deployment and checks

- The studio runs at `http://127.0.0.1:8742`, linked from the existing chat studio, with a desktop shortcut and per-user Windows sign-in launcher.
- Chat and video retain separate native contexts but share one heavy-generation lock. An actual chat request received HTTP 409 while this video ran.
- Browser generation, MP4 playback/download, byte-range delivery, desktop/mobile layouts and all 17 decoded frames passed. Raw RGB hashes show 17 distinct frames.
- Cancellation returned the same loaded worker to ready. Native-worker recovery, whole-service recovery and orphan-worker cleanup passed. Both services were left ready on the checked installed runtimes.
- Five video service/encoding tests and five existing chat service tests passed. Existing resident-chat and compact-Grok evidence still verifies against its historical source.
- The original Windows graphics dispatcher and chat supervisor were preserved. Current-session startup configuration is verified; the **next normal Windows sign-in remains unobserved**. No logout, drive modification, driver change or alteration to ComfyUI was performed.

A subsequent request was already running during final publication and was left undisturbed. Its private prompt and results are excluded. The final browser check played the archived sample while that other request continued; completed clips remain selectable during generation.

The CPU process is the native ThPU engine's execution substrate. Closing the browser leaves the model context open; OS paging still controls physical residency, and Windows must remain signed in and awake.

Run `python verify_evidence.py` here for model-free checks of hashes, actual frames, consumed tile work, operator/fault results, browser receipts, lifecycle checks and the offline archive. The [application source](../applications/thpu-runtime/ltx/README.md) documents the pinned upstream revisions, model manifest, restore/build steps and opt-in real generation tests. `source-sha256.json` pins the application and shared native sources used for this release.
