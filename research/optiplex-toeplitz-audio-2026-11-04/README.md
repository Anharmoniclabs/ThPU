# OptiPlex CPU Toeplitz FFT audio job — 2026-11-04

The installed per-user dispatcher completed `toeplitz-filter` job
`6a622fa58df34adba01be224bf9ec86c` through `Manage-ThPU.ps1`. Its operation is
**`causal_fir_echo` on generated audio after inference**, using the extracted
WARP **CPU Toeplitz FFT** backend. No tile instructions execute in this job;
there are no tile QMUL counts attributed to it.

[Processed MP4](filtered.mp4) · [processed WAV](filtered.wav) ·
[job receipt](result.json) · [deployment](deployment.json) ·
[inference audit](inference-audit.json)

## Repeat

Run at `Documents\AnharmonicLabs\ThPU-AlwaysOn` in Windows PowerShell:

```powershell
& .\research\applications\always-on-thpu\windows\Manage-ThPU.ps1 ToeplitzFilter `
  -InputPath .\research\optiplex-ltx-2026-11-04\video.mp4 `
  -BlockSamples 4096 -Threads 1
& .\research\applications\always-on-thpu\windows\Manage-ThPU.ps1 Status -JobId '<returned job ID>'
```

Each submission returns a fresh job directory. The measured installed outputs
are at `%LOCALAPPDATA%\AnharmonicLabs\ThPU-AlwaysOn\jobs\6a622fa58df34adba01be224bf9ec86c\`.
The copies here match their recorded SHA-256 hashes byte for byte.
The first real installed run was `41412bd31cf347b295e4a764ded54752`; it also
passed and remains in the local dispatcher history. The published run includes
explicit exported-frame and audio-format fields in its final receipt.

## Audio, numerical proof and timing

The source is the existing 17-frame robot clip in
`research/optiplex-ltx-2026-11-04/video.mp4`. Its audio contains 33,792 samples
per channel at 48,000 Hz, stereo, or **0.704 seconds**. That valid audio duration
is preserved; the video lasts 17/24 seconds. The original clip is unchanged.

The archived echo's gains `[1, 0.45, -0.23, 0.11]` at `[0, 10, 23, 40]` ms become
sample delays `[0, 480, 1104, 1920]`. The causal filter has **1,921 coefficients**.
Its prepared spectrum is reused across **9 blocks**, with **1,920 samples of
carried history** and a **1,024-sample final block**. The circulant FFT length
is 12,032. The archive sources remain unchanged.

| Check | Measured result |
|---|---:|
| Relative L2 vs independent direct convolution, before encoding | 3.587361096203557e-16 |
| Maximum absolute error | 5.204170427930421e-18 |
| Boundary impulse relative L2 | 3.932372338874833e-16 |
| Boundary impulse maximum absolute error | 2.220446049250313e-16 |
| Relative L2 change from original audio | 0.39623522195410055 |
| Maximum absolute change from original | 0.008175693717785181 |
| Decoded exported video frames | **17 of 17** |

The impulse is at sample 4,095, immediately before the 4,096-sample block
boundary. Its delayed responses cross the boundary and match a separate
full direct convolution. The saved original, filtered and independently
computed reference floats allow rechecking the numerical claims.

On the same input with **one CPU thread**, 31 warmed, randomized paired trials
gave these filtering medians, excluding spectrum preparation:

| Implementation | Median filter time |
|---|---:|
| CPU Toeplitz FFT | **11.523 ms** |
| Direct sparse taps | **0.730 ms** |

**Direct sparse taps wins, about 15.8× faster**, consistent with the archive's
four-tap result. This is a functioning FFT route, not a speedup for this sparse
filter. The existing LTX session remained active during both paths; timings
reflect that background load. The earlier installed run measured 7.242 ms FFT
and 0.859 ms sparse, illustrating the variation rather than selecting the
fastest run as the result.

For the final actual output, spectrum preparation took **0.703 ms**, filtering
**11.243 ms**, decoding **74.877 ms**, and export **453.058 ms**. The independent
direct-convolution reference took **19.570 ms**. Export includes artifact writes,
media probing, AAC encoding and video packet checks. The worker took **987.731 ms
before completion validation**, including numerical checks and the benchmark.
Submission to the dispatcher recording `passed` took **3.337 seconds**, including
queue polling, Python startup and validation. These are distinct timing scopes.

The WAV is float64 PCM and decodes back to the exact saved filtered floats.
The MP4 copies the original video packets, timestamps and durations, verified
by packet SHA-256 and decode count; processed audio is AAC encoded. The
pre-encoding error measurement is not a claim of lossless AAC audio.
All input/output hashes are in `result.json`, `source-sha256.json` and `SHA256SUMS`.

## Inference graph inspection

**Grok:** inspected deployed-source `src/models/grok.cpp` (SHA-256 recorded in
`inference-audit.json`, identical in all three local build/source copies).
Its Q/K/V and expert projection definitions, content-dependent attention,
RoPE, norms and nonlinearities do not establish a nontrivial constant-diagonal
FIR operation. No exact Toeplitz route was verified there. Trained projection
weights were not rewritten or approximated.

**LTX:** a mathematically eligible component exists in the audio vocoder:
`vocoder.bwe_generator.act_post.downsample.lowpass.filter`.
At stable-diffusion.cpp commit `984eb0686cbf5b7fc4f0063d9e0b1fb38d5c4f82`,
`src/model/vae/ltx_audio_vae.hpp:663–686` loads its 12 checkpoint coefficients,
replicates five left and six right samples, then applies stride-two depthwise
correlation. `depthwise_conv1d` at lines 320–329 calls `ggml_conv_1d_dw`.
The Toeplitz portion operates **after the explicit edge replication**; treating
the unpadded input as a plain zero-padded Toeplitz operator would change edges.
The preceding `SnakeBeta1D` activation stays outside this linear operation.

`audit_inference.py` read only the 24-byte BF16 tensor from the installed
checkpoint, retained its actual coefficients and conversion to F16, and
compiled `verify_ltx_lowpass.cpp` as an isolated probe. It uses the same GGML
CPU/base shared libraries as the deployed LTX worker, checked by SHA-256.
GGML commit `ccb88f810be05bccc9621e706354611ccc2462c7`, `src/ggml.c:4700`,
also converts input patches to F16. The FFT comparison preserves that rounding,
reverses the correlation kernel, and selects valid output indices at stride two.

The probe covers random values, impulses at both edges and a block boundary,
constant input and alternating values (513 samples × 6 channels). It measured
relative L2 **1.2476898324240508e-9**, maximum absolute error
**1.4901161193847656e-8** against the actual native GGML operator. It is
numerically close, **not bit-for-bit identical**. The control that omits input
rounding has its separate error recorded in the audit receipt.

This candidate remains **disabled inside inference**. Its isolated native
median was 0.0717 ms versus 0.7614 ms for FFT preparation plus filtering in this
probe (different startup/preparation scope, not an end-to-end inference test).
The short filter and arithmetic differences give no reason to replace the
native path. No full-model quality or inference speedup is claimed. The
deployed echo job is exclusively **after-inference audio processing**.

## Deployment and verification

The additive queue migration retains existing jobs; the audio worker has its
own scheduling slot and audio validation. An idle graphics dispatcher was
gracefully restarted to load the new job type. Grok and LTX server and native
worker PIDs remained unchanged; the active LTX generation was preserved.
The existing sign-in shortcut still targets this checkout. A new normal
Windows sign-in has not been observed in this session.

Python 3.12.10, NumPy 2.3.5, SciPy 1.18.1 and the CPU details are recorded.
All **12 tests pass**, including nonsymmetric Toeplitz matrices, partial
column batches, streaming history, non-48k delays, actual audio execution,
invalid input/output rejection and existing dispatcher behavior (`tests.log`).

```powershell
python -B research/optiplex-toeplitz-audio-2026-11-04/verify_evidence.py
```

This verifies hashes, readable WAV/MP4, actual source coefficients, floating
audio against independent convolution, boundary history, and all 17 frames
without loading either model. `audit_inference.py` can rerun the isolated
native lowpass probe on this PC; rerunning it intentionally creates new
timings and changes those audit artifacts and their manifest hashes.
