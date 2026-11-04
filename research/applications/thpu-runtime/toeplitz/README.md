# CPU Toeplitz FFT

This importable backend extracts the CPU circulant embedding from
`research/heritage/toeplitz-service/service.py`. The archive, `docs/findings.md`
and `experiments/audio_echo.py` remain unchanged. NumPy/SciPy run the FFTs on
the host CPU. This path does not execute tile instructions or accelerate
arbitrary trained projection matrices.

## Use the installed dispatcher

From the repository root in Windows PowerShell:

```powershell
& .\research\applications\always-on-thpu\windows\Manage-ThPU.ps1 ToeplitzFilter `
  -InputPath .\research\optiplex-ltx-2026-11-04\video.mp4 `
  -BlockSamples 4096 -Threads 1
& .\research\applications\always-on-thpu\windows\Manage-ThPU.ps1 Status -JobId '<returned job ID>'
```

The existing configured dispatcher must be running. Use `Start` if it is
offline. This source component is loaded from the stable checkout; it does
not replace the released Blender kit. The dispatcher's Python needs Python
3.11+, NumPy and SciPy; FFmpeg and ffprobe must be on its PATH. These are
already present on the measured OptiPlex. A fresh installation can install
the Python dependencies with `python -m pip install numpy scipy`.

Every job creates a new directory under
`%LOCALAPPDATA%\AnharmonicLabs\ThPU-AlwaysOn\jobs\<job ID>`.
`filtered.wav` is float64 PCM, preserving the source sample rate, channel
count and valid sample count. Inputs with video also produce `filtered.mp4`:
the original first video stream is copied, and processed audio is AAC encoded.
The original input remains intact. The duration includes the original samples
only, so echoes after the end of the input are intentionally truncated.

The default filter is the experiment's `[1, .45, -.23, .11]` at
`[0, 10, 23, 40]` milliseconds. Delays are rounded to the nearest sample at
the source rate. To supply actual coefficients, use `-FilterPath filter.json`:

```json
{"sample_rate": 48000, "coefficients": [1.0, -0.2, 0.1]}
```

`sample_rate` is optional; when supplied it must match the input. Inputs must
have readable audio (8–384 kHz, 1–32 channels, at most 512 MiB decoded float64
audio). The filter limit is 65,536 coefficients. The `Threads` budget is 1–4;
it controls SciPy FFT workers and the child process's BLAS/OpenMP settings.
The default is one thread. A dedicated audio queue slot permits other job
types to continue. Existing queue rows survive the additive schema migration.

## Import the operator

Put `research/applications/thpu-runtime` on `sys.path` and import:

```python
from toeplitz import PreparedToeplitz, CausalFIR, filter_audio

y = filter_audio(coefficients, samples_by_channels, block_samples=4096, workers=1)

# Stream multiple blocks with one prepared spectrum and carried history:
fir = CausalFIR(coefficients, channels=2, block_samples=4096, workers=1)
y0 = fir.process(first_block)
y1 = fir.process(final_partial_block)

# General T(column, row) times N-by-B values; final column batches may be short:
operator = PreparedToeplitz(column, row, workers=1)
result = operator.multiply(values)
```

`PreparedToeplitz` embeds `[column, 0, reversed(row[1:])]` at length `2N`,
prepares its spectrum once, and reuses it for all column batches. `CausalFIR`
retains `len(coefficients)-1` real input samples between blocks. The zero
padding and output slice exclude circular wraparound and final-block padding.
`reset()` clears history for a new stream while retaining the spectrum.

`result.json` records backend, coefficients/delays, counts, source/artifact
hashes, CPU budget, stage timings, a boundary impulse check, and error against
independent `numpy.convolve` before encoding. Benchmark trials pair this same
input with direct sparse taps in randomized order, warming both and excluding
filter preparation. Decode and export are timed separately. Completion also
requires successfully decoding the WAV back to the exact saved floats; video
exports must retain source packet hashes/timestamps and decoded frame count.
The MP4 audio is lossy, so pre-encoding float equality is not claimed for AAC.

See [the actual robot audio results](../../../optiplex-toeplitz-audio-2026-11-04/README.md).
For this four-tap echo the sparse baseline wins; selecting FFT is an explicit
operator route, not a claim that it is the fastest algorithm for sparse FIRs.

```powershell
python -B -m unittest discover -s research/applications/thpu-runtime/toeplitz -v
python -B -m unittest discover -s research/applications/always-on-thpu/windows -v
```
