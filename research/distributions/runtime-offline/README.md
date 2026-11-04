# Offline graphics and language runtime

This directory preserves the complete 29,278,431-byte runtime distribution as 38 binary parts. It includes the Blender ThPU engine, platform binaries, the CPU OpenGL display library for Windows, and the small language-model demo. Bring your installed Blender and any external Command-R checkpoint separately.

From the repository root, use Python 3.9 or newer. On Windows, run this in PowerShell.

```powershell
py -3 research/distributions/runtime-offline/restore.py --output-dir "$env:LOCALAPPDATA\AnharmonicLabs\downloads"
```

On Linux use `python3 research/distributions/runtime-offline/restore.py --output-dir ./downloads`. The script reads the checked-out parts, checks their SHA-256 hashes and assembles the original ZIP. It works offline after checkout. If using sparse checkout, include this entire directory. Use binary-preserving Git checkout or GitHub's branch ZIP download.

The restored file is `AnharmonicLabs_ThPU_Graphics_and_Language_Runtime.zip`. Its SHA-256 is `4885fb3b6f1318adfee6092ae91e6a336653a6c224a28d0283edde11da2f0bb5`. Extract it in a fresh user-owned directory. The source and measured evidence are in `research/applications/thpu-runtime/` in the repository.
