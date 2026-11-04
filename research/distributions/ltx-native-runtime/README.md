# Native LTX runtime for the OptiPlex

This archive contains the checked stable-diffusion.cpp CPU libraries, the ThPU LTX worker, the native matrix test, build hashes and upstream MIT notices. Model weights and personal results are excluded. `release.json` pins the archive and every restored file. It targets the tested Ubuntu WSL x86-64 environment with AVX2/FMA; it is not a portable Windows executable or GPU driver.

Use [the application installer and restore instructions](../../applications/thpu-runtime/ltx/README.md). The restore command requires an unused destination, checks every file and creates regular files only. A successful restore was executed from this archive and the restored Q4_K/Q5_K native matrix/fault tests passed.

The archived worker consumes eight-tile ThPU returns for the first LTX attention query projection. Remaining model stages run in the native CPU engine. No model weights are redistributed in this archive.
