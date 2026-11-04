# Historical viewport dependency

The original viewport checkpoint used Mesa llvmpipe 26.2.6 from
[mmozeiko/build-mesa](https://github.com/mmozeiko/build-mesa), alongside Blender
5.2.3 LTS. The original package's notices and provenance text are retained here.

The third-party `mesa/opengl32.dll` remains local and is not duplicated in this
commit. The original file is 58,635,264 bytes with SHA-256
`e833d30337077e5890bf6a7147b7f2d27526b6f4647b32d8c8151fc57860c7f2`.
The historical launcher checks this digest before use. Its original README
describes the complete offline ZIP; this Git snapshot does not include that DLL.
No automatic download or installation is performed.

The new `../windows-gfx/Run.ps1` background validation does not depend on this
Mesa override and installs no display driver.
