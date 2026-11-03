## FFmpeg OpenCL adapter

The stock FFmpeg executable loads its ordinary system OpenCL ICD loader. The journal gives that subprocess an isolated vendor directory pointing at the included software adapter. Device enumeration reports a CPU device. No file under /etc/OpenCL is touched.

The adapter implements the subset used by FFmpeg 6.1.1 for a synchronous, in-order command queue with CL_R/CL_UNORM_INT8 images of exactly 64 × 64 pixels. FFmpeg uploads each input plane, builds the program, sets the output image, frame number and input image arguments, dispatches the two-dimensional work range and downloads the output. The runtime maps this one recognized program to a CPU implementation. It logs each completed or failed NDRange dispatch when THPU_ICD_TRACE is set. Its API version string is for loader compatibility. This experimental adapter has no general OpenCL source compiler or conformance certification. Use it only with the supplied journal commands.

The build checks the SHA-256 of green.cl before embedding its exact bytes. At runtime the adapter permits FFmpeg's diagnostic #line prefix and checks every remaining source byte. Even an altered comment fails the build. This is a content match with a pinned hash, not a public-key signature.

The application gate compares the rounded output bytes against a sparse double-precision solve of the physical operator. The supplied OpenCL C program expresses the operation via a single-precision convolution. Equality to an arbitrary vendor's per-instruction floating-point rounding on all possible images is outside the gate.

Linux dependencies are a C11 compiler, the FFTW3 double runtime, a stock FFmpeg build with OpenCL enabled, the ocl-icd loader, Python, NumPy and SciPy. build.sh assembles an uninstalled shared library inside the work directory. run_graphics.py handles compilation, invocation, oracle checks and the scoped memory limits.

The unmodified Khronos OpenCL headers in include/CL are from tag v2024.10.24 of KhronosGroup/OpenCL-Headers. The original copyright notices and Apache-2.0 license are included in include/LICENSE.
