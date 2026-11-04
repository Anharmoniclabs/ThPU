# Packed Grok value projection on four or eight logical tiles

This program uses the 3,538,944 original Q4_K weight bytes of Grok layer zero's value projection, 1,024 rows by 6,144 inputs. Its fixed synthetic activation is quantized by the released GGML Q8_K routine. Each weight nibble and activation integer enters the existing ThPU QMUL instruction. Scaling the arguments by 256 and 128 makes the returned integer their exact product. The host unpacks nibbles, reduces returned products, applies Q4_K scales and minimum offsets, and writes the output. The experiment uses native-format inputs and does not build a full floating-point copy of the matrix.

Four logical tiles use one stock four-address ISA fabric. Eight use two independent fabric instances with four addresses each. Each logical tile owns a contiguous row range and has one writer. The benchmark schedules those logical tiles across 1, 2, 3 or 4 CPU threads. The native comparison uses the pinned GGML CPU Q4_K by Q8_K row-dot implementation with one thread. Each mode uses one warmup followed by five timed passes with the weights already resident. Timing includes the native-format row dot or the entire tile route including starting/joining its workers. Model load, disk paging, acquiring weights, initial activation quantization, and creation of the fabric are outside this comparison. This is a local microbenchmark on Linux x86-64 EPYC. The order is fixed and host load may vary.

The test compares every output against GGML and requires a relative L2 difference under 0.00001. The two implementations can round differently during the final floating-point reduction. Results must match across worker/tile partitions. A fault run zeros the returned QMUL contributions on the final tile and checks that only its rows change. `confirmation.json` contains the final reproducible run.

## Reproduce

Start in this folder, using the same checkout, released binary runtime and upstream source version described in the sibling RoPE test. Requires Linux-compatible released libraries, Python with NumPy, GNU C++17, and x86-64 little endian. Keep the three folders in this ZIP together. Paths below are placeholders. The command reads about 3.54 MB at a known offset in the original first Grok shard and verifies the digest before executing.

```sh
python3 run.py --release /path/to/ThPU-Runtime \
  --llama /path/to/llama_cpp_python-0.3.36/vendor/llama.cpp \
  --original-first-shard /path/to/grok-1-IQ2_XXS-00001-of-00009.gguf \
  --out ./new-result.json
```

Omit `--original-first-shard` to fetch and verify only this tensor from the public checkpoint. The adjacent projection experiment has a different synthetic vector and different quantization and summation rules. Each experiment records its own accuracy against its native reference.
