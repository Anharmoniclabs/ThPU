# Supported shader programs

The Vulkan draw path accepts a small SPIR-V 1.0 subset. Entry point `main` must have one basic block and fixed interfaces.

| Stage | Inputs | Returned result |
|---|---|---|
| Vertex | Location 0 float2 XY, location 1 float3 RGB | Clip position (X, Y, 0, 1), location 0 RGB varying |
| Fragment | Location 0 interpolated float3 RGB, three constant gains in [0, 1] | Location 0 float4 (R×gainR, G×gainG, B×gainB, 1) |

`thpu_lower_shader` traces SSA operands from the output stores to input variables and constants. For fragment programs it emits the three gains used by the tile executor. Each different gain vector is read from the submitted module. Compilation fails if the shader uses an unsupported executable instruction, resource, decoration or output data flow. The fixed-point execution of supported operations can differ from native Vulkan floating point.

To reproduce the binaries, run from this directory with glslangValidator 12.0.0 and SPIRV-Tools 2023.1.

```sh
for s in triangle.vert triangle.frag triangle_alt.frag unsupported.frag; do
  glslangValidator -g0 --target-env vulkan1.0 -o "$s.spv" "$s"
  spirv-val --target-env vulkan1.0 "$s.spv"
done
```

The alternate fragment program changes all three gains. The unsupported example deliberately uses vector addition, which is valid Vulkan but outside this transfer layer’s supported subset.
