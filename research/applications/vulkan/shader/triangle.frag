#version 450
layout(location = 0) in vec3 varyingColor;
layout(location = 0) out vec4 outColor;
void main() {
    outColor = vec4(varyingColor * vec3(0.75, 0.5, 0.875), 1.0);
}
