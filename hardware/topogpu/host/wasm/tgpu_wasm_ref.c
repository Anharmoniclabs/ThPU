/* AnharmonicLabs portable scalar/Q1.15 WASM reference.
 * NOT compiled from RTL. One call is a pure combinational evaluation.
 * The caller owns clock state; it is not a cycle-accurate simulator.
 */
#include <stdint.h>
static int32_t sat16(int32_t x, int32_t *s) {
    if (x > 32767) { *s = 1; return 32767; }
    if (x < -32768) { *s = 1; return -32768; }
    return x;
}
static int32_t q15_round(int32_t product) {
    int32_t magnitude = product < 0 ? -product : product;
    int32_t rounded = (magnitude + 16384) >> 15;
    return product < 0 ? -rounded : rounded;
}
/* Return result in signed low16, saturation bit16, illegal bit17.
 * Input a/b/acc/neighbors/weights are already range-checked Q1.15 integers.
 */
__attribute__((visibility("default")))
uint32_t tgpu_wasm_eval(int32_t opcode, int32_t a, int32_t b, int32_t acc,
        int32_t north, int32_t south, int32_t east, int32_t west,
        int32_t wn, int32_t ws, int32_t we, int32_t ww) {
    int32_t saturated = 0, illegal = 0, raw = 0, intermediate = 0;
    switch (opcode) {
      case 0x01: raw = a+b; break;
      case 0x02: case 0x04: raw = a-b; break;
      case 0x03: raw = q15_round(a*b); break;
      case 0x05:
        intermediate = q15_round(a*b);
        intermediate = sat16(intermediate, &saturated);
        raw = acc + intermediate;
        break;
      case 0x12:
        raw = q15_round((a-north)*wn) + q15_round((a-south)*ws)
            + q15_round((a-east)*we) + q15_round((a-west)*ww);
        break;
      default: illegal = 1; raw = 0; break;
    }
    if (!illegal) raw = sat16(raw, &saturated);
    return (uint32_t)(uint16_t)raw | ((uint32_t)saturated << 16)
                                     | ((uint32_t)illegal << 17);
}
