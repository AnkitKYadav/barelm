#include "kernels.h"

#if defined(__wasm_simd128__)
#include <wasm_simd128.h>

void gemv_q4_0_wasm(const BlockQ4_0 *__restrict__ w, const float *__restrict__ x, 
                    float *__restrict__ y, int rows, int cols) {
    const int blocks_per_row = cols / QK4_0;

    for (int r = 0; r < rows; ++r) {
        v128_t acc = wasm_f32x4_splat(0.0f);
        const BlockQ4_0 *row_w = &w[r * blocks_per_row];

        for (int b = 0; b < blocks_per_row; ++b) {
            float d = fp16_to_fp32(row_w[b].d);
            v128_t vd = wasm_f32x4_splat(d);
            const float *px = &x[b * QK4_0];

            for (int i = 0; i < 16; i += 4) {
                v128_t vx = wasm_v128_load(px + i);
                uint8_t b0 = row_w[b].qs[i];
                float q0 = (float)((int8_t)(b0 & 0x0F) - 8);
                v128_t vq = wasm_f32x4_splat(q0);
                acc = wasm_f32x4_add(acc, wasm_f32x4_mul(wasm_f32x4_mul(vq, vd), vx));
            }
        }
        float temp[4];
        wasm_v128_store(temp, acc);
        y[r] = temp[0] + temp[1] + temp[2] + temp[3];
    }
}
#endif