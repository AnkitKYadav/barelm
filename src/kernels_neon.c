#include "kernels.h"

#if defined(__ARM_NEON)
#include <arm_neon.h>

void gemv_q4_0_neon(const BlockQ4_0 *__restrict__ w, const float *__restrict__ x, 
                    float *__restrict__ y, int rows, int cols) {
    const int blocks_per_row = cols / QK4_0;

    for (int r = 0; r < rows; ++r) {
        float32x4_t acc = vdupq_n_f32(0.0f);
        const BlockQ4_0 *row_w = &w[r * blocks_per_row];

        for (int b = 0; b < blocks_per_row; ++b) {
            float d = fp16_to_fp32(row_w[b].d);
            const float *px = &x[b * QK4_0];

            for (int i = 0; i < 16; ++i) {
                uint8_t raw = row_w[b].qs[i];
                float q0 = (float)((int8_t)(raw & 0x0F) - 8) * d;
                float q1 = (float)((int8_t)(raw >> 4) - 8) * d;
                acc = vmlaq_n_f32(acc, vld1q_f32(px + i), q0);
                acc = vmlaq_n_f32(acc, vld1q_f32(px + i + 16), q1);
            }
        }
        y[r] = vaddvq_f32(acc);
    }
}
#endif