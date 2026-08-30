#include "quant.h"
#include "kernels.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>

int main(void) {
    // Verify Q4_0 dequantization bounds
    BlockQ4_0 block;
    block.d = fp32_to_fp16(0.5f);
    
    // Set first nibble to +7 (encoded as 15), second to -8 (encoded as 0)
    block.qs[0] = 0x0F; 

    float x[32] = {0};
    x[0] = 1.0f;
    x[16] = 1.0f;

    float y = 0.0f;
    gemv_q4_0(&block, x, &y, 1, 32);

    // Expected: 7 * 0.5 * 1.0 + (-8) * 0.5 * 1.0 = 3.5 - 4.0 = -0.5
    assert(fabsf(y - (-0.5f)) < 1e-4);

    printf("[PASS] Math kernels and Q4_0 vectorization tests passed.\n");
    return 0;
}