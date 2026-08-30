#include "quant.h"
#include <string.h>

float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp = (h & 0x7C00) >> 10;
    uint32_t frac = (h & 0x03FF);

    if (exp == 0) {
        if (frac == 0) {
            uint32_t out = sign;
            float res;
            memcpy(&res, &out, 4);
            return res;
        }
        while (!(frac & 0x0400)) {
            frac <<= 1;
            exp--;
        }
        exp++;
        frac &= ~0x0400;
    } else if (exp == 31) {
        uint32_t out = sign | 0x7F800000 | (frac << 13);
        float res;
        memcpy(&res, &out, 4);
        return res;
    }

    exp = exp + (127 - 15);
    frac = frac << 13;
    uint32_t out = sign | (exp << 23) | frac;
    float res;
    memcpy(&res, &out, 4);
    return res;
}

uint16_t fp32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t frac = x & 0x007FFFFF;

    if (exp <= 0) {
        return (uint16_t)sign;
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00);
    }
    return (uint16_t)(sign | (exp << 10) | (frac >> 13));
}