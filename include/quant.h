#ifndef QUANT_H
#define QUANT_H

#include <stdint.h>
#include <stddef.h>

#define QK4_0 32
#define QK8_0 32

// Q4_0 Block: 32 values in 18 bytes (4.5 bits per parameter)
#pragma pack(push, 1)
typedef struct {
    uint16_t d;          // FP16 scale factor
    uint8_t  qs[QK4_0 / 2]; // 32 packed 4-bit nibbles (16 bytes)
} BlockQ4_0;

// Q8_0 Block: 32 values in 34 bytes (8.5 bits per parameter)
typedef struct {
    uint16_t d;          // FP16 scale factor
    int8_t   qs[QK8_0];  // 32 8-bit signed integers (32 bytes)
} BlockQ8_0;
#pragma pack(pop)

float fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);

#endif // QUANT_H