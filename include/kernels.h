#ifndef KERNELS_H
#define KERNELS_H

#include <stdint.h>
#include <stddef.h>
#include "quant.h"

#if defined(_MSC_VER) && !defined(__restrict__)
#define __restrict__ __restrict
#endif

void gemv_q4_0(const BlockQ4_0 *__restrict__ w, const float *__restrict__ x, 
               float *__restrict__ y, int rows, int cols);

void gemv_fp32(const float *__restrict__ w, const float *__restrict__ x, 
               float *__restrict__ y, int rows, int cols);

void rmsnorm(float *o, const float *x, const float *weight, int size, float eps);

void apply_rope(float *vec, int head_dim, int pos, float rope_theta);

void softmax(float *x, int size);

void swiglu(float *output, const float *gate, const float *up, int size);

int sample_argmax(const float *probabilities, int size);

int sample_multinomial(const float *probabilities, int size, float coin);

int sample_topp(float *probabilities, int size, float top_p, float coin);

#endif // KERNELS_H