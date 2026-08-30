#include "kernels.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(_MSC_VER) && !defined(__restrict__)
#define __restrict__ __restrict
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>

void gemv_q4_0(const BlockQ4_0 *__restrict__ w, const float *__restrict__ x, 
               float *__restrict__ y, int rows, int cols) {
    const int blocks_per_row = cols / QK4_0;
    int r;

    #pragma omp parallel for schedule(static)
    for (r = 0; r < rows; ++r) {
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        const BlockQ4_0 *row_w = &w[r * blocks_per_row];
        int b;

        for (b = 0; b < blocks_per_row; ++b) {
            float d = fp16_to_fp32(row_w[b].d);
            __m256 vscale = _mm256_set1_ps(d);

            const float *px = &x[b * QK4_0];
            __m256 x0 = _mm256_loadu_ps(px + 0);
            __m256 x1 = _mm256_loadu_ps(px + 8);
            __m256 x2 = _mm256_loadu_ps(px + 16);
            __m256 x3 = _mm256_loadu_ps(px + 24);

            __m128i raw = _mm_loadu_si128((const __m128i*)row_w[b].qs);
            __m128i mask = _mm_set1_epi8(0x0F);
            __m128i offset = _mm_set1_epi8(8);

            __m128i low = _mm_sub_epi8(_mm_and_si128(raw, mask), offset);
            __m128i high = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(raw, 4), mask), offset);

            __m256i sign_lo0 = _mm256_cvtepi8_epi32(low);
            __m256i sign_lo1 = _mm256_cvtepi8_epi32(_mm_srli_si128(low, 8));
            __m256i sign_hi0 = _mm256_cvtepi8_epi32(high);
            __m256i sign_hi1 = _mm256_cvtepi8_epi32(_mm_srli_si128(high, 8));

            __m256 w0 = _mm256_mul_ps(_mm256_cvtepi32_ps(sign_lo0), vscale);
            __m256 w1 = _mm256_mul_ps(_mm256_cvtepi32_ps(sign_lo1), vscale);
            __m256 w2 = _mm256_mul_ps(_mm256_cvtepi32_ps(sign_hi0), vscale);
            __m256 w3 = _mm256_mul_ps(_mm256_cvtepi32_ps(sign_hi1), vscale);

            acc0 = _mm256_fmadd_ps(w0, x0, acc0);
            acc1 = _mm256_fmadd_ps(w1, x1, acc1);
            acc0 = _mm256_fmadd_ps(w2, x2, acc0);
            acc1 = _mm256_fmadd_ps(w3, x3, acc1);
        }

        __m256 total = _mm256_add_ps(acc0, acc1);
        __m128 hi = _mm256_extractf128_ps(total, 1);
        __m128 lo = _mm256_castps256_ps128(total);
        __m128 sum128 = _mm_add_ps(lo, hi);
        sum128 = _mm_hadd_ps(sum128, sum128);
        sum128 = _mm_hadd_ps(sum128, sum128);
        y[r] = _mm_cvtss_f32(sum128);
    }
}

void rmsnorm(float *o, const float *x, const float *weight, int size, float eps) {
    __m256 vsum = _mm256_setzero_ps();
    int i;
    for (i = 0; i < size; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        vsum = _mm256_fmadd_ps(vx, vx, vsum);
    }

    __m128 hi = _mm256_extractf128_ps(vsum, 1);
    __m128 lo = _mm256_castps256_ps128(vsum);
    __m128 sum128 = _mm_add_ps(lo, hi);
    sum128 = _mm_hadd_ps(sum128, sum128);
    sum128 = _mm_hadd_ps(sum128, sum128);
    float sum = _mm_cvtss_f32(sum128);

    float scale = 1.0f / sqrtf((sum / (float)size) + eps);
    __m256 vscale = _mm256_set1_ps(scale);

    for (i = 0; i < size; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        __m256 vw = _mm256_loadu_ps(weight + i);
        __m256 vout = _mm256_mul_ps(_mm256_mul_ps(vx, vscale), vw);
        _mm256_storeu_ps(o + i, vout);
    }
}

#else

void gemv_q4_0(const BlockQ4_0 *__restrict__ w, const float *__restrict__ x, 
               float *__restrict__ y, int rows, int cols) {
    const int blocks_per_row = cols / QK4_0;
    int r;
    for (r = 0; r < rows; ++r) {
        float sum = 0.0f;
        const BlockQ4_0 *row = &w[r * blocks_per_row];
        int b;
        for (b = 0; b < blocks_per_row; ++b) {
            float d = fp16_to_fp32(row[b].d);
            const float *xb = &x[b * QK4_0];
            int i;
            for (i = 0; i < 16; ++i) {
                uint8_t byte = row[b].qs[i];
                int8_t q0 = (int8_t)(byte & 0x0F) - 8;
                int8_t q1 = (int8_t)(byte >> 4) - 8;
                sum += (q0 * d) * xb[i];
                sum += (q1 * d) * xb[i + 16];
            }
        }
        y[r] = sum;
    }
}

void rmsnorm(float *o, const float *x, const float *weight, int size, float eps) {
    float sum = 0.0f;
    int i;
    for (i = 0; i < size; ++i) sum += x[i] * x[i];
    float scale = 1.0f / sqrtf((sum / (float)size) + eps);
    for (i = 0; i < size; ++i) o[i] = x[i] * scale * weight[i];
}
#endif

void gemv_fp32(const float *__restrict__ w, const float *__restrict__ x, 
               float *__restrict__ y, int rows, int cols) {
    int r;
    for (r = 0; r < rows; ++r) {
        float sum = 0.0f;
        const float *row = &w[r * cols];
        int c;
        for (c = 0; c < cols; ++c) {
            sum += row[c] * x[c];
        }
        y[r] = sum;
    }
}

void apply_rope(float *vec, int head_dim, int pos, float rope_theta) {
    int half = head_dim / 2;
    int i;
    for (i = 0; i < half; ++i) {
        float theta = 1.0f / powf(rope_theta, (float)(2 * i) / (float)head_dim);
        float m_theta = (float)pos * theta;
        float cos_val = cosf(m_theta);
        float sin_val = sinf(m_theta);

        float v0 = vec[i];
        float v1 = vec[i + half];

        vec[i]        = v0 * cos_val - v1 * sin_val;
        vec[i + half] = v0 * sin_val + v1 * cos_val;
    }
}

void softmax(float *x, int size) {
    float max_val = x[0];
    int i;
    for (i = 1; i < size; ++i) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (i = 0; i < size; ++i) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    float inv_sum = 1.0f / sum;
    for (i = 0; i < size; ++i) {
        x[i] *= inv_sum;
    }
}

void swiglu(float *output, const float *gate, const float *up, int size) {
    int i;
    for (i = 0; i < size; ++i) {
        float g = gate[i];
        float silu = g / (1.0f + expf(-g));
        output[i] = silu * up[i];
    }
}

int sample_argmax(const float *probabilities, int size) {
    int max_i = 0;
    float max_p = probabilities[0];
    int i;
    for (i = 1; i < size; ++i) {
        if (probabilities[i] > max_p) {
            max_i = i;
            max_p = probabilities[i];
        }
    }
    return max_i;
}

int sample_multinomial(const float *probabilities, int size, float coin) {
    float cdf = 0.0f;
    int i;
    for (i = 0; i < size; ++i) {
        cdf += probabilities[i];
        if (coin < cdf) return i;
    }
    return size - 1;
}

typedef struct {
    float prob;
    int index;
} ProbIndex;

static int compare_prob_index(const void *a, const void *b) {
    float pa = ((const ProbIndex *)a)->prob;
    float pb = ((const ProbIndex *)b)->prob;
    if (pb > pa) return 1;
    if (pb < pa) return -1;
    return 0;
}

int sample_topp(float *probabilities, int size, float top_p, float coin) {
    ProbIndex *list = (ProbIndex *)malloc(size * sizeof(ProbIndex));
    int i;
    for (i = 0; i < size; ++i) {
        list[i].prob = probabilities[i];
        list[i].index = i;
    }
    qsort(list, size, sizeof(ProbIndex), compare_prob_index);

    float cumulative = 0.0f;
    int last_idx = size - 1;
    for (i = 0; i < size; ++i) {
        cumulative += list[i].prob;
        if (cumulative >= top_p) {
            last_idx = i;
            break;
        }
    }

    float r = coin * cumulative;
    float running = 0.0f;
    int sampled_token = list[0].index;
    for (i = 0; i <= last_idx; ++i) {
        running += list[i].prob;
        if (r < running) {
            sampled_token = list[i].index;
            break;
        }
    }

    free(list);
    return sampled_token;
}