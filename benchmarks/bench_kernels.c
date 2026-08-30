#define _POSIX_C_SOURCE 200112L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include "quant.h"
#include "kernels.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static inline double get_time_ns(void) {
    LARGE_INTEGER freq, count;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&count);
    return (double)count.QuadPart / (double)freq.QuadPart * 1e9;
}
#else
static inline double get_time_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
#endif

static void run_gemv_benchmark(int rows, int cols, int iterations) {
    int blocks_per_row = cols / QK4_0;
    size_t weight_size = (size_t)rows * blocks_per_row * sizeof(BlockQ4_0);
    
    BlockQ4_0 *weights = NULL;
    float *x = NULL;
    float *y = NULL;

#if defined(_MSC_VER) || defined(__MINGW32__)
    weights = (BlockQ4_0 *)_aligned_malloc(weight_size, 64);
    x = (float *)_aligned_malloc(cols * sizeof(float), 64);
    y = (float *)_aligned_malloc(rows * sizeof(float), 64);
#else
    if (posix_memalign((void **)&weights, 64, weight_size) != 0 ||
        posix_memalign((void **)&x, 64, (size_t)cols * sizeof(float)) != 0 ||
        posix_memalign((void **)&y, 64, (size_t)rows * sizeof(float)) != 0) {
        fprintf(stderr, "Allocation failed\n");
        return;
    }
#endif

    for (size_t i = 0; i < (size_t)rows * blocks_per_row; ++i) {
        weights[i].d = fp32_to_fp16(0.05f);
        memset(weights[i].qs, 0x5A, sizeof(weights[i].qs));
    }
    for (int i = 0; i < cols; ++i) x[i] = 1.0f;

    for (int i = 0; i < 10; ++i) {
        gemv_q4_0(weights, x, y, rows, cols);
    }

    double start_ns = get_time_ns();
    for (int i = 0; i < iterations; ++i) {
        gemv_q4_0(weights, x, y, rows, cols);
    }
    double elapsed_ns = get_time_ns() - start_ns;

    double avg_latency_us = (elapsed_ns / iterations) / 1000.0;
    double total_flops = 2.0 * (double)rows * (double)cols;
    double gflops = (total_flops / (avg_latency_us * 1e-6)) / 1e9;
    double bytes_transferred = (double)weight_size + (double)cols * 4.0 + (double)rows * 4.0;
    double bandwidth_gbs = (bytes_transferred / (avg_latency_us * 1e-6)) / 1e9;

    printf("[GEMV Q4_0] Shape: [%5d x %5d] | Latency: %8.2f us | Compute: %6.2f GFLOPS | Bandwidth: %6.2f GB/s\n",
           rows, cols, avg_latency_us, gflops, bandwidth_gbs);

#if defined(_MSC_VER) || defined(__MINGW32__)
    _aligned_free(weights);
    _aligned_free(x);
    _aligned_free(y);
#else
    free(weights);
    free(x);
    free(y);
#endif
}

int main(void) {
    printf("==================================================================================\n");
    printf("                  barelm Linear Algebra Kernel Benchmark Matrix                    \n");
    printf("==================================================================================\n");

    int iterations = 1000;
    run_gemv_benchmark(576, 576, iterations);
    run_gemv_benchmark(1536, 576, iterations);
    run_gemv_benchmark(896, 896, iterations);
    run_gemv_benchmark(4864, 896, iterations);
    run_gemv_benchmark(1536, 1536, iterations);
    run_gemv_benchmark(8960, 1536, iterations);

    printf("==================================================================================\n");
    return 0;
}