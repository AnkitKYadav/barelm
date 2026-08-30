#ifndef BARELM_H
#define BARELM_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef _WIN32
  #define BARELM_API __declspec(dllexport)
#else
  #define BARELM_API __attribute__((visibility("default")))
#endif

#define BARELM_MAGIC 0x424D4C4D

typedef enum {
    DTYPE_FP32 = 0,
    DTYPE_FP16 = 1,
    DTYPE_Q8_0 = 2,
    DTYPE_Q4_0 = 3
} DataType;

#pragma pack(push, 1)
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t dim;
    uint32_t hidden_dim;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t vocab_size;
    uint32_t max_seq_len;
    float    rope_theta;
    float    norm_eps;
    uint8_t  padding[16];
} ModelConfig;
#pragma pack(pop)

typedef struct BareLMContext BareLMContext;
typedef void (*TokenCallback)(const char *token_str, void *user_data);

BARELM_API BareLMContext* barelm_init(const char *model_path);
BARELM_API void barelm_free(BareLMContext *ctx);
BARELM_API int barelm_generate(BareLMContext *ctx, const char *prompt, 
                               float temperature, float top_p, float repetition_penalty,
                               int max_tokens, TokenCallback callback, void *user_data);

#endif // BARELM_H