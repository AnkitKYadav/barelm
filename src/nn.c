#include "nn.h"
#include "kernels.h"
#include "mmap_loader.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

void forward_transformer(BareLMContext *ctx, int token, int pos) {
    ModelConfig *cfg = &ctx->config;
    TransformerWeights *w = &ctx->weights;
    ScratchBuffers *s = &ctx->scratch;
    KVCache *kv = &ctx->kv_cache;

    int dim = cfg->dim;
    int hidden_dim = cfg->hidden_dim;
    int head_dim = dim / cfg->n_heads;
    int n_heads = cfg->n_heads;
    int n_kv_heads = cfg->n_kv_heads;
    int kv_mul = n_heads / n_kv_heads;

    // 1. Embedding lookup
    const float *content_row = &w->token_embedding_table[token * dim];
    memcpy(s->x, content_row, dim * sizeof(float));

    // 2. Transformer layers
    for (uint32_t l = 0; l < cfg->n_layers; ++l) {
        LayerWeights *lw = &w->layers[l];

        // Attn RMSNorm
        rmsnorm(s->xb, s->x, lw->attn_norm, dim, cfg->norm_eps);

        // Q, K, V Projections
        gemv_q4_0(lw->wq, s->xb, s->q, dim, dim);
        gemv_q4_0(lw->wk, s->xb, s->k, n_kv_heads * head_dim, dim);
        gemv_q4_0(lw->wv, s->xb, s->v, n_kv_heads * head_dim, dim);

        // Apply RoPE
        for (int h = 0; h < n_heads; ++h) {
            apply_rope(&s->q[h * head_dim], head_dim, pos, cfg->rope_theta);
        }
        for (int h = 0; h < n_kv_heads; ++h) {
            apply_rope(&s->k[h * head_dim], head_dim, pos, cfg->rope_theta);
        }

        // Cache Key & Value
        size_t kv_offset = ((size_t)l * cfg->max_seq_len * n_kv_heads + (size_t)pos * n_kv_heads) * head_dim;
        memcpy(&kv->k_cache[kv_offset], s->k, n_kv_heads * head_dim * sizeof(float));
        memcpy(&kv->v_cache[kv_offset], s->v, n_kv_heads * head_dim * sizeof(float));

        // Grouped-Query Multi-Head Attention
        int h;
        #pragma omp parallel for schedule(static)
        for (h = 0; h < n_heads; ++h) {
            int kv_h = h / kv_mul;
            float *q_head = &s->q[h * head_dim];
            float *att_head = &s->att_scores[h * cfg->max_seq_len];

            for (int t = 0; t <= pos; ++t) {
                size_t past_kv_off = ((size_t)l * cfg->max_seq_len * n_kv_heads + (size_t)t * n_kv_heads + kv_h) * head_dim;
                float *k_head = &kv->k_cache[past_kv_off];

                float score = 0.0f;
                for (int i = 0; i < head_dim; ++i) {
                    score += q_head[i] * k_head[i];
                }
                att_head[t] = score / sqrtf((float)head_dim);
            }

            softmax(att_head, pos + 1);

            float *xb_head = &s->xb[h * head_dim];
            memset(xb_head, 0, head_dim * sizeof(float));

            for (int t = 0; t <= pos; ++t) {
                size_t past_v_off = ((size_t)l * cfg->max_seq_len * n_kv_heads + (size_t)t * n_kv_heads + kv_h) * head_dim;
                float *v_head = &kv->v_cache[past_v_off];
                float a = att_head[t];
                for (int i = 0; i < head_dim; ++i) {
                    xb_head[i] += a * v_head[i];
                }
            }
        }

        // Out Projection & Residual
        gemv_q4_0(lw->wo, s->xb, s->xb2, dim, dim);
        for (int i = 0; i < dim; ++i) s->x[i] += s->xb2[i];

        // FFN RMSNorm
        rmsnorm(s->xb, s->x, lw->ffn_norm, dim, cfg->norm_eps);

        // SwiGLU FFN
        gemv_q4_0(lw->w_gate, s->xb, s->gate, hidden_dim, dim);
        gemv_q4_0(lw->w_up, s->xb, s->up, hidden_dim, dim);
        swiglu(s->gate, s->gate, s->up, hidden_dim);
        gemv_q4_0(lw->w_down, s->gate, s->xb2, dim, hidden_dim);

        // Residual
        for (int i = 0; i < dim; ++i) s->x[i] += s->xb2[i];
    }

    // 3. Final Norm & Classifier Head
    rmsnorm(s->x, s->x, w->final_norm, dim, cfg->norm_eps);
    gemv_q4_0(w->output_head, s->x, s->logits, cfg->vocab_size, dim);
}

BareLMContext* barelm_init(const char *model_path) {
    BareLMContext *ctx = (BareLMContext *)calloc(1, sizeof(BareLMContext));
    MmapBuffer *mmap_buf = (MmapBuffer *)malloc(sizeof(MmapBuffer));
    
    if (mmap_open(model_path, mmap_buf) != 0) {
        free(mmap_buf);
        free(ctx);
        return NULL;
    }

    ctx->mmap_handle = mmap_buf;
    ctx->raw_data = (uint8_t *)mmap_buf->data;
    ctx->raw_size = mmap_buf->size;

    memcpy(&ctx->config, ctx->raw_data, sizeof(ModelConfig));
    uint8_t *ptr = ctx->raw_data + sizeof(ModelConfig);

    uint32_t vocab_size = *(uint32_t *)ptr;
    ptr += 4;
    tokenizer_init(&ctx->tokenizer, ptr, vocab_size);

    for (uint32_t i = 0; i < vocab_size; ++i) {
        uint32_t len = *(uint32_t *)ptr;
        ptr += 4 + len + 4;
    }

    uintptr_t cur = (uintptr_t)ptr;
    ptr = (uint8_t *)((cur + 63) & ~63);

    ModelConfig *cfg = &ctx->config;
    size_t kv_elements = 2 * (size_t)cfg->n_layers * cfg->max_seq_len * cfg->n_kv_heads * (cfg->dim / cfg->n_heads);
    ctx->kv_cache.k_cache = (float *)malloc(kv_elements * sizeof(float) / 2);
    ctx->kv_cache.v_cache = (float *)malloc(kv_elements * sizeof(float) / 2);

    ctx->scratch.x = (float *)malloc(cfg->dim * sizeof(float));
    ctx->scratch.xb = (float *)malloc(cfg->dim * sizeof(float));
    ctx->scratch.xb2 = (float *)malloc(cfg->dim * sizeof(float));
    ctx->scratch.q = (float *)malloc(cfg->dim * sizeof(float));
    ctx->scratch.k = (float *)malloc(cfg->n_kv_heads * (cfg->dim / cfg->n_heads) * sizeof(float));
    ctx->scratch.v = (float *)malloc(cfg->n_kv_heads * (cfg->dim / cfg->n_heads) * sizeof(float));
    ctx->scratch.att_scores = (float *)malloc(cfg->n_heads * cfg->max_seq_len * sizeof(float));
    ctx->scratch.gate = (float *)malloc(cfg->hidden_dim * sizeof(float));
    ctx->scratch.up = (float *)malloc(cfg->hidden_dim * sizeof(float));
    ctx->scratch.logits = (float *)malloc(cfg->vocab_size * sizeof(float));

    ctx->weights.layers = (LayerWeights *)calloc(cfg->n_layers, sizeof(LayerWeights));
    
    ctx->weights.token_embedding_table = (const float *)ptr;
    ptr += cfg->vocab_size * cfg->dim * sizeof(float);
    ptr = (uint8_t *)(((uintptr_t)ptr + 63) & ~63);

    for (uint32_t l = 0; l < cfg->n_layers; ++l) {
        ctx->weights.layers[l].attn_norm = (const float *)ptr;
        ptr += cfg->dim * sizeof(float);
        ptr = (uint8_t *)(((uintptr_t)ptr + 63) & ~63);

        ctx->weights.layers[l].wq = (const BlockQ4_0 *)ptr;
        ptr += (cfg->dim * cfg->dim / QK4_0) * sizeof(BlockQ4_0);
        ptr = (uint8_t *)(((uintptr_t)ptr + 63) & ~63);

        ctx->weights.layers[l].wk = (const BlockQ4_0 *)ptr;
        ptr += (cfg->n_kv_heads * (cfg->dim / cfg->n_heads) * cfg->dim / QK4_0) * sizeof(BlockQ4_0);
        ptr = (uint8_t *)(((uintptr_t)ptr + 63) & ~63);

        ctx->weights.layers[l].wv = (const BlockQ4_0 *)ptr;
        ptr += (cfg->n_kv_heads * (cfg->dim / cfg->n_heads) * cfg->dim / QK4_0) * sizeof(BlockQ4_0);
        ptr = (uint8_t *)(((uintptr_t)ptr + 63) & ~63);

        ctx->weights.layers[l].wo = (const BlockQ4_0 *)ptr;
        ptr += (cfg->dim * cfg->dim / QK4_0) * sizeof(BlockQ4_0);
        ptr = (uint8_t *)(((uintptr_t)ptr + 63) & ~63);

        ctx->weights.layers[l].ffn_norm = (const float *)ptr;
        ptr += cfg->dim * sizeof(float);
        ptr = (uint8_t *)(((uintptr_t)ptr + 63) & ~63);

        ctx->weights.layers[l].w_gate = (const BlockQ4_0 *)ptr;
        ptr += (cfg->hidden_dim * cfg->dim / QK4_0) * sizeof(BlockQ4_0);
        ptr = (uint8_t *)(((uintptr_t)ptr + 63) & ~63);

        ctx->weights.layers[l].w_up = (const BlockQ4_0 *)ptr;
        ptr += (cfg->hidden_dim * cfg->dim / QK4_0) * sizeof(BlockQ4_0);
        ptr = (uint8_t *)(((uintptr_t)ptr + 63) & ~63);

        ctx->weights.layers[l].w_down = (const BlockQ4_0 *)ptr;
        ptr += (cfg->dim * cfg->hidden_dim / QK4_0) * sizeof(BlockQ4_0);
        ptr = (uint8_t *)(((uintptr_t)ptr + 63) & ~63);
    }

    ctx->weights.final_norm = (const float *)ptr;
    ptr += cfg->dim * sizeof(float);
    ptr = (uint8_t *)(((uintptr_t)ptr + 63) & ~63);

    ctx->weights.output_head = (const BlockQ4_0 *)ptr;

    return ctx;
}

int barelm_generate(BareLMContext *ctx, const char *prompt, 
                    float temperature, float top_p, float repetition_penalty,
                    int max_tokens, TokenCallback callback, void *user_data) {
    int32_t *prompt_tokens = (int32_t *)malloc(ctx->config.max_seq_len * sizeof(int32_t));
    int32_t *history = (int32_t *)malloc(ctx->config.max_seq_len * sizeof(int32_t));
    
    int n_prompt = tokenizer_encode(&ctx->tokenizer, prompt, 1, 0, prompt_tokens, ctx->config.max_seq_len);

    int token = prompt_tokens[0];
    int pos = 0;
    int total_history = 0;

    // Prefill prompt
    while (pos < n_prompt - 1) {
        history[total_history++] = token;
        forward_transformer(ctx, token, pos);
        pos++;
        token = prompt_tokens[pos];
    }
    history[total_history++] = token;

    // Decode loop
    int generated = 0;
    while (pos < (int)ctx->config.max_seq_len && generated < max_tokens) {
        forward_transformer(ctx, token, pos);

        // Apply Repetition Penalty to recently generated tokens (window = 64)
        if (repetition_penalty > 1.0f) {
            int start_idx = (total_history > 64) ? total_history - 64 : 0;
            for (int i = start_idx; i < total_history; ++i) {
                int prev = history[i];
                if (ctx->scratch.logits[prev] > 0.0f) {
                    ctx->scratch.logits[prev] /= repetition_penalty;
                } else {
                    ctx->scratch.logits[prev] *= repetition_penalty;
                }
            }
        }

        int next_token;
        if (temperature <= 0.0f) {
            next_token = sample_argmax(ctx->scratch.logits, ctx->config.vocab_size);
        } else {
            for (uint32_t i = 0; i < ctx->config.vocab_size; ++i) {
                ctx->scratch.logits[i] /= temperature;
            }
            softmax(ctx->scratch.logits, ctx->config.vocab_size);
            float coin = (float)rand() / (float)RAND_MAX;
            next_token = sample_topp(ctx->scratch.logits, ctx->config.vocab_size, top_p, coin);
        }

        if (next_token == (int)ctx->tokenizer.eos_id) break;

        const char *token_str = tokenizer_decode(&ctx->tokenizer, token, next_token);
        if (token_str[0] == '\0') break; // Clean EOS termination

        if (callback) {
            callback(token_str, user_data);
        }

        history[total_history++] = next_token;
        token = next_token;
        pos++;
        generated++;
    }

    free(prompt_tokens);
    free(history);
    return generated;
}

void barelm_free(BareLMContext *ctx) {
    if (!ctx) return;
    tokenizer_free(&ctx->tokenizer);

    free(ctx->kv_cache.k_cache);
    free(ctx->kv_cache.v_cache);

    free(ctx->scratch.x);
    free(ctx->scratch.xb);
    free(ctx->scratch.xb2);
    free(ctx->scratch.q);
    free(ctx->scratch.k);
    free(ctx->scratch.v);
    free(ctx->scratch.att_scores);
    free(ctx->scratch.gate);
    free(ctx->scratch.up);
    free(ctx->scratch.logits);

    if (ctx->weights.layers) free(ctx->weights.layers);

    if (ctx->mmap_handle) {
        mmap_close((MmapBuffer *)ctx->mmap_handle);
        free(ctx->mmap_handle);
    }
    free(ctx);
}