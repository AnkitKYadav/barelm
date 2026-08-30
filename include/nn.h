#ifndef NN_H
#define NN_H

#include "barelm.h"
#include "arena.h"
#include "quant.h"
#include "tokenizer.h"

typedef struct {
    const BlockQ4_0 *wq;
    const BlockQ4_0 *wk;
    const BlockQ4_0 *wv;
    const BlockQ4_0 *wo;
    const BlockQ4_0 *w_gate;
    const BlockQ4_0 *w_up;
    const BlockQ4_0 *w_down;
    const float *attn_norm;
    const float *ffn_norm;
} LayerWeights;

typedef struct {
    const float *token_embedding_table;
    LayerWeights *layers;
    const float *final_norm;
    const BlockQ4_0 *output_head;
} TransformerWeights;

typedef struct {
    float *k_cache; // Shape: [n_layers, max_seq_len, n_kv_heads, head_dim]
    float *v_cache; // Shape: [n_layers, max_seq_len, n_kv_heads, head_dim]
} KVCache;

typedef struct {
    float *x;           // Current hidden state [dim]
    float *xb;          // Normalized hidden state [dim]
    float *xb2;         // Intermediate buffer [dim]
    float *q;           // Query buffer [n_heads * head_dim]
    float *k;           // Key buffer [n_kv_heads * head_dim]
    float *v;           // Value buffer [n_kv_heads * head_dim]
    float *att_scores;  // Attention score scratchpad [n_heads * max_seq_len]
    float *gate;        // FFN gate buffer [hidden_dim]
    float *up;          // FFN up buffer [hidden_dim]
    float *logits;      // Vocabulary logits [vocab_size]
} ScratchBuffers;

struct BareLMContext {
    ModelConfig config;
    TransformerWeights weights;
    Tokenizer tokenizer;
    KVCache kv_cache;
    ScratchBuffers scratch;
    MemoryArena static_arena;
    MemoryArena scratch_arena;
    void *mmap_handle;
    uint8_t *raw_data;
    size_t raw_size;
};

void forward_transformer(BareLMContext *ctx, int token, int pos);

#endif // NN_H