#ifndef TOKENIZER_H
#define TOKENIZER_H

#include <stdint.h>
#include <stddef.h>

typedef struct {
    char *str;
    uint32_t len;
    float score;
} TokenEntry;

typedef struct {
    TokenEntry *vocab;
    uint32_t vocab_size;
    uint32_t max_token_length;
    uint32_t bos_id;
    uint32_t eos_id;
    uint32_t pad_id;
} Tokenizer;

int tokenizer_init(Tokenizer *tok, const uint8_t *data_ptr, uint32_t vocab_size);
void tokenizer_free(Tokenizer *tok);
int tokenizer_encode(const Tokenizer *tok, const char *text, int8_t bos, int8_t eos, 
                     int32_t *tokens, int32_t max_tokens);
const char* tokenizer_decode(const Tokenizer *tok, int32_t prev_token, int32_t token);

#endif // TOKENIZER_H