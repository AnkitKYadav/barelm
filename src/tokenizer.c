#include "tokenizer.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

// Reverse map for GPT-2 / LLaMA byte-level BPE unicode characters back to raw 8-bit bytes
static uint8_t unicode_to_byte_map[512];
static int map_initialized = 0;

static void init_byte_map(void) {
    if (map_initialized) return;
    memset(unicode_to_byte_map, 0, sizeof(unicode_to_byte_map));

    int n = 0;
    for (int b = 0; b < 256; ++b) {
        int is_printable = (b >= '!' && b <= '~') || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        if (is_printable) {
            unicode_to_byte_map[b] = (uint8_t)b;
        } else {
            unicode_to_byte_map[256 + n] = (uint8_t)b;
            n++;
        }
    }
    map_initialized = 1;
}

int tokenizer_init(Tokenizer *tok, const uint8_t *data_ptr, uint32_t vocab_size) {
    init_byte_map();
    tok->vocab_size = vocab_size;
    tok->vocab = (TokenEntry *)malloc(vocab_size * sizeof(TokenEntry));
    tok->max_token_length = 0;
    tok->bos_id = 1;
    tok->eos_id = 2;
    tok->pad_id = 0;

    const uint8_t *ptr = data_ptr;
    for (uint32_t i = 0; i < vocab_size; ++i) {
        uint32_t len = *(const uint32_t *)ptr;
        ptr += 4;
        
        tok->vocab[i].len = len;
        tok->vocab[i].str = (char *)malloc(len + 1);
        memcpy(tok->vocab[i].str, ptr, len);
        tok->vocab[i].str[len] = '\0';
        ptr += len;

        tok->vocab[i].score = *(const float *)ptr;
        ptr += 4;

        if (len > tok->max_token_length) {
            tok->max_token_length = len;
        }
    }
    return 0;
}

void tokenizer_free(Tokenizer *tok) {
    if (tok->vocab) {
        for (uint32_t i = 0; i < tok->vocab_size; ++i) {
            free(tok->vocab[i].str);
        }
        free(tok->vocab);
        tok->vocab = NULL;
    }
}

// Convert input plain text to GPT-2 Byte-Level representation
static char* preprocess_text(const char *text) {
    init_byte_map();
    size_t in_len = strlen(text);
    char *out = (char *)malloc(in_len * 4 + 1);
    size_t out_idx = 0;

    for (size_t i = 0; i < in_len; ++i) {
        uint8_t b = (uint8_t)text[i];
        int is_printable = (b >= '!' && b <= '~') || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
        if (is_printable) {
            out[out_idx++] = (char)b;
        } else {
            // Find unicode index for this non-printable byte
            int n = 0;
            for (int candidate = 0; candidate < 256; ++candidate) {
                int p = (candidate >= '!' && candidate <= '~') || (candidate >= 161 && candidate <= 172) || (candidate >= 174 && candidate <= 255);
                if (!p) {
                    if (candidate == b) {
                        uint32_t cp = 256 + n;
                        // Encode cp in UTF-8
                        out[out_idx++] = (char)(0xC0 | (cp >> 6));
                        out[out_idx++] = (char)(0x80 | (cp & 0x3F));
                        break;
                    }
                    n++;
                }
            }
        }
    }
    out[out_idx] = '\0';
    return out;
}

int tokenizer_encode(const Tokenizer *tok, const char *text, int8_t bos, int8_t eos, 
                     int32_t *tokens, int32_t max_tokens) {
    int32_t count = 0;
    if (bos && count < max_tokens) tokens[count++] = (int32_t)tok->bos_id;

    char *processed = preprocess_text(text);
    size_t text_len = strlen(processed);
    size_t pos = 0;

    while (pos < text_len && count < max_tokens) {
        int best_id = -1;
        size_t best_len = 0;

        for (uint32_t i = 0; i < tok->vocab_size; ++i) {
            uint32_t len = tok->vocab[i].len;
            if (len <= (text_len - pos) && len > best_len) {
                if (memcmp(tok->vocab[i].str, processed + pos, len) == 0) {
                    best_id = (int)i;
                    best_len = len;
                }
            }
        }

        if (best_id != -1) {
            tokens[count++] = best_id;
            pos += best_len;
        } else {
            pos++;
        }
    }

    free(processed);
    if (eos && count < max_tokens) tokens[count++] = (int32_t)tok->eos_id;
    return count;
}

static char decode_buf[1024];

const char* tokenizer_decode(const Tokenizer *tok, int32_t prev_token, int32_t token) {
    (void)prev_token;
    if (token < 0 || (uint32_t)token >= tok->vocab_size) return "";

    // Stop output on special end tokens
    const char *raw_str = tok->vocab[token].str;
    if (strcmp(raw_str, "<|endoftext|>") == 0 || 
        strcmp(raw_str, "<|im_end|>") == 0 || 
        strcmp(raw_str, "<|eot_id|>") == 0) {
        return "";
    }

    init_byte_map();
    const uint8_t *raw = (const uint8_t *)raw_str;
    size_t raw_len = tok->vocab[token].len;
    size_t out_idx = 0;

    for (size_t i = 0; i < raw_len && out_idx < sizeof(decode_buf) - 1; ) {
        if ((raw[i] & 0x80) == 0) {
            decode_buf[out_idx++] = (char)raw[i];
            i += 1;
        } else if ((raw[i] & 0xE0) == 0xC0 && (i + 1 < raw_len)) {
            uint32_t cp = ((raw[i] & 0x1F) << 6) | (raw[i + 1] & 0x3F);
            if (cp < 512 && unicode_to_byte_map[cp] != 0) {
                decode_buf[out_idx++] = (char)unicode_to_byte_map[cp];
            } else {
                decode_buf[out_idx++] = (char)raw[i];
                decode_buf[out_idx++] = (char)raw[i + 1];
            }
            i += 2;
        } else {
            decode_buf[out_idx++] = (char)raw[i++];
        }
    }
    decode_buf[out_idx] = '\0';
    return decode_buf;
}