#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "barelm.h"

static void stream_callback(const char *token_str, void *user_data) {
    (void)user_data;
    fputs(token_str, stdout);
    fflush(stdout);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <model.bin> <\"prompt\"> [temperature=0.7] [top_p=0.9] [rep_penalty=1.2] [max_tokens=256]\n", argv[0]);
        return 1;
    }

    srand((unsigned int)time(NULL));

    const char *model_path = argv[1];
    const char *prompt = argv[2];
    float temperature = (argc > 3) ? (float)atof(argv[3]) : 0.7f;
    float top_p = (argc > 4) ? (float)atof(argv[4]) : 0.9f;
    float rep_penalty = (argc > 5) ? (float)atof(argv[5]) : 1.2f;
    int max_tokens = (argc > 6) ? atoi(argv[6]) : 256;

    fprintf(stderr, "[*] Loading model: %s\n", model_path);
    BareLMContext *ctx = barelm_init(model_path);
    if (!ctx) {
        fprintf(stderr, "[!] Error: Failed to load model.\n");
        return 1;
    }
    fprintf(stderr, "[+] Model initialized (T=%.2f, TopP=%.2f, RepPenalty=%.2f, MaxTokens=%d)\n\n",
            temperature, top_p, rep_penalty, max_tokens);

    barelm_generate(ctx, prompt, temperature, top_p, rep_penalty, max_tokens, stream_callback, NULL);

    printf("\n");
    barelm_free(ctx);
    return 0;
}