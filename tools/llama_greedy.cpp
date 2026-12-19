// Greedy decoding with stock llama.cpp (roadmap step 6).
//
// Loads the official GGUF unchanged through the pinned llama.cpp checkout and
// reports, for each prompt, the token IDs and the logits argmax of each greedy
// step (temperature 0, no samplers). Built against the pinned checkout:
//   g++ -O2 -std=c++17 tools/llama_greedy.cpp -I$LLAMA/include -I$LLAMA/ggml/include \
//       -L$LLAMA/build/bin -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,$LLAMA/build/bin \
//       -o build/llama_greedy
//
// Usage: llama_greedy <model.gguf> <steps> <prompt> [<prompt> ...]
//
// CPU only (n_gpu_layers = 0). CERTHEAD_THREADS=<n> sets both the decode and the
// batch thread count (decimal digits only, 1..GGML_MAX_N_THREADS); unset keeps
// the default of 24. An invalid value is an error, never a silent fallback.
// stdout is unchanged by the setting; one `llama_greedy: threads=…` line on
// stderr reports the counts the context actually uses.
#include "llama.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifndef GGML_MAX_N_THREADS
#define GGML_MAX_N_THREADS 512
#endif

static const int kDefaultThreads = 24;
static const int kCtx = 1024;

// Strict decimal parse: digits only (no sign, spaces or suffix), value in 1..max.
static bool parse_positive(const char * s, long max, int * out) {
    if (s == nullptr || *s == '\0') return false;
    long v = 0;
    for (const char * p = s; *p; p++) {
        if (*p < '0' || *p > '9') return false;
        v = v * 10 + (*p - '0');
        if (v > max) return false;
    }
    if (v < 1) return false;
    *out = (int) v;
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s model.gguf steps prompt...\n", argv[0]);
        return 1;
    }
    int steps = 0;
    if (!parse_positive(argv[2], kCtx, &steps)) {
        fprintf(stderr, "invalid steps '%s': expected an integer in 1..%d\n", argv[2], kCtx);
        return 1;
    }
    int threads = kDefaultThreads;
    const char * threads_env = std::getenv("CERTHEAD_THREADS");
    if (threads_env != nullptr && !parse_positive(threads_env, GGML_MAX_N_THREADS, &threads)) {
        fprintf(stderr, "invalid CERTHEAD_THREADS='%s': expected an integer in 1..%d (unset for the default %d)\n",
                threads_env, GGML_MAX_N_THREADS, kDefaultThreads);
        return 1;
    }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = kCtx;
    cp.n_batch = kCtx;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        return 1;
    }
    fprintf(stderr, "llama_greedy: threads=%d threads_batch=%d source=%s n_ctx=%d n_vocab=%d\n",
            (int) llama_n_threads(ctx), (int) llama_n_threads_batch(ctx),
            threads_env != nullptr ? "CERTHEAD_THREADS" : "default", kCtx, n_vocab);
    for (int pi = 3; pi < argc; pi++) {
        const char * prompt = argv[pi];
        std::vector<llama_token> toks(kCtx);
        int n = llama_tokenize(vocab, prompt, (int) strlen(prompt), toks.data(), (int) toks.size(), true, true);
        if (n < 0) {
            toks.resize(-n);
            n = llama_tokenize(vocab, prompt, (int) strlen(prompt), toks.data(), (int) toks.size(), true, true);
        }
        if (n <= 0) {
            fprintf(stderr, "prompt %d: tokenized to %d tokens\n", pi - 3, n);
            return 1;
        }
        // the prompt plus steps - 1 generated tokens must fit the context
        if ((long) n + steps - 1 > kCtx) {
            fprintf(stderr, "prompt %d: %d prompt tokens + %d steps exceed n_ctx=%d\n", pi - 3, n, steps, kCtx);
            return 1;
        }
        toks.resize(n);
        llama_memory_clear(llama_get_memory(ctx), true);
        printf("prompt %d ids:", pi - 3);
        for (auto t : toks) printf(" %d", (int) t);
        printf("\ntokens:");
        if (llama_decode(ctx, llama_batch_get_one(toks.data(), (int) toks.size())) != 0) {
            fprintf(stderr, "decode failed\n");
            return 1;
        }
        int step0_best = -1;
        int step0_finite = -1;
        float step0_score = 0.0f;
        for (int s = 0; s < steps; s++) {
            const float * logits = llama_get_logits_ith(ctx, -1);
            if (logits == nullptr) {
                fprintf(stderr, "no logits at prompt %d step %d\n", pi - 3, s);
                return 1;
            }
            int best = 0;
            for (int i = 1; i < n_vocab; i++) {
                if (logits[i] > logits[best]) best = i;
            }
            if (s == 0) {
                step0_best = best;
                step0_score = logits[best];
                step0_finite = 0;
                for (int i = 0; i < n_vocab; i++) {
                    if (logits[i] > -1e30f) step0_finite++;
                }
            }
            printf(" %d", best);
            if (s + 1 < steps) {
                llama_token tok = best;
                if (llama_decode(ctx, llama_batch_get_one(&tok, 1)) != 0) {
                    fprintf(stderr, "decode failed\n");
                    return 1;
                }
            }
        }
        printf("\nstep0: best=%d score=%.7f finite=%d\n", step0_best, (double) step0_score, step0_finite);
        fflush(stdout);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
