// Greedy decoding with stock llama.cpp (quant check, roadmap step 6).
//
// Loads a GGUF unchanged through the pinned llama.cpp checkout and reports, for
// each prompt, the token IDs and the logits argmax of each greedy step
// (temperature 0, no samplers). Built by scripts/build_windows.cmd through the
// root CMakeLists.txt; build/bin/llama_greedy.exe sits next to the llama/ggml
// DLLs of the same build.
//
// Usage: llama_greedy <model.gguf> <steps> <prompt> [<prompt> ...]
//
// Environment (strict parse: decimal digits only; an invalid value is an error,
// never a silent fallback):
//   QC_THREADS=<n>       decode and batch thread count, 1..GGML_MAX_N_THREADS
//                        (default 24). CERTHEAD_THREADS is accepted as an alias,
//                        used only when QC_THREADS is unset.
//   QC_NGL=<n>           GPU layers to offload, 0..999 (default 0 = CPU only;
//                        99 offloads every layer). Requires a GPU backend
//                        (CUDA build); QC_NGL>0 without one is an error.
// stdout is unchanged by the settings; one `llama_greedy: threads=…` line on
// stderr reports the counts the context actually uses plus the backend
// (CPU or CUDA), n_gpu_layers and the GPU device name.
//
// On Windows the command line is read as UTF-16 and converted to UTF-8, so
// non-ASCII prompts reach the tokenizer intact (argv alone would be ANSI).
#include "llama.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#endif

#ifndef GGML_MAX_N_THREADS
#define GGML_MAX_N_THREADS 512
#endif

static const int kDefaultThreads = 24;
static const int kDefaultNgl = 0;
static const int kMaxNgl = 999;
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

// Strict decimal parse for 0..max (QC_NGL allows 0 = CPU only).
static bool parse_nonnegative(const char * s, long max, int * out) {
    if (s == nullptr || *s == '\0') return false;
    long v = 0;
    for (const char * p = s; *p; p++) {
        if (*p < '0' || *p > '9') return false;
        v = v * 10 + (*p - '0');
        if (v > max) return false;
    }
    *out = (int) v;
    return true;
}

// Command-line arguments as UTF-8. On Windows the C runtime hands over argv in
// the ANSI code page; re-read the wide command line instead so UTF-8 prompts
// survive (llama_tokenize expects UTF-8).
static std::vector<std::string> utf8_args(int argc, char ** argv) {
    std::vector<std::string> out;
#ifdef _WIN32
    int wargc = 0;
    LPWSTR * wargv = CommandLineToArgvW(GetCommandLineW(), &wargc);
    if (wargv != nullptr && wargc == argc) {
        out.reserve(argc);
        for (int i = 0; i < argc; i++) {
            int len = WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, nullptr, 0, nullptr, nullptr);
            std::vector<char> buf(len > 0 ? len : 1, '\0');
            if (len > 0) WideCharToMultiByte(CP_UTF8, 0, wargv[i], -1, buf.data(), len, nullptr, nullptr);
            out.emplace_back(buf.data());
        }
        LocalFree(wargv);
        return out;
    }
    if (wargv != nullptr) LocalFree(wargv);
#endif
    for (int i = 0; i < argc; i++) out.push_back(argv[i]);
    return out;
}

// "CUDA0" -> "CUDA": the GPU device name without its index (GPU when unknown).
static std::string gpu_backend_name(const char * dev_name) {
    if (dev_name == nullptr || *dev_name == '\0') return "GPU";
    size_t len = strlen(dev_name);
    while (len > 0 && dev_name[len - 1] >= '0' && dev_name[len - 1] <= '9') len--;
    if (len == 0) return "GPU";
    return std::string(dev_name, len);
}

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    const int nargs = (int) args.size();
    if (nargs < 4) {
        fprintf(stderr, "usage: %s model.gguf steps prompt...\n", args[0].c_str());
        return 1;
    }
    int steps = 0;
    if (!parse_positive(args[2].c_str(), kCtx, &steps)) {
        fprintf(stderr, "invalid steps '%s': expected an integer in 1..%d\n", args[2].c_str(), kCtx);
        return 1;
    }
    // QC_THREADS first; CERTHEAD_THREADS honoured only when QC_THREADS is unset.
    const char * threads_env = std::getenv("QC_THREADS");
    const char * threads_source = "QC_THREADS";
    if (threads_env == nullptr) {
        threads_env = std::getenv("CERTHEAD_THREADS");
        threads_source = "CERTHEAD_THREADS";
    }
    int threads = kDefaultThreads;
    if (threads_env != nullptr && !parse_positive(threads_env, GGML_MAX_N_THREADS, &threads)) {
        fprintf(stderr, "invalid %s='%s': expected an integer in 1..%d (unset for the default %d)\n",
                threads_source, threads_env, GGML_MAX_N_THREADS, kDefaultThreads);
        return 1;
    }
    int ngl = kDefaultNgl;
    const char * ngl_env = std::getenv("QC_NGL");
    if (ngl_env != nullptr && !parse_nonnegative(ngl_env, kMaxNgl, &ngl)) {
        fprintf(stderr, "invalid QC_NGL='%s': expected an integer in 0..%d (0 = CPU only, 99 = full GPU offload)\n",
                ngl_env, kMaxNgl);
        return 1;
    }
    llama_backend_init();
    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    const bool has_gpu = gpu_dev != nullptr;
    if (ngl > 0 && !has_gpu) {
        fprintf(stderr, "QC_NGL=%d requested but no GPU backend is available "
                        "(build without CUDA, or no device found); use QC_NGL=0 for CPU\n", ngl);
        return 1;
    }
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(args[1].c_str(), mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", args[1].c_str());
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
    fprintf(stderr, "llama_greedy: threads=%d threads_batch=%d source=%s n_ctx=%d n_vocab=%d "
                    "backend=%s n_gpu_layers=%d device=%s\n",
            (int) llama_n_threads(ctx), (int) llama_n_threads_batch(ctx),
            threads_env != nullptr ? threads_source : "default", kCtx, n_vocab,
            ngl > 0 ? gpu_backend_name(ggml_backend_dev_name(gpu_dev)).c_str() : "CPU", ngl,
            has_gpu ? ggml_backend_dev_description(gpu_dev) : "-");
    for (int pi = 3; pi < nargs; pi++) {
        const char * prompt = args[pi].c_str();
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
