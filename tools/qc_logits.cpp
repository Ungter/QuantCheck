// Per-position logit statistics with stock llama.cpp (quant check, roadmap 1-2).
//
// Usage:
//   qc_logits --mode gen|force --model <model.gguf> --prompts <file.json>
//             --out <out.jsonl> [--k 32] [--steps 64] [--chat] [--no-bos]
//             [--stop-eog]
//
// gen   greedy decode from each prompt; per generated position: token, top-k
//       ids + log-probabilities (nats), log-sum-exp of the full logits, top-1
//       margin.
// force prompt tokens + a reference continuation in ONE batched decode per
//       sequence; the same per-position stats plus the log-probability and rank
//       of the reference token.
//
// Definitions (fixed here, used by quantcheck/metrics.py):
//   logprob(i) = logits[i] - lse,  lse = log sum_j exp(logits[j])
//   margin     = logprob(top1) - logprob(top2) = logits[top1] - logits[top2]  (nats)
//   rank(i)    = 1 + number of tokens with logits[j] > logits[i]
//
// --chat formats each string prompt with the GGUF's own chat template
// (llama_model_chat_template + llama_chat_apply_template, user message,
// add_generation_prompt) and tokenizes it without adding special tokens.
//
// --no-bos tokenizes string prompts without adding special tokens (for text
// that already carries the template's BOS, e.g. rendered by quantcheck.template).
// --stop-eog ends a gen sequence after emitting an end-of-generation token;
// the prompt line then reports the actual number of positions emitted.
// gen mode writes, after a prompt's pos lines, one gen_text line per prompt:
// {"type":"gen_text","prompt":P,"tokens":N,"text":"..."} with the emitted
// tokens detokenized (special tokens removed).
//
// Environment (strict parse, same as tools/llama_greedy.cpp):
//   QC_THREADS=<n>  1..GGML_MAX_N_THREADS (default 24), CERTHEAD_THREADS alias
//                   only when QC_THREADS is unset
//   QC_NGL=<n>      0..999 GPU layers (default 0 = CPU only, 99 = full offload)
// One `qc_logits: threads=...` line on stderr echoes the effective settings.
//
// Output: JSONL. Line 1 is {"type":"header",...}; then per prompt one
// {"type":"prompt",...} line followed by one {"type":"pos",...} line per
// position; the last line is {"type":"end","prompts":P,"positions":N}.
// Any non-finite logit, bad prompt file or failed decode exits non-zero.
#include "llama.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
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
static const int kDefaultK = 32;
static const int kDefaultSteps = 64;
static const char * kToolVersion = "qc_logits/1";

// ---------------------------------------------------------------- small utils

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

static std::string gpu_backend_name(const char * dev_name) {
    if (dev_name == nullptr || *dev_name == '\0') return "GPU";
    size_t len = strlen(dev_name);
    while (len > 0 && dev_name[len - 1] >= '0' && dev_name[len - 1] <= '9') len--;
    if (len == 0) return "GPU";
    return std::string(dev_name, len);
}

static std::string json_escape(const std::string & in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned) c);
                    out += buf;
                } else {
                    out += (char) c;
                }
        }
    }
    return out;
}

// ---------------------------------------------------------------- JSON input

struct JVal {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JVal> arr;
    std::vector<std::pair<std::string, JVal>> obj;

    const JVal * get(const std::string & key) const {
        for (const auto & kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
};

struct JParser {
    const std::string & s;
    size_t i = 0;
    std::string err;

    explicit JParser(const std::string & src) : s(src) {}

    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) i++;
    }

    bool fail(const std::string & msg) {
        if (err.empty()) err = msg + " at byte " + std::to_string(i);
        return false;
    }

    bool parse(JVal & out) {
        ws();
        if (!value(out)) return false;
        ws();
        if (i != s.size()) return fail("trailing characters after JSON value");
        return true;
    }

    bool value(JVal & out) {
        ws();
        if (i >= s.size()) return fail("unexpected end of JSON");
        const char c = s[i];
        if (c == '{') return object(out);
        if (c == '[') return array(out);
        if (c == '"') { out.type = JVal::STR; return string(out.str); }
        if (c == 't') return literal(out, "true", true);
        if (c == 'f') return literal(out, "false", false);
        if (c == 'n') return nullval(out);
        if (c == '-' || (c >= '0' && c <= '9')) return number(out);
        return fail("unexpected character in JSON");
    }

    bool literal(JVal & out, const char * lit, bool val) {
        const size_t n = strlen(lit);
        if (s.compare(i, n, lit) != 0) return fail("invalid literal");
        i += n;
        out.type = JVal::BOOL;
        out.b = val;
        return true;
    }

    bool nullval(JVal & out) {
        if (s.compare(i, 4, "null") != 0) return fail("invalid literal");
        i += 4;
        out.type = JVal::NUL;
        return true;
    }

    bool number(JVal & out) {
        const size_t start = i;
        if (i < s.size() && s[i] == '-') i++;
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("invalid number");
        if (s[i] == '0') {
            i++;
        } else {
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') i++;
        }
        if (i < s.size() && s[i] == '.') {
            i++;
            if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("invalid number fraction");
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') i++;
        }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            i++;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) i++;
            if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("invalid number exponent");
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') i++;
        }
        const std::string tok = s.substr(start, i - start);
        char * end = nullptr;
        out.type = JVal::NUM;
        out.num = strtod(tok.c_str(), &end);
        if (end == nullptr || *end != '\0' || !std::isfinite(out.num)) return fail("invalid number");
        return true;
    }

    static void append_utf8(std::string & out, unsigned cp) {
        if (cp < 0x80) {
            out += (char) cp;
        } else if (cp < 0x800) {
            out += (char) (0xC0 | (cp >> 6));
            out += (char) (0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += (char) (0xE0 | (cp >> 12));
            out += (char) (0x80 | ((cp >> 6) & 0x3F));
            out += (char) (0x80 | (cp & 0x3F));
        } else {
            out += (char) (0xF0 | (cp >> 18));
            out += (char) (0x80 | ((cp >> 12) & 0x3F));
            out += (char) (0x80 | ((cp >> 6) & 0x3F));
            out += (char) (0x80 | (cp & 0x3F));
        }
    }

    bool hex4(unsigned & out) {
        if (i + 4 > s.size()) return fail("truncated \\u escape");
        unsigned v = 0;
        for (int k = 0; k < 4; k++) {
            const char c = s[i + k];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (unsigned) (c - '0');
            else if (c >= 'a' && c <= 'f') v |= (unsigned) (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (unsigned) (c - 'A' + 10);
            else return fail("invalid \\u escape");
        }
        i += 4;
        out = v;
        return true;
    }

    bool string(std::string & out) {
        if (i >= s.size() || s[i] != '"') return fail("expected string");
        i++;
        out.clear();
        while (true) {
            if (i >= s.size()) return fail("unterminated string");
            const unsigned char c = (unsigned char) s[i];
            if (c == '"') { i++; return true; }
            if (c < 0x20) return fail("raw control character in string");
            if (c != '\\') { out += (char) c; i++; continue; }
            i++;
            if (i >= s.size()) return fail("unterminated escape");
            const char e = s[i++];
            switch (e) {
                case '"':  out += '"';  break;
                case '\\': out += '\\'; break;
                case '/':  out += '/';  break;
                case 'b':  out += '\b'; break;
                case 'f':  out += '\f'; break;
                case 'n':  out += '\n'; break;
                case 'r':  out += '\r'; break;
                case 't':  out += '\t'; break;
                case 'u': {
                    unsigned cp = 0;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (i + 2 > s.size() || s[i] != '\\' || s[i + 1] != 'u') return fail("unpaired surrogate");
                        i += 2;
                        unsigned lo = 0;
                        if (!hex4(lo)) return false;
                        if (lo < 0xDC00 || lo > 0xDFFF) return fail("invalid low surrogate");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        return fail("unpaired low surrogate");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: return fail("invalid escape");
            }
        }
    }

    bool array(JVal & out) {
        out.type = JVal::ARR;
        out.arr.clear();
        i++;  // '['
        ws();
        if (i < s.size() && s[i] == ']') { i++; return true; }
        while (true) {
            JVal v;
            if (!value(v)) return false;
            out.arr.push_back(std::move(v));
            ws();
            if (i >= s.size()) return fail("unterminated array");
            if (s[i] == ',') { i++; continue; }
            if (s[i] == ']') { i++; return true; }
            return fail("expected ',' or ']' in array");
        }
    }

    bool object(JVal & out) {
        out.type = JVal::OBJ;
        out.obj.clear();
        i++;  // '{'
        ws();
        if (i < s.size() && s[i] == '}') { i++; return true; }
        while (true) {
            ws();
            std::string key;
            if (!string(key)) return false;
            if (out.get(key) != nullptr) return fail("duplicate key '" + key + "'");
            ws();
            if (i >= s.size() || s[i] != ':') return fail("expected ':' after key");
            i++;
            JVal v;
            if (!value(v)) return false;
            out.obj.emplace_back(std::move(key), std::move(v));
            ws();
            if (i >= s.size()) return fail("unterminated object");
            if (s[i] == ',') { i++; continue; }
            if (s[i] == '}') { i++; return true; }
            return fail("expected ',' or '}' in object");
        }
    }
};

struct PromptSpec {
    std::string id;
    std::string text;
    bool has_text = false;
    std::vector<llama_token> prompt_ids;
    bool has_ids = false;
    std::vector<llama_token> reference;
    int steps = 0;
};

static bool json_int_array(const JVal & v, const char * what, std::vector<llama_token> & out, std::string & err) {
    if (v.type != JVal::ARR) {
        err = std::string(what) + " must be an array of integers";
        return false;
    }
    out.clear();
    out.reserve(v.arr.size());
    for (const JVal & e : v.arr) {
        if (e.type != JVal::NUM || e.num != std::floor(e.num) || e.num < 0 || e.num > 2147483647.0) {
            err = std::string(what) + " must contain only non-negative integers";
            return false;
        }
        out.push_back((llama_token) e.num);
    }
    return true;
}

static bool parse_prompts(const std::string & text, bool force, std::vector<PromptSpec> & out, std::string & err) {
    JVal root;
    JParser p(text);
    if (!p.parse(root)) {
        err = "prompts file: " + p.err;
        return false;
    }
    if (root.type != JVal::OBJ) {
        err = "prompts file: root must be an object";
        return false;
    }
    for (const auto & kv : root.obj) {
        if (kv.first != "prompts") {
            err = "prompts file: unknown top-level key '" + kv.first + "'";
            return false;
        }
    }
    const JVal * arr = root.get("prompts");
    if (arr == nullptr || arr->type != JVal::ARR || arr->arr.empty()) {
        err = "prompts file: \"prompts\" must be a non-empty array";
        return false;
    }
    out.clear();
    for (size_t pi = 0; pi < arr->arr.size(); pi++) {
        const JVal & e = arr->arr[pi];
        const std::string where = "prompts[" + std::to_string(pi) + "]";
        if (e.type != JVal::OBJ) {
            err = where + ": must be an object";
            return false;
        }
        PromptSpec spec;
        for (const auto & kv : e.obj) {
            const std::string & key = kv.first;
            const JVal & v = kv.second;
            if (key == "id") {
                if (v.type != JVal::STR) { err = where + ".id must be a string"; return false; }
                spec.id = v.str;
            } else if (key == "prompt") {
                if (v.type != JVal::STR) { err = where + ".prompt must be a string"; return false; }
                if (spec.has_text) { err = where + ": duplicate prompt"; return false; }
                spec.text = v.str;
                spec.has_text = true;
            } else if (key == "prompt_ids") {
                if (!json_int_array(v, (where + ".prompt_ids").c_str(), spec.prompt_ids, err)) return false;
                spec.has_ids = true;
            } else if (key == "reference") {
                if (!force) { err = where + ".reference is only valid in force mode"; return false; }
                if (!json_int_array(v, (where + ".reference").c_str(), spec.reference, err)) return false;
            } else if (key == "steps") {
                if (force) { err = where + ".steps is only valid in gen mode"; return false; }
                if (v.type != JVal::NUM || v.num != std::floor(v.num) || v.num < 1 || v.num > (double) kCtx) {
                    err = where + ".steps must be an integer in 1.." + std::to_string(kCtx);
                    return false;
                }
                spec.steps = (int) v.num;
            } else {
                err = where + ": unknown key '" + key + "'";
                return false;
            }
        }
        if (spec.has_text && spec.has_ids) {
            err = where + ": give either prompt or prompt_ids, not both";
            return false;
        }
        if (!spec.has_text && !spec.has_ids) {
            err = where + ": needs prompt or prompt_ids";
            return false;
        }
        if (force && spec.reference.empty()) {
            err = where + ".reference must be a non-empty array of token ids";
            return false;
        }
        if (spec.id.empty()) spec.id = "p" + std::to_string(pi);
        out.push_back(std::move(spec));
    }
    return true;
}

// ---------------------------------------------------------------- logit stats

struct RowStats {
    double lse = 0.0;
    double margin = 0.0;
    int top1 = 0;
    std::vector<int> ids;
    std::vector<double> lps;
    double ref_lp = 0.0;
    int ref_rank = 0;
};

static bool analyze_row(const float * logits, int n_vocab, int k, llama_token ref, bool have_ref,
                        RowStats & st, std::string & err) {
    if (n_vocab < 2) {
        err = "n_vocab < 2: cannot compute a top-1 margin";
        return false;
    }
    double mx = -INFINITY;
    for (int i = 0; i < n_vocab; i++) {
        if (!std::isfinite(logits[i])) {
            err = "non-finite logit at token " + std::to_string(i);
            return false;
        }
        if ((double) logits[i] > mx) mx = (double) logits[i];
    }
    double sum = 0.0;
    for (int i = 0; i < n_vocab; i++) sum += std::exp((double) logits[i] - mx);
    st.lse = mx + std::log(sum);
    if (!std::isfinite(st.lse)) {
        err = "non-finite log-sum-exp";
        return false;
    }
    std::vector<int> idx((size_t) n_vocab);
    for (int i = 0; i < n_vocab; i++) idx[(size_t) i] = i;
    const float * lg = logits;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [lg](int a, int b) {
        if (lg[a] != lg[b]) return lg[a] > lg[b];
        return a < b;
    });
    st.ids.resize((size_t) k);
    st.lps.resize((size_t) k);
    for (int j = 0; j < k; j++) {
        st.ids[(size_t) j] = idx[(size_t) j];
        st.lps[(size_t) j] = (double) logits[idx[(size_t) j]] - st.lse;
    }
    st.top1 = st.ids[0];
    st.margin = (double) logits[st.ids[0]] - (double) logits[st.ids[1]];
    if (have_ref) {
        st.ref_lp = (double) logits[ref] - st.lse;
        int rank = 1;
        for (int i = 0; i < n_vocab; i++) {
            if (logits[i] > logits[ref]) rank++;
        }
        st.ref_rank = rank;
    }
    return true;
}

static std::string pos_line(int prompt_idx, int pos, llama_token token, bool have_ref,
                            const RowStats & st) {
    std::string line;
    line.reserve(512 + st.ids.size() * 16);
    char buf[256];
    snprintf(buf, sizeof(buf), "{\"type\":\"pos\",\"prompt\":%d,\"pos\":%d,\"token\":%d,\"lse\":%.10g,\"margin\":%.10g",
             prompt_idx, pos, (int) token, st.lse, st.margin);
    line += buf;
    line += ",\"topk_ids\":[";
    for (size_t j = 0; j < st.ids.size(); j++) {
        if (j) line += ',';
        line += std::to_string(st.ids[j]);
    }
    line += "],\"topk_logprobs\":[";
    for (size_t j = 0; j < st.lps.size(); j++) {
        if (j) line += ',';
        snprintf(buf, sizeof(buf), "%.10g", st.lps[j]);
        line += buf;
    }
    line += ']';
    if (have_ref) {
        snprintf(buf, sizeof(buf), ",\"ref_logprob\":%.10g,\"ref_rank\":%d", st.ref_lp, st.ref_rank);
        line += buf;
    }
    line += "}\n";
    return line;
}

// Write and flush, so a reader tailing --out sees every line as soon as it is
// complete (quantcheck/engine.py streams the JSONL while qc_logits runs).
static bool write_text(FILE * out, const std::string & text, std::string & err) {
    if (fwrite(text.data(), 1, text.size(), out) != text.size() || fflush(out) != 0) {
        err = "failed to write output";
        return false;
    }
    return true;
}

static bool detokenize(const llama_vocab * vocab, const std::vector<llama_token> & tokens,
                       std::string & out, std::string & err) {
    out.clear();
    if (tokens.empty()) return true;
    int32_t need = llama_detokenize(vocab, tokens.data(), (int32_t) tokens.size(), nullptr, 0, true, false);
    if (need == INT32_MIN) {
        err = "detokenized text overflows int32";
        return false;
    }
    if (need == 0) return true;
    if (need < 0) need = -need;
    std::vector<char> buf((size_t) need + 1, '\0');
    int32_t got = llama_detokenize(vocab, tokens.data(), (int32_t) tokens.size(), buf.data(),
                                   (int32_t) buf.size(), true, false);
    if (got < 0) {
        err = "detokenize failed";
        return false;
    }
    out.assign(buf.data(), (size_t) got);
    return true;
}

// ---------------------------------------------------------------- chat + tokens

static bool apply_chat(llama_model * model, const std::string & prompt, std::string & out, std::string & err) {
    const char * tmpl = llama_model_chat_template(model, nullptr);
    if (tmpl == nullptr || *tmpl == '\0') {
        err = "--chat requested but the GGUF has no chat template";
        return false;
    }
    llama_chat_message msg;
    msg.role = "user";
    msg.content = prompt.c_str();
    int32_t need = llama_chat_apply_template(tmpl, &msg, 1, true, nullptr, 0);
    if (need < 0) {
        err = "--chat: llama_chat_apply_template does not support this GGUF's template";
        return false;
    }
    std::vector<char> buf((size_t) need + 1, '\0');
    int32_t got = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), (int32_t) buf.size());
    if (got < 0) {
        err = "--chat: llama_chat_apply_template failed";
        return false;
    }
    if (got > need) {
        buf.assign((size_t) got + 1, '\0');
        got = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), (int32_t) buf.size());
        if (got < 0) {
            err = "--chat: llama_chat_apply_template failed";
            return false;
        }
    }
    out.assign(buf.data(), (size_t) got);
    return true;
}

static bool tokenize_text(const llama_vocab * vocab, const std::string & text, bool add_special,
                          std::vector<llama_token> & out, std::string & err) {
    std::vector<llama_token> toks(kCtx);
    int n = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), (int) toks.size(), add_special, true);
    if (n < 0) {
        toks.resize((size_t) -n);
        n = llama_tokenize(vocab, text.c_str(), (int) text.size(), toks.data(), (int) toks.size(), add_special, true);
    }
    if (n <= 0) {
        err = "prompt tokenized to " + std::to_string(n) + " tokens";
        return false;
    }
    toks.resize((size_t) n);
    out = std::move(toks);
    return true;
}

static bool check_token_ids(const std::vector<llama_token> & ids, int n_vocab, const char * what, std::string & err) {
    for (llama_token t : ids) {
        if (t < 0 || t >= n_vocab) {
            err = std::string(what) + ": token id " + std::to_string((int) t) + " out of range 0.." +
                  std::to_string(n_vocab - 1);
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------- main

int main(int argc, char ** argv) {
    const std::vector<std::string> args = utf8_args(argc, argv);
    const int nargs = (int) args.size();

    std::string mode, model_path, prompts_path, out_path;
    int k = kDefaultK;
    int default_steps = kDefaultSteps;
    bool chat = false;
    bool no_bos = false;
    bool stop_eog = false;

    for (int i = 1; i < nargs; i++) {
        const std::string & a = args[i];
        auto need_value = [&](const char * flag) -> const std::string * {
            if (i + 1 >= nargs) {
                fprintf(stderr, "%s: %s needs a value\n", args[0].c_str(), flag);
                return nullptr;
            }
            return &args[++i];
        };
        if (a == "--mode") {
            const std::string * v = need_value("--mode");
            if (!v) return 1;
            mode = *v;
        } else if (a == "--model") {
            const std::string * v = need_value("--model");
            if (!v) return 1;
            model_path = *v;
        } else if (a == "--prompts") {
            const std::string * v = need_value("--prompts");
            if (!v) return 1;
            prompts_path = *v;
        } else if (a == "--out") {
            const std::string * v = need_value("--out");
            if (!v) return 1;
            out_path = *v;
        } else if (a == "--k") {
            const std::string * v = need_value("--k");
            if (!v) return 1;
            if (!parse_positive(v->c_str(), 1000000, &k)) {
                fprintf(stderr, "invalid --k '%s': expected a positive integer\n", v->c_str());
                return 1;
            }
        } else if (a == "--steps") {
            const std::string * v = need_value("--steps");
            if (!v) return 1;
            if (!parse_positive(v->c_str(), kCtx, &default_steps)) {
                fprintf(stderr, "invalid --steps '%s': expected an integer in 1..%d\n", v->c_str(), kCtx);
                return 1;
            }
        } else if (a == "--chat") {
            chat = true;
        } else if (a == "--no-bos") {
            no_bos = true;
        } else if (a == "--stop-eog") {
            stop_eog = true;
        } else {
            fprintf(stderr, "unknown argument '%s'\n", a.c_str());
            return 1;
        }
    }
    if (mode != "gen" && mode != "force") {
        fprintf(stderr, "usage: %s --mode gen|force --model <model.gguf> --prompts <file.json> --out <out.jsonl> "
                        "[--k 32] [--steps 64] [--chat] [--no-bos] [--stop-eog]\n", args[0].c_str());
        return 1;
    }
    const bool force = mode == "force";
    if (force && stop_eog) {
        fprintf(stderr, "--stop-eog is only valid in gen mode\n");
        return 1;
    }
    if (model_path.empty() || prompts_path.empty() || out_path.empty()) {
        fprintf(stderr, "usage: %s --mode gen|force --model <model.gguf> --prompts <file.json> --out <out.jsonl> "
                        "[--k 32] [--steps 64] [--chat] [--no-bos] [--stop-eog]\n", args[0].c_str());
        return 1;
    }

    // environment (strict, same contract as tools/llama_greedy.cpp)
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

    // prompts file before loading the model: fail fast on bad input
    std::string prompts_text;
    {
        FILE * f = fopen(prompts_path.c_str(), "rb");
        if (!f) {
            fprintf(stderr, "cannot open prompts file %s\n", prompts_path.c_str());
            return 1;
        }
        char buf[65536];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), f)) > 0) prompts_text.append(buf, n);
        const bool rerr = ferror(f) != 0;
        fclose(f);
        if (rerr) {
            fprintf(stderr, "failed to read prompts file %s\n", prompts_path.c_str());
            return 1;
        }
    }
    std::vector<PromptSpec> specs;
    std::string err;
    if (!parse_prompts(prompts_text, force, specs, err)) {
        fprintf(stderr, "%s\n", err.c_str());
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
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        fprintf(stderr, "failed to load %s\n", model_path.c_str());
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    if (k > n_vocab) {
        fprintf(stderr, "--k %d exceeds n_vocab %d\n", k, n_vocab);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = kCtx;
    cp.n_batch = kCtx;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fprintf(stderr, "failed to create context\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const std::string backend = ngl > 0 ? gpu_backend_name(ggml_backend_dev_name(gpu_dev)) : "CPU";
    const char * device = has_gpu ? ggml_backend_dev_description(gpu_dev) : "-";
    const bool chat_tmpl = llama_model_chat_template(model, nullptr) != nullptr;
    if (chat && !chat_tmpl) {
        fprintf(stderr, "--chat requested but the GGUF has no chat template\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    fprintf(stderr, "qc_logits: threads=%d threads_batch=%d source=%s n_ctx=%d n_vocab=%d "
                    "backend=%s n_gpu_layers=%d device=%s mode=%s k=%d chat=%d\n",
            (int) llama_n_threads(ctx), (int) llama_n_threads_batch(ctx),
            threads_env != nullptr ? threads_source : "default", kCtx, n_vocab,
            backend.c_str(), ngl, device, mode.c_str(), k, chat ? 1 : 0);

    FILE * out = fopen(out_path.c_str(), "wb");
    if (!out) {
        fprintf(stderr, "cannot open output %s\n", out_path.c_str());
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    auto fail_out = [&](const std::string & msg) -> int {
        fprintf(stderr, "%s\n", msg.c_str());
        fclose(out);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    };

    {
        std::string hdr = "{\"type\":\"header\",\"tool\":\"" + std::string(kToolVersion) + "\",\"mode\":\"" + mode +
                          "\",\"model\":\"" + json_escape(model_path) + "\",\"k\":" + std::to_string(k) +
                          ",\"chat\":" + (chat ? "true" : "false") +
                          ",\"chat_template\":" + (chat_tmpl ? "true" : "false") +
                          ",\"threads\":" + std::to_string((int) llama_n_threads(ctx)) +
                          ",\"threads_batch\":" + std::to_string((int) llama_n_threads_batch(ctx)) +
                          ",\"threads_source\":\"" + (threads_env != nullptr ? threads_source : "default") +
                          "\",\"n_ctx\":" + std::to_string(kCtx) + ",\"n_vocab\":" + std::to_string(n_vocab) +
                          ",\"backend\":\"" + backend + "\",\"n_gpu_layers\":" + std::to_string(ngl) +
                          ",\"device\":\"" + json_escape(device) +
                          "\",\"no_bos\":" + (no_bos ? "true" : "false") +
                          ",\"stop_eog\":" + (stop_eog ? "true" : "false") + "}\n";
        if (!write_text(out, hdr, err)) return fail_out("failed to write header");
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    long total_positions = 0;

    for (size_t pi = 0; pi < specs.size(); pi++) {
        const PromptSpec & spec = specs[pi];
        std::vector<llama_token> prompt_ids;
        std::string formatted;
        if (spec.has_ids) {
            prompt_ids = spec.prompt_ids;
            if (!check_token_ids(prompt_ids, n_vocab, "prompt_ids", err)) return fail_out(err);
        } else {
            std::string text = spec.text;
            if (chat) {
                if (!apply_chat(model, spec.text, formatted, err)) return fail_out(err);
                text = formatted;
            }
            if (!tokenize_text(vocab, text, !chat && !no_bos, prompt_ids, err)) return fail_out(err);
            if (!check_token_ids(prompt_ids, n_vocab, "tokenized prompt", err)) return fail_out(err);
        }
        const int n_prompt = (int) prompt_ids.size();
        if (n_prompt <= 0) return fail_out("prompt " + std::to_string(pi) + ": empty prompt");

        int steps = spec.steps > 0 ? spec.steps : default_steps;
        if (!force) {
            if ((long) n_prompt + steps - 1 > kCtx) {
                return fail_out("prompt " + std::to_string(pi) + ": " + std::to_string(n_prompt) + " prompt tokens + " +
                                std::to_string(steps) + " steps exceed n_ctx=" + std::to_string(kCtx));
            }
        } else {
            if (!check_token_ids(spec.reference, n_vocab, "reference", err)) return fail_out(err);
            const int n_ref = (int) spec.reference.size();
            if ((long) n_prompt + n_ref - 1 > kCtx) {
                return fail_out("prompt " + std::to_string(pi) + ": " + std::to_string(n_prompt) +
                                " prompt tokens + " + std::to_string(n_ref) + " reference tokens exceed n_ctx=" +
                                std::to_string(kCtx));
            }
        }

        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch_ext_clear(batch);

        if (!force) {
            // decode the prompt once; logits for the last prompt token
            int last_idx = -1;
            for (int i = 0; i < n_prompt; i++) {
                const int idx = llama_batch_ext_add_token(batch, 0, prompt_ids[(size_t) i]);
                if (idx < 0) return fail_out("prompt " + std::to_string(pi) + ": batch add failed");
                llama_pos pos = i;
                if (!llama_batch_ext_set_pos(batch, idx, &pos)) return fail_out("batch set_pos failed");
                if (i == n_prompt - 1) {
                    if (!llama_batch_ext_set_output_logits(batch, idx, true)) return fail_out("batch set_output failed");
                    last_idx = idx;
                }
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                return fail_out("prompt " + std::to_string(pi) + ": prompt decode failed");
            }
            // buffer the pos lines: the prompt line needs the actual number of
            // emitted positions (--stop-eog can end a sequence early)
            std::string pos_lines;
            std::vector<llama_token> generated;
            generated.reserve((size_t) steps);
            int cur_idx = last_idx;
            int next_pos = n_prompt;
            for (int s = 0; s < steps; s++) {
                const float * logits = llama_get_logits_ith(ctx, cur_idx);
                if (logits == nullptr) {
                    return fail_out("prompt " + std::to_string(pi) + " step " + std::to_string(s) + ": no logits");
                }
                RowStats st;
                if (!analyze_row(logits, n_vocab, k, 0, false, st, err)) {
                    return fail_out("prompt " + std::to_string(pi) + " step " + std::to_string(s) + ": " + err);
                }
                const llama_token tok = (llama_token) st.top1;
                pos_lines += pos_line((int) pi, s, tok, false, st);
                generated.push_back(tok);
                total_positions++;
                if (stop_eog && llama_vocab_is_eog(vocab, tok)) break;
                if (s + 1 < steps) {
                    llama_batch_ext_clear(batch);
                    const int idx = llama_batch_ext_add_token(batch, 0, tok);
                    if (idx < 0) return fail_out("batch add failed");
                    llama_pos pos = next_pos;
                    if (!llama_batch_ext_set_pos(batch, idx, &pos)) return fail_out("batch set_pos failed");
                    if (!llama_batch_ext_set_output_logits(batch, idx, true)) return fail_out("batch set_output failed");
                    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                        return fail_out("prompt " + std::to_string(pi) + " step " + std::to_string(s) + ": decode failed");
                    }
                    cur_idx = idx;
                    next_pos++;
                }
            }
            {
                std::string line = "{\"type\":\"prompt\",\"index\":" + std::to_string(pi) + ",\"id\":\"" +
                                   json_escape(spec.id) + "\",\"n_prompt\":" + std::to_string(n_prompt) +
                                   ",\"n_positions\":" + std::to_string((int) generated.size()) + ",\"steps\":" +
                                   std::to_string(steps) + ",\"chat\":" + (chat ? "true" : "false") +
                                   ",\"prompt_ids\":[";
                for (int i = 0; i < n_prompt; i++) {
                    if (i) line += ',';
                    line += std::to_string((int) prompt_ids[(size_t) i]);
                }
                line += "]";
                if (chat) line += ",\"text\":\"" + json_escape(formatted) + "\"";
                line += "}\n";
                if (!write_text(out, line, err)) return fail_out(err);
            }
            if (!write_text(out, pos_lines, err)) return fail_out(err);
            std::string gen_text;
            if (!detokenize(vocab, generated, gen_text, err)) return fail_out(err);
            {
                std::string line = "{\"type\":\"gen_text\",\"prompt\":" + std::to_string(pi) +
                                   ",\"tokens\":" + std::to_string((int) generated.size()) +
                                   ",\"text\":\"" + json_escape(gen_text) + "\"}\n";
                if (!write_text(out, line, err)) return fail_out(err);
            }
        } else {
            // prompt + reference[:-1] in ONE batched decode
            const int n_ref = (int) spec.reference.size();
            std::vector<llama_token> seq;
            seq.reserve((size_t) (n_prompt + n_ref - 1));
            seq.insert(seq.end(), prompt_ids.begin(), prompt_ids.end());
            seq.insert(seq.end(), spec.reference.begin(), spec.reference.begin() + (n_ref - 1));
            for (int i = 0; i < (int) seq.size(); i++) {
                const int idx = llama_batch_ext_add_token(batch, 0, seq[(size_t) i]);
                if (idx < 0) return fail_out("prompt " + std::to_string(pi) + ": batch add failed");
                llama_pos pos = i;
                if (!llama_batch_ext_set_pos(batch, idx, &pos)) return fail_out("batch set_pos failed");
                if (i >= n_prompt - 1) {
                    if (!llama_batch_ext_set_output_logits(batch, idx, true)) return fail_out("batch set_output failed");
                }
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                return fail_out("prompt " + std::to_string(pi) + ": force decode failed");
            }
            {
                std::string line = "{\"type\":\"prompt\",\"index\":" + std::to_string(pi) + ",\"id\":\"" +
                                   json_escape(spec.id) + "\",\"n_prompt\":" + std::to_string(n_prompt) +
                                   ",\"n_positions\":" + std::to_string(n_ref) + ",\"chat\":" +
                                   (chat ? "true" : "false") + ",\"prompt_ids\":[";
                for (int i = 0; i < n_prompt; i++) {
                    if (i) line += ',';
                    line += std::to_string((int) prompt_ids[(size_t) i]);
                }
                line += "]";
                if (chat) line += ",\"text\":\"" + json_escape(formatted) + "\"";
                line += "}\n";
                if (!write_text(out, line, err)) return fail_out(err);
            }
            for (int i = 0; i < n_ref; i++) {
                const int bidx = n_prompt - 1 + i;
                const float * logits = llama_get_logits_ith(ctx, bidx);
                if (logits == nullptr) {
                    return fail_out("prompt " + std::to_string(pi) + " pos " + std::to_string(i) + ": no logits");
                }
                RowStats st;
                const llama_token ref_tok = spec.reference[(size_t) i];
                if (!analyze_row(logits, n_vocab, k, ref_tok, true, st, err)) {
                    return fail_out("prompt " + std::to_string(pi) + " pos " + std::to_string(i) + ": " + err);
                }
                if (!write_text(out, pos_line((int) pi, i, ref_tok, true, st), err)) return fail_out(err);
                total_positions++;
            }
        }
    }

    {
        std::string line = "{\"type\":\"end\",\"prompts\":" + std::to_string(specs.size()) +
                           ",\"positions\":" + std::to_string(total_positions) + "}\n";
        if (!write_text(out, line, err)) return fail_out("failed to write end line");
    }
    if (fclose(out) != 0) {
        fprintf(stderr, "failed to close output %s\n", out_path.c_str());
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
