# Quant check: starter kit

Work carried over from the CertHead repo (`fireworkswaves`, commit `8e5daf8` plus uncommitted work, 2026-12-19) for the new direction. The plan is in **[docs/proposal-05-quant-check.md](docs/proposal-05-quant-check.md)**: check whether a GGUF quant still behaves like the original model on *your* prompts, checks and devices.

## Layout

| Path | What it is | Status |
|---|---|---|
| `docs/proposal-05-quant-check.md` | Proposal, prior-art scan (QuantDiff, llama.cpp KLD, Kimi Vendor Verifier, ...), MVP, roadmap | Draft |
| `tools/llama_greedy.cpp` | Greedy decoding with **stock** llama.cpp: token IDs per prompt, step-0 argmax/score/finite-logit marker, thread header on stderr. CPU-only for now (`n_gpu_layers = 0`) | Working |
| `tools/llama_greedy_check.py` | Fail-closed validation of llama_greedy output: prompt IDs, step counts, step-0 markers, thread echo, dense-vs-variant pair comparison (`require_identical`), JSON reports | Working, tested |
| `tools/gguf_paired_llama.py` | Alternating paired runs (A/B order per round), wall time, peak RSS, opt-in RAPL energy, validated every run | Working, tested |
| `tools/gguf_screen_llama.py`, `tools/gguf_audit_llama.py`, `tools/gguf_demo.py` | CertHead-specific A/B wrappers: templates for "stock vs variant" runs. The tests exercise them with a fake binary | Adapt or drop |
| `tools/energy.py` | RAPL CPU-package meter with wrap handling | Working, tested |
| `tools/gguf_q6k.py` | Minimal GGUF reader (`Reader`, `parse`) plus Q6_K dequantization | Working |
| `tools/analysis/gguf_heads.py`, `gguf_active.py` | Read GGUF tensor tables over HTTP range requests (no download): head type, active bytes per token, MoE-aware | Scripts |
| `tools/gguf_download.py`, `tools/gguf_reference.py`, `tools/lfm3_prompts.json` | LFM3-1.7B GGUF download, reference greedy run, 16 prompts with HF prompt IDs | Working |
| `test/` | `test_llama_greedy_check.py` + `fake_llama_greedy.py` (fault injection, 40 tests), `test_energy.py`, `gguf-web.test.ts` (viewer logic) | Passing in the old repo |
| `docs/results/` | Recorded LFM3 stock-vs-screened llama.cpp runs (the viewer's input format) | Example data |
| `web-viewer/` | Evidence viewer from the old Vite + React app: `GgufDemo.tsx` (UI), `lib/gguf.ts` (pure analysis + transcript parser), `lib/ggufData.ts` (loader), `model/tokenizer.ts` (byte-level BPE), vocab subset and generator | Needs re-wiring |
| `docs/background/` | CertHead proposal 04 and report: context for the measurements below | Reference |

## Wiring notes

- Tools default to `--meta cache/lfm3/meta.json`. `tools/lfm3_prompts.json` has the same fields (`model`, `revision`, `v`, `d`, `steps`, `prompts`, `promptIds`), so pass `--meta tools/lfm3_prompts.json` or copy it to `cache/lfm3/meta.json`.
- The viewer imports `../../../docs/results/*.json`, `@core/model/tokenizer.ts` (alias to `web-viewer/src/model/`) and CSS classes from `styles.css` (shared with removed CertHead pages, so trim it). `test/gguf-web.test.ts` imports `../src/model/tokenizer.ts`. Fix these paths in the new repo.
- Build llama_greedy against any llama.cpp checkout (the measurements used pinned `e922afc6eaafefa3aafe1ef5a806643171b46841`):
  `g++ -O2 -std=c++17 tools/llama_greedy.cpp -I$LLAMA/include -I$LLAMA/ggml/include -L$LLAMA/build/bin -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,$LLAMA/build/bin -o build/llama_greedy`
- Tests: `python -m unittest discover -s test -p "test_*.py"` from the repo root (58 tests; numpy required).

## Not included (stays in the old repo)

The CertHead llama.cpp patch (`tools/llama_patch/`), the AnTT proofs and the Rattle runner (`proof/`), the TypeScript CertHead port (`src/certhead/`), and the INT8 prototype (`experiments/`).

## Measurements to carry over (LFM3-1.7B, i7-13700K, WSL2)

- **Quantized body vs original:** the official Q4_K_M GGUF's greedy tokens differ from the FP32-body / BF16-head model at **261/384** positions (16 prompts × 24 steps), mostly trajectory divergence after an early flip.
- **Head precision alone:** on the same 384 FP32 hidden vectors, the Q6_K head (Q8_K activations, llama.cpp kernel emulation) picks the BF16 head's token at **382/384** positions. Both flips are near-ties (BF16 top-1 margins 0.0045 and 0.114; the margin's 5th percentile is 0.176 and its median 2.64). This is the near-tie vs confident split the scanner should report.
- **Decode speed, Q4_K_M** (`llama-bench` generating 64 tokens): 36.0 tok/s at 4 threads, 46.0 at 8 threads on CPU.
- **Noise sources seen:** stock `ggml_mul_mat` switches to a tiled kernel from 8 output tokens per graph, which rounds differently. Thread count, backend and batch size all change rounding, so measure the noise floor first.

## Hardware notes (this dev machine)

- **RTX 3080 Ti (12 GB):** usable from WSL through CUDA (`/dev/dxg`). WSL has no `nvcc`, and installing it needs sudo. Windows has VS 2022, CMake and CUDA 12.4/12.8 for a native CUDA build of llama.cpp.
- **Intel UHD 770 iGPU:** Vulkan runtime present, no Vulkan SDK.
- **WSL performance:** keep GGUFs on the ext4 filesystem. Loading from `/mnt/g` dominated the earlier whole-process timings.
