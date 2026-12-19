# Quant check: starter kit

Work carried over from the CertHead repo (`fireworkswaves`, commit `8e5daf8` plus uncommitted work, 2026-12-19) for the new direction. The plan is in **[docs/proposal-05-quant-check.md](docs/proposal-05-quant-check.md)**: check whether a GGUF quant still behaves like the original model on *your* prompts, checks and devices. Phase status and verified numbers live in **[docs/quant-check/STATUS.md](docs/quant-check/STATUS.md)**.

## Layout

| Path | What it is | Status |
|---|---|---|
| `docs/proposal-05-quant-check.md` | Proposal, prior-art scan (QuantDiff, llama.cpp KLD, Kimi Vendor Verifier, ...), MVP, roadmap | Draft |
| `CMakeLists.txt`, `scripts/build_windows.cmd` | Windows build: pinned llama.cpp (CUDA, sm_86) plus our tools; all DLLs and executables land in `build/bin` | Working |
| `tools/llama_greedy.cpp` | Greedy decoding with **stock** llama.cpp: token IDs per prompt, step-0 argmax/score/finite-logit marker, stderr header with threads, backend, `n_gpu_layers` and GPU device name. CPU (`QC_NGL=0`, default) or CUDA (`QC_NGL=99`); threads via `QC_THREADS` (`CERTHEAD_THREADS` alias), strict parse | Working, CPU + CUDA |
| `tools/llama_greedy_check.py` | Fail-closed validation of llama_greedy output: prompt IDs, step counts, step-0 markers, threads/backend/n_gpu_layers header echo, dense-vs-variant pair comparison (`require_identical`), JSON reports | Working, tested |
| `tools/gguf_paired_llama.py` | Alternating paired runs (A/B order per round), wall time, peak RSS, opt-in RAPL energy, validated every run | Working, tested |
| `tools/gguf_screen_llama.py`, `tools/gguf_audit_llama.py`, `tools/gguf_demo.py` | CertHead-specific A/B wrappers: templates for "stock vs variant" runs, exercised by the tests with a fake binary | Legacy, not extended |
| `tools/energy.py` | RAPL CPU-package meter with wrap handling. Linux-only sysfs; on Windows `rapl` fails with a clear `MeterError` | Working, tested |
| `tools/gguf_q6k.py` | Minimal GGUF reader (`Reader`, `parse`) plus Q6_K dequantization | Working |
| `tools/analysis/gguf_heads.py`, `gguf_active.py` | Read GGUF tensor tables over HTTP range requests (no download): head type, active bytes per token, MoE-aware | Scripts |
| `tools/gguf_download.py`, `tools/gguf_reference.py`, `tools/lfm3_prompts.json` | Quant set download (BF16, Q8_0, Q6_K, Q5_K_M, Q4_K_M at the pinned revision) + Q3_K_M derived from BF16; sha256/size/source manifest in `cache/gguf/manifest.json` and `docs/results/quant-check/models.json`; reference greedy run; 16 prompts with HF prompt IDs | Working |
| `test/` | `test_llama_greedy_check.py` + `fake_llama_greedy.py` (fault injection), `test_energy.py`, `test_gguf_download.py` + `fake_llama_quantize.py`, `gguf-web.test.ts` (viewer logic) | Passing on native Windows (75 tests; 6 real-binary checks need `LLAMA_GREEDY_BIN`) |
| `docs/results/` | Recorded LFM3 runs (the viewer's input format); `docs/results/quant-check/` holds the phase-1 smoke runs and `models.json` | Example data |
| `web-viewer/` | Evidence viewer from the old Vite + React app: `GgufDemo.tsx` (UI), `lib/gguf.ts` (pure analysis + transcript parser), `lib/ggufData.ts` (loader), `model/tokenizer.ts` (byte-level BPE), vocab subset and generator | Needs re-wiring |
| `docs/background/` | CertHead proposal 04 and report: context for the earlier measurements below | Reference |

## Wiring notes (Windows native)

- Build: `scripts\build_windows.cmd`. It calls VS 2022 `vcvars64.bat`, clones `third_party/llama.cpp` at pinned `e922afc6eaafefa3aafe1ef5a806643171b46841` when missing, configures with `-G "Visual Studio 17 2022" -A x64 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86` (CUDA 12.8) and builds Release. Idempotent. Output in `build/bin`: `llama_greedy.exe`, `llama-quantize.exe`, `llama-perplexity.exe`, `llama-bench.exe`, `llama-cli.exe`, next to the llama/ggml DLLs.
- Run: `build\bin\llama_greedy.exe <model.gguf> <steps> <prompt>...` with `QC_THREADS=8` and `QC_NGL=0` (CPU) or `QC_NGL=99` (full CUDA offload). Invalid env values exit 1; `QC_NGL>0` without a GPU backend exits 1.
- Tools default to `--meta cache/lfm3/meta.json`. `tools/lfm3_prompts.json` has the same fields (`model`, `revision`, `v`, `d`, `steps`, `prompts`, `promptIds`), so pass `--meta tools/lfm3_prompts.json`.
- Models: `python tools/gguf_download.py` fills `cache/gguf/` (HF cache on G:) and writes the manifest; `--quantize-bin` defaults to `build/bin/llama-quantize.exe`. `third_party/`, `build/`, `cache/`, `runs/` stay out of git (`.gitignore`).
- The viewer imports `../../../docs/results/*.json`, `@core/model/tokenizer.ts` (alias to `web-viewer/src/model/`) and CSS classes from `styles.css` (shared with removed CertHead pages, so trim it). `test/gguf-web.test.ts` imports `../src/model/tokenizer.ts`. Fix these paths in the new repo.
- Tests: `python -m unittest discover -s test -p "test_*.py"` from the repo root (numpy required). Real-binary checks: `set LLAMA_GREEDY_BIN=build\bin\llama_greedy.exe` and optionally `LLAMA_GREEDY_GGUF=<model.gguf>`.

## Not included (stays in the old repo)

The CertHead llama.cpp patch (`tools/llama_patch/`), the AnTT proofs and the Rattle runner (`proof/`), the TypeScript CertHead port (`src/certhead/`), and the INT8 prototype (`experiments/`).

## Earlier measurements (LFM3-1.7B, i7-13700K, WSL2, CertHead repo)

- **Quantized body vs original:** the official Q4_K_M GGUF's greedy tokens differ from the FP32-body / BF16-head model at **261/384** positions (16 prompts × 24 steps), mostly trajectory divergence after an early flip.
- **Head precision alone:** on the same 384 FP32 hidden vectors, the Q6_K head (Q8_K activations, llama.cpp kernel emulation) picks the BF16 head's token at **382/384** positions. Both flips are near-ties (BF16 top-1 margins 0.0045 and 0.114; the margin's 5th percentile is 0.176 and its median 2.64). This is the near-tie vs confident split the scanner should report.
- **Decode speed, Q4_K_M** (`llama-bench` generating 64 tokens): 36.0 tok/s at 4 threads, 46.0 at 8 threads on CPU.
- **Noise sources seen:** stock `ggml_mul_mat` switches to a tiled kernel from 8 output tokens per graph, which rounds differently. Thread count, backend and batch size all change rounding, so measure the noise floor first.

## Hardware notes (this dev machine)

- **Windows native, no WSL.** RTX 3080 Ti (12 GB), driver 621.40, CUDA arch sm_86; CUDA Toolkit 12.8 at `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8` (12.4 also installed); VS 2022 Community (`cl` only after `vcvars64.bat`); CMake at `C:\Program Files\CMake\bin`; no ninja — use the VS generator.
- **Intel UHD 770 iGPU:** Vulkan runtime present, no Vulkan SDK. Vulkan/Metal are out of scope; "backend" means CPU vs CUDA here.
- **Disk:** keep llama.cpp, builds, GGUFs and the HF cache on G: (`third_party/`, `build/`, `cache/`); C: has little free space.
- **RAPL energy meter:** Linux-only sysfs; on Windows `--energy-meter rapl` fails with a clear error, `none` is the only option.
