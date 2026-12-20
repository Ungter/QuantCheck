# Quant check: starter kit

Work carried over from the CertHead repo (`fireworkswaves`, commit `8e5daf8` plus uncommitted work, 2026-12-19) for the new direction. The plan is in **[docs/proposal-05-quant-check.md](docs/proposal-05-quant-check.md)**: check whether a GGUF quant still behaves like the original model on *your* prompts, checks and devices. Phase status and verified numbers live in **[docs/quant-check/STATUS.md](docs/quant-check/STATUS.md)**.

## Layout

| Path | What it is | Status |
|---|---|---|
| `docs/proposal-05-quant-check.md` | Proposal, prior-art scan (QuantDiff, llama.cpp KLD, Kimi Vendor Verifier, ...), MVP, roadmap | Draft |
| `CMakeLists.txt`, `scripts/build_windows.cmd` | Windows build: pinned llama.cpp (CUDA, sm_86) plus our tools; all DLLs and executables land in `build/bin` | Working |
| `tools/llama_greedy.cpp` | Greedy decoding with **stock** llama.cpp: token IDs per prompt, step-0 argmax/score/finite-logit marker, stderr header with threads, backend, `n_gpu_layers` and GPU device name. CPU (`QC_NGL=0`, default) or CUDA (`QC_NGL=99`); threads via `QC_THREADS` (`CERTHEAD_THREADS` alias), strict parse | Working, CPU + CUDA |
| `tools/qc_logits.cpp` | Per-position logit statistics: `gen` (greedy decode) and `force` (prompt + reference tokens, one batched decode). JSONL with top-k ids/log-probs (nats), full log-sum-exp, top-1 margin, reference-token logprob/rank; optional `--chat` via the GGUF's chat template; `gen` also supports `--no-bos` (rendered prompts), `--stop-eog` and emits a `gen_text` line per prompt (detokenized). Built as `build/bin/qc_logits.exe` | Working, CPU + CUDA |
| `quantcheck/` | Reference packs (`refpack.py`: manifest.json + data.npz, hashed), teacher-forced scorer (`scorer.py`), metrics (`metrics.py`: top-1 agreement, KLD lower bound from top-k, near-tie vs confident flips), binary wrapper + provenance (`engine.py`); phase 3: workload JSONL loader (`workloads.py`), GGUF chat-template rendering via jinja2 (`template.py`, `gguf_meta.py` reader, no third-party deps), outcome checks (`checks.py`: exact/regex/JSON-Schema subset/tool-call AST/unit-test hook), free generation + outcome classification (`outcomes.py`); phase 4: thresholds config (`config.py`), GGUF vocabulary detokenizer (`detok.py`), report + inline-SVG HTML (`report.py`), receipt + hash verification (`receipt.py`), CLI `python -m quantcheck` (`cli.py`, `__main__.py`); phase 5a: noise floor across threads/backends/gen-vs-force (`noise.py`), reference logits from the force pass (`refpack.py`), above-floor report gating and the chat-template mismatch gate (`require_template_match`) | Working, tested |
| `quantcheck.toml`, `docs/quant-check/cli.md` | Phase 4: default thresholds (max KLD, max confident flip rate, max outcome regressions per preset) and the CLI reference: subcommands `refpack`/`run`/`report`/`verify-receipt`, exit codes 0/1/2, report and receipt formats | Working |
| `tools/qc_run.py` | Phase 2 run: BF16 reference pack (chat off/on), scores Q8_0…Q3_K_M, writes `docs/results/quant-check/fidelity-lfm3.json` with provenance and the KLD ranking check | Working |
| `tools/qc_validate.py`, `docs/quant-check/validation.md` | Phase 5a: validate the tool itself — ref-vs-ref (0 flips / KLD 0), noise floor (CPU threads 4/8/16/24, CPU vs CUDA, gen vs force), planted degradations (Q2_K, perturbed Q8_0 via gguf-py, wrong chat template, wrong reference model; CLI exit 1), KLD agreement with `llama-perplexity` on `workloads/kl-text.txt`, 200-prompt speed (`workloads/speed-200.json`) → `docs/results/quant-check/validation.json` | Working, CUDA |
| `workloads/`, `tools/qc_outcomes.py`, `docs/quant-check/workloads.md` | Phase 3: three presets (qa-exact 61, json-extract 53, tool-calls 55; format documented in workloads.md) and the run script — greedy generation per quant, outcome classes (unchanged-pass/fail, regression, improvement) and first divergence position vs BF16, writes `docs/results/quant-check/outcomes-lfm3.json` | Working, CUDA |
| `tools/llama_greedy_check.py` | Fail-closed validation of llama_greedy output: prompt IDs, step counts, step-0 markers, threads/backend/n_gpu_layers header echo, dense-vs-variant pair comparison (`require_identical`), JSON reports | Working, tested |
| `tools/gguf_paired_llama.py` | Alternating paired runs (A/B order per round), wall time, peak RSS, opt-in RAPL energy, validated every run | Working, tested |
| `tools/gguf_screen_llama.py`, `tools/gguf_audit_llama.py`, `tools/gguf_demo.py` | CertHead-specific A/B wrappers: templates for "stock vs variant" runs, exercised by the tests with a fake binary | Legacy, not extended |
| `tools/energy.py` | RAPL CPU-package meter with wrap handling. Linux-only sysfs; on Windows `rapl` fails with a clear `MeterError` | Working, tested |
| `tools/gguf_q6k.py` | Minimal GGUF reader (`Reader`, `parse`) plus Q6_K dequantization | Working |
| `tools/analysis/gguf_heads.py`, `gguf_active.py` | Read GGUF tensor tables over HTTP range requests (no download): head type, active bytes per token, MoE-aware | Scripts |
| `tools/gguf_download.py`, `tools/gguf_reference.py`, `tools/lfm3_prompts.json` | Quant set download (BF16, Q8_0, Q6_K, Q5_K_M, Q4_K_M at the pinned revision) + Q3_K_M derived from BF16; sha256/size/source manifest in `cache/gguf/manifest.json` and `docs/results/quant-check/models.json`; reference greedy run; 16 prompts with HF prompt IDs | Working |
| `test/` | `test_llama_greedy_check.py` + `fake_llama_greedy.py` (fault injection), `test_energy.py`, `test_gguf_download.py` + `fake_llama_quantize.py`, `test_quantcheck.py` + `fake_qc_logits.py` (metrics edges, pack/scorer, fault injection), `test_checks.py` (every check type incl. unit-test hook), `test_outcomes.py` (workloads, template rendering from a hand-built GGUF, gen-text parsing, divergence/outcome logic, fake-binary end-to-end), `test_cli.py` (thresholds config, detokenizer, report verdicts/HTML, receipt verification, CLI end to end with fakes), `test_validation.py` (phase 5a: force reference logits, noise floor with jitter knobs, above-floor report gating, receipt noise floor, template gate, `noise` / `--noise-floor` CLI), `test_events.py` (phase 8: event validation, streaming engine, replay), `test_tui.py` (phase 8: Textual pilot on `test/fixtures/tui`, missing Textual / no TTY, exports, drill-downs, `qc_tui_shots`) | Passing on native Windows (273 tests; 6 real-binary checks need `LLAMA_GREEDY_BIN`, 2 need `LLAMA_QC_BIN`). The viewer's 25 vitest tests live in `web-viewer/src/lib/quantcheck.test.ts` |
| `docs/results/` | Recorded LFM3 runs (the viewer's input format); `docs/results/quant-check/` holds the phase-1 smoke runs, `models.json`, `fidelity-lfm3.json` (phase 2: KLD, top-1, flips per quant, chat off/on), `outcomes-lfm3.json` (phase 3: outcome classes and first divergence per quant), `lfm3-cuda/` (full CLI run gated above the measured noise floor: report JSON, self-contained HTML and receipt), `tui/` (TUI demo replay, live CUDA+CPU run, screenshots) and `validation.json` (phase 5a: ref-vs-ref, noise floor, planted degradations, KLD agreement, speed) | Example data |
| `web-viewer/`, `web-viewer/README.md` | Standalone Vite + React evidence viewer for a `quantcheck-report/1` JSON: `App.tsx` (tabs: fidelity & verdict, flips, outcomes, receipt; open/drop a report), `lib/quantcheck.ts` (parser + recompute of every number), `lib/reportData.ts` (bundles `docs/results/quant-check/lfm3-cuda/report.json`), `components/`, `lib/quantcheck.test.ts` (25 vitest tests). Recomputes and cross-checks the report in the browser; no model, no CertHead code | Working, tested |
| `tools/qc_accept.py` | One-command acceptance run: python suite, viewer `npm test` + `npm run build`, CUDA `quantcheck run` (json-extract, Q8_0+Q3_K_M), strict-threshold report (expect exit 1), `verify-receipt` on the new and the committed receipt, missing-run exit 2, plus a provenance scan of every `docs/results/quant-check/*.json` (keys may be flat or nested; a file lists inapplicable fields in `provenanceNa`) → `runs/accept/summary.json` | Working, CUDA |
| `quantcheck/tui/`, `docs/quant-check/tui.md` | Phase 8: Textual TUI `python -m quantcheck tui`, live (same arguments and exit code as `run`) or `--replay` without a GPU: grid per quant and backend, token strip, verdict bar, drill-downs into flips, regressions and devices, export of report + receipt (`e`), `--headless --exit-on-done` for CI. `state.py` (events → rows), `sources.py`, `render.py`, `app.py`, `screens.py`, `export.py`; Textual is optional (exit 2 without it or without a TTY) | Working, tested |
| `quantcheck/events.py`, `quantcheck/replay.py` | Phase 8: typed live events `quantcheck-events/1` streamed by `run` into `<out>/events.jsonl` (`--no-events` skips it; strict validation, cancel); `--backends cuda,cpu` runs per backend and writes `devices.json`; `replay.py` validates a whole events file and replays it at any speed | Working, tested |
| `tools/qc_tui_shots.py`, `tools/qc_tui_demo.py` | Phase 8: screenshots from Textual pilot sessions over the demo replay (SVG export, written locally and gitignored; PNG through headless Chrome) into `docs/results/quant-check/tui/`; packaging of a recorded run as the demo replay `docs/results/quant-check/tui/run-lfm3` (checks the replay shows the same results, 2 MB limit) | Working |
| `docs/background/` | CertHead proposal 04 and report: context for the earlier measurements below | Reference |

## Install

LLM agents: see **[AGENTS.md](AGENTS.md)** for the headless, JSON-first workflow (`setup`, `hub`, `models`, `dataset`, `run --json`, `summary`, `share`).

```
pip install "quantcheck[tui] @ git+https://github.com/Ungter/larplens.git"  # from a git URL
pip install -e ".[tui]"                                                # or a local checkout (from the repo root)
quantcheck tui                                                         # same as `python -m quantcheck tui`
```

`[tui]` adds Textual; `[hf]` adds torch, transformers, safetensors and accelerate for safetensors checkpoints. Every non-TUI command needs only numpy, jinja2 and huggingface_hub. In a checkout all paths stay repo-relative (`cache/`, `build/`, `docs/...`); an installed copy reads the bundled data in `quantcheck/data` and keeps mutable state in the user cache (`%LOCALAPPDATA%\quantcheck`, `~/Library/Caches/quantcheck`, `$XDG_CACHE_HOME/quantcheck` or `~/.cache/quantcheck`; override with `QUANTCHECK_CACHE`).

The engine (`build/bin/qc_logits`) is built from the pinned llama.cpp: the **Dependencies** tab of `quantcheck tui` (Fetch llama.cpp, then Build CPU / Build CUDA, or Build Metal on macOS), `scripts/build.sh` on Linux/macOS (CUDA when `nvcc` is on PATH, arch `QUANTCHECK_CUDA_ARCH` or `native`; Metal on macOS; CPU otherwise) or `scripts\build_windows.cmd` on Windows (CUDA sm_86).

## Quick start

**1. Interactive setup** — from the repo root, run:

```
python -m quantcheck tui
```

Choose **Replay** for the included demo (no GPU or models). For a live benchmark,
use **Dependencies** to prepare the engine, **Hugging Face** to paste a model link,
**Models** to pick GGUF files or safetensors checkpoints (Transformers or EXL3),
**Datasets** for sample or custom prompts and problems, then **Run** to choose CPU,
CUDA or both. See [the TUI guide](docs/quant-check/tui.md) for input formats.

![quant check TUI: grid mid-run and final verdict](docs/results/quant-check/tui/tui-grid.png)

The TUI (`docs/quant-check/tui.md`) shows each quant's fidelity, flips and outcome regressions as they stream in; `f`/`o`/`d` drill into flips, regressions and devices, `e` exports report + receipt, `q` quits with `run`'s exit code.

`python -m quantcheck share --run runs/quant-check/lfm3-cuda` writes one self-contained `results.html` (tradeoffs, judged answers, provenance) that works offline.

**2. Live run (Windows, CUDA):** build, download the models, measure the noise floor, then watch `run` in the TUI (it takes the same arguments; `--backends cuda,cpu` adds the CPU-vs-CUDA comparison, `--exit-on-done --headless` runs without a screen):

```
scripts\build_windows.cmd                              # pinned llama.cpp (CUDA sm_86) + qc_logits/llama_greedy -> build/bin
python tools/gguf_download.py                          # BF16..Q4_K_M from HF, Q3_K_M derived; cache/gguf/manifest.json + models.json
python tools/qc_validate.py                            # validation + noise floor -> runs/quant-check/validation/noise-floor.json
python -m quantcheck tui --models docs/results/quant-check/models.json --quants Q8_0,Q6_K,Q5_K_M,Q4_K_M,Q3_K_M ^
    --prompts tools/lfm3_prompts.json --workloads workloads/qa-exact.jsonl workloads/json-extract.jsonl workloads/tool-calls.jsonl ^
    --backend cuda --threads 8 --config quantcheck.toml --noise-floor runs/quant-check/validation/noise-floor.json ^
    --out runs/quant-check/lfm3-tui --k 32 --steps 64 --gen-k 8
```

**3. CLI, report, viewer, acceptance** (same run without the TUI, for CI):

```
python -m quantcheck run --models docs/results/quant-check/models.json --quants Q8_0,Q6_K,Q5_K_M,Q4_K_M,Q3_K_M ^
    --prompts tools/lfm3_prompts.json --workloads workloads/qa-exact.jsonl workloads/json-extract.jsonl workloads/tool-calls.jsonl ^
    --backend cuda --threads 8 --config quantcheck.toml --noise-floor runs/quant-check/validation/noise-floor.json ^
    --out runs/quant-check/lfm3-cuda --k 32 --steps 64 --gen-k 8
python -m quantcheck report --run runs/quant-check/lfm3-cuda --config quantcheck.toml ^
    --noise-floor runs/quant-check/validation/noise-floor.json ^
    --out docs/results/quant-check/lfm3-cuda/report.json --html docs/results/quant-check/lfm3-cuda/report.html ^
    --receipt docs/results/quant-check/lfm3-cuda/receipt.json        # exit 0 pass, 1 thresholds failed, 2 usage error
cd web-viewer && npm install && npm run dev            # viewer: bundled report, or open/drop any report.json
cd .. && python tools/qc_accept.py                     # acceptance checks + provenance scan -> runs/accept/summary.json
```

Reference: `docs/quant-check/cli.md` (CLI, thresholds, exit codes), `docs/quant-check/STATUS.md` (phase log, verified numbers), `web-viewer/README.md` (viewer).

## Wiring notes (Windows native)

- Build: `scripts\build_windows.cmd`. It calls VS 2022 `vcvars64.bat`, clones `third_party/llama.cpp` at pinned `e922afc6eaafefa3aafe1ef5a806643171b46841` when missing, configures with `-G "Visual Studio 17 2022" -A x64 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86` (CUDA 12.8) and builds Release. Idempotent. Output in `build/bin`: `llama_greedy.exe`, `qc_logits.exe`, `llama-quantize.exe`, `llama-perplexity.exe`, `llama-bench.exe`, `llama-completion.exe`, next to the llama/ggml DLLs.
- Run: `build\bin\llama_greedy.exe <model.gguf> <steps> <prompt>...` with `QC_THREADS=8` and `QC_NGL=0` (CPU) or `QC_NGL=99` (full CUDA offload). Invalid env values exit 1; `QC_NGL>0` without a GPU backend exits 1.
- Logits tool: `build\bin\qc_logits.exe --mode gen|force --model <gguf> --prompts <file.json> --out <file.jsonl> [--k 32] [--steps 64] [--chat]` (same `QC_THREADS` / `QC_NGL`). Prompts and references come from the JSON file, never argv. Phase 2 run: `python tools/qc_run.py --k 32 --steps 64 --threads 8 --ngl 99 --chat both`.
- Tools default to `--meta cache/lfm3/meta.json`. `tools/lfm3_prompts.json` has the same fields (`model`, `revision`, `v`, `d`, `steps`, `prompts`, `promptIds`), so pass `--meta tools/lfm3_prompts.json`.
- Models: `python tools/gguf_download.py` fills `cache/gguf/` (HF cache on G:) and writes the manifest; `--quantize-bin` defaults to `build/bin/llama-quantize.exe`. `third_party/`, `build/`, `cache/`, `runs/` stay out of git (`.gitignore`).
- The viewer is standalone: `web-viewer/src/lib/reportData.ts` imports one committed file, `docs/results/quant-check/lfm3-cuda/report.json`, and has its own `styles.css`. Run it with `cd web-viewer && npm install && npm run dev` (or `npm test`, `npm run build`); details in `web-viewer/README.md`.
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
