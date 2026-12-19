# Quant check · status log

## Rules for every phase

- **Commit as you go:** one commit for each finished, tested unit of work (build script, a C++ tool, a module with its tests, a results file). Never save it all for one big commit at the end of a phase. Run the relevant tests before each commit.
- **Message:** one line `type(scope): subject` (feat, fix, test, docs, build, chore, refactor), then a short body of bullets, one change each.
- **Staging:** check `git status`, then stage explicit paths (`git add <paths>`), never `git add -A` or `git add .`. Never stage `third_party/`, `build/`, `cache/`, `runs/`, `node_modules/`, `dist/`, `.empryo/`, GGUFs or other large binaries. Keep committed files small; summaries go to `docs/results/quant-check/`.
- **Parallel phases** (5a validate, 5b viewer) commit only their own paths. If `.git/index.lock` exists, wait and retry.
- **Never** push, amend or rewrite earlier commits, reset, rebase, or use `--no-verify`.
- Keep this rules section at the top; append phase sections below.

## Phase log

## Phase 1 · Windows-native CUDA toolchain

**Built**
- llama.cpp `e922afc6eaafefa3aafe1ef5a806643171b46841` (native LFM3 support at the pin; no newer commit needed) in `third_party/llama.cpp`; Release, VS 2022 generator x64, CUDA 12.8, `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=86`. All DLLs and tools land flat in `build/bin`: `llama_greedy.exe`, `llama-quantize.exe`, `llama-perplexity.exe`, `llama-bench.exe`, `llama-completion.exe` (llama-cli at this commit).
- `CMakeLists.txt` (root) builds `tools/llama_greedy.cpp` against that llama; `scripts/build_windows.cmd` is the single entry point (vcvars64, clone/checkout pin, configure, build; idempotent, incremental re-run verified).
- `tools/llama_greedy.cpp`: `QC_THREADS` (CERTHEAD_THREADS alias, only when unset), strict `QC_NGL` 0..999 (default 0; 99 = full CUDA offload; >0 without a GPU fails), header adds `backend`, `n_gpu_layers`, `device`. Windows argv is re-read as UTF-16→UTF-8 so non-ASCII prompts tokenize to the HF `promptIds` (the fail-closed prompt-ID check caught the ANSI-argv corruption on prompts 6 and 14).
- `tools/gguf_download.py`: pinned-revision download of BF16/Q8_0/Q6_K/Q5_K_M/Q4_K_M into `cache/gguf/` (HF cache on G:), Q3_K_M derived from BF16 with `llama-quantize`; sha256/size/source manifest in `cache/gguf/manifest.json` and tracked `docs/results/quant-check/models.json`.

**How to run**
- Build: `scripts\build_windows.cmd` (works from clean `third_party/` and incrementally).
- Models: `python tools/gguf_download.py` (idempotent; reuses cached blobs and an existing Q3_K_M).
- Suite: `python -m unittest discover -s test -p "test_*.py"`; real-binary checks: `set LLAMA_GREEDY_BIN=build\bin\llama_greedy.exe` (+ `LLAMA_GREEDY_GGUF=<bf16.gguf>` for the 1-step smoke).
- Smoke: `python cache\phase1_smoke.py` → `docs/results/quant-check/phase1-smoke.json` + raw captures in `raw/`.

**Verified** (`docs/results/quant-check/phase1-smoke.json`)
- Suite on native Windows: 76 tests green with fakes (11 for `gguf_download`), and 76 green with `LLAMA_GREEDY_BIN` + BF16 GGUF (all 6 RealBinary checks run).
- LFM3-1.7B-BF16, 16 prompts × 24 steps, `QC_THREADS=8`: CPU (`QC_NGL=0`) 24.3 s wall, 15.8 tok/s; CUDA (`QC_NGL=99`) 5.6 s, 68.1 tok/s. `llama_greedy_check.py --mode dense --ngl/--backend` exits 0 on both raw captures; headers echo `backend=CPU n_gpu_layers=0` / `backend=CUDA n_gpu_layers=99`, `device=NVIDIA GeForce RTX 3080 Ti`, driver 621.40.
- CPU vs CUDA greedy agreement: **384/384** positions identical, no prompt diverges.
- Model set (sha256 in `models.json`, revision `cd0c74c575b5c416f3011b5b4c298077f26ca8c2`): BF16 3,466,626,336 B (`39158a79…`), Q8_0 1,846,238,496, Q6_K 1,427,638,304, Q5_K_M 1,258,663,200, Q4_K_M 1,099,627,808 (`3793e1e6…`, matches the HF etag), Q3_K_M 914,905,056 (derived locally, `8473d37e…`).

**Open issues**
- `llama_decode` is deprecated at the pin (`llama_process`); two C4996 warnings in `llama_greedy.cpp` — switch when the decoder is next touched.
- llama.cpp's vendored cpp-httplib warns "OpenSSL not found" (HTTPS disabled there; unused by our tools).
- RAPL energy meter is Linux-only; `--energy-meter rapl` fails closed on Windows (message names Linux sysfs).
- Old Q4_K_M copy under `G:\fireworkswaves\cache\...` is a dangling 0-byte symlink; ignored, Q4_K_M was downloaded fresh.

## Phase 2 · Reference pack + teacher-forced scorer (roadmap 1-2)

**Built**
- `tools/qc_logits.cpp` → `build/bin/qc_logits.exe` (CMake target `qc_logits`, same flags/link as `llama_greedy`). Uses the non-deprecated `llama_batch_ext` + `llama_process` API. Modes: `gen` (greedy decode per prompt) and `force` (prompt tokens + reference continuation in ONE batched decode per sequence). Flags: `--mode gen|force --model --prompts <file.json> --out <file.jsonl> [--k 32] [--steps 64] [--chat]`; `QC_THREADS` (CERTHEAD_THREADS alias) and `QC_NGL` parsed strictly as in `llama_greedy`, same stderr header. `--chat` formats the string prompt with the GGUF's own template via `llama_chat_apply_template` (chatml detection; LFM3 GGUF carries `chat_template`) and tokenizes without BOS.
- JSONL: `header` (tool `qc_logits/1`, mode, k, chat, threads, backend, n_gpu_layers, device, n_vocab) → per prompt `prompt` line (id, `prompt_ids`, n_positions, rendered `text` when chat) → one `pos` line per position (`token`, `topk_ids`, `topk_logprobs` in nats, `lse` of the full logits, `margin`; force adds `ref_logprob`, `ref_rank`) → `end` with counts. Definitions: `logprob(i) = logits[i] - lse`, `margin = logprob(top1) - logprob(top2)` (nats), `rank = 1 + #{j: logits[j] > logits[i]}`. Non-finite logit, bad prompt file, out-of-range token id or failed decode exits 1.
- `quantcheck/`: `engine.py` (run + strict JSONL/stderr-header validation, provenance: llama.cpp commit, CMakeCache build flags, backend, threads, GPU name, driver), `refpack.py` (`build_refpack` via gen, `load_refpack` re-verifies data sha256 and shapes), `scorer.py` (`score` via force, verifies prompt ids, reference tokens and layout against the pack), `metrics.py` (top-1 agreement, KLD lower bound, flip classes, mean reference-token logprob, per-prompt + aggregate, ranking check).
- Pack format `quantcheck-refpack/1`: `manifest.json` (weights sha256 + bytes, `promptsSha256`, k, steps, chat, positions, tool version, llama.cpp commit + build flags, backend, threads, n_gpu_layers, GPU, driver, data sha256) + `data.npz` + raw `prompts.gen.json` / `gen.jsonl`.
- `tools/qc_run.py`: builds the BF16 pack(s), scores the five quants, writes `docs/results/quant-check/fidelity-lfm3.json`.
- Tests: `test/test_quantcheck.py` (40) + `test/fake_qc_logits.py` (fault injection).

**How to run**
- Build: `scripts\build_windows.cmd` (adds `qc_logits.exe`; incremental ~10 s).
- Real run: `python tools/qc_run.py --k 32 --steps 64 --threads 8 --ngl 99 --chat both` (packs and raw force output under `runs/quant-check/`).
- Suite: `python -m unittest discover -s test -p "test_*.py"` (116 tests, 8 skipped). Real binary: `set LLAMA_QC_BIN=build\bin\qc_logits.exe` (+ `LLAMA_QC_GGUF=<bf16.gguf>` for the 1-step smoke).

**Verified** (`docs/results/quant-check/fidelity-lfm3.json`)
- Suite on native Windows: 116 tests green (40 new for quantcheck; 8 skipped = 6 `LLAMA_GREEDY_BIN` + 2 `LLAMA_QC_BIN` real-binary checks).
- CUDA run: `QC_NGL=99`, `QC_THREADS=8`, RTX 3080 Ti, driver 621.40, llama.cpp `e922afc6…`, build flags `GGML_CUDA=ON`, `CMAKE_CUDA_ARCHITECTURES=86`, VS 2022 generator. BF16 reference pack from `tools/lfm3_prompts.json`, k=32, 16 prompts × 64 positions = 1024 positions, chat template off and on (2 packs, ~55 s total for both packs + 10 force runs).

| quant | chat off KLD | top-1 | flips (near / confident) | chat on KLD | top-1 | flips (near / confident) |
|---|---|---|---|---|---|---|
| Q8_0 | 0.001285 | 1009/1024 | 15 (15 / 0) | 0.000909 | 1015/1024 | 9 (9 / 0) |
| Q6_K | 0.010758 | 999/1024 | 25 (23 / 2) | 0.004385 | 1000/1024 | 24 (24 / 0) |
| Q5_K_M | 0.015589 | 985/1024 | 39 (36 / 3) | 0.012970 | 991/1024 | 33 (30 / 3) |
| Q4_K_M | 0.035064 | 967/1024 | 57 (50 / 7) | 0.042171 | 939/1024 | 85 (65 / 20) |
| Q3_K_M | 0.112558 | 910/1024 | 114 (71 / 43) | 0.163663 | 886/1024 | 138 (72 / 66) |

- Ranking by mean KLD matches the expected order `Q8_0 < Q6_K < Q5_K_M < Q4_K_M < Q3_K_M` in both variants and on the average over variants (Q8_0 0.00110, Q6_K 0.00757, Q5_K_M 0.01428, Q4_K_M 0.03862, Q3_K_M 0.13811).
- Mean logprob the quant assigns to the reference token (chat off): Q8_0 −0.3457, Q6_K −0.3521, Q5_K_M −0.3560, Q4_K_M −0.3854, Q3_K_M −0.4846 (reference itself: −0.3439 in gen).
- Reference margin distribution (chat off, 1024 positions): median 3.62 nats, p05 0.208, 13.9 % below the default threshold ln 2 ≈ 0.693 (top-2 odds under 2:1) — the default sits near the 14th percentile, so most flips above it are real behaviour changes.
- Self-check (BF16 scored against its own chat-off pack, same backend/threads): 4/1024 top-1 differences, all near-ties (max reference margin 0.023), mean KLD 4.9e-5 — the gen-vs-force rounding floor, not a quant effect.

**Open issues**
- KLD is a **lower bound** from top-k (k=32) with the tail lumped into one bucket (coarsened `KLD(p̃||q̃) ≤ KLD(p||q)`; exact when k = vocab, unit-tested). A quant whose stored top-k leaves no tail mass has its bucket mass floored at 1e-12 (still a lower bound; documented in `metrics.py`). Raising k tightens it; a full-vocab run is the reference for phase 6's `llama-perplexity` comparison.
- gen (reference pack) and force (scorer) decode the same tokens in different batch shapes, so BF16 vs its own pack is not exactly 0 (see self-check). Phase 6 should set thresholds above this floor.
- `--chat` uses llama.cpp's template detection (chatml here), not the HF `chat_template.jinja`; the rendered text is stored per prompt in the pack and results.
- `llama_greedy.cpp` still uses the deprecated `llama_decode`; `qc_logits.cpp` uses `llama_batch_ext`/`llama_process` and builds warning-free.

## Phase 3 · Free generation + outcome checks + workloads (roadmap 3)

**Built**
- `tools/qc_logits.cpp` (rebuilt): `--no-bos` (tokenize rendered text without adding BOS), `--stop-eog` (gen ends after an end-of-generation token; the prompt line reports the emitted count), and one `gen_text` line per prompt in gen mode (`{"type":"gen_text","prompt","tokens","text"}`, detokenized with special tokens removed). JSON header now echoes `no_bos`/`stop_eog`; `engine.run` fails closed when the echo is missing (stale binary). `force` mode unchanged.
- `quantcheck/`: `gguf_meta.py` (minimal GGUF metadata reader, no third-party deps), `template.py` (renders messages+tools through the GGUF's own `tokenizer.chat_template` with jinja2: `trim_blocks`/`lstrip_blocks`/`keep_trailing_newline`, pass-through `{% generation %}` block for HF's extension tag, `enable_thinking` default false), `checks.py` (exact normalized, regex, JSON parse + local JSON-Schema subset, LFM3 tool-call parse + order-insensitive argument AST match, `unit_test` command hook with timeout), `workloads.py` (JSONL loader/validator, workload sha256), `outcomes.py` (answer text = after the last `</think>`, `first_divergence`, 4-way outcome class, `generate` with separate raw/chat runs, `compare`/`summarize`). `engine.py` parses `gen_text` lines.
- `workloads/qa-exact.jsonl` (61), `workloads/json-extract.jsonl` (53), `workloads/tool-calls.jsonl` (55); format and checks documented in `docs/quant-check/workloads.md`. Tool cases carry OpenAI-style tool schemas that are rendered into the system prompt via the GGUF template (`<tools>` block); the model's `<tool_call>/<function=>/<parameter=>` output is parsed by `checks.parse_tool_calls`.
- `tools/qc_outcomes.py`: BF16 reference + 5 quants × 3 presets, greedy gen on CUDA, writes `docs/results/quant-check/outcomes-lfm3.json` (provenance: weights sha256, workload sha256, rendered-prompts sha256, template sha256, llama.cpp commit + build flags, backend, threads, GPU, driver).
- Tests: `test/test_checks.py` (31) + `test/test_outcomes.py` (26) with fakes; `test/fake_qc_logits.py` extended (`--no-bos`, `--stop-eog`, `gen_text`, EOG-stop knob, `stale_header`/`missing_gen_text` faults).

**How to run**
- Suite: `python -m unittest discover -s test -p "test_*.py"` (173 tests, 8 skipped).
- Real run: `python tools/qc_outcomes.py --k 8 --threads 8 --ngl 99` (≈2.5 min CUDA; raw gen JSONL under `runs/quant-check/outcomes/<preset>-<model>/`).
- Calibration only: `python tools/qc_outcomes.py --only BF16` (prints per-case pass/fail reasons).

**Verified** (`docs/results/quant-check/outcomes-lfm3.json`, RTX 3080 Ti, driver 621.40, CUDA `n_gpu_layers=99`, threads 8, llama.cpp `e922afc6…`, greedy, `--stop-eog`, template sha256 `f45005c5…`, 169 cases)
- BF16 reference passes 169/169 (61 QA + 53 JSON + 55 tool calls). Calibration on BF16 fixed/dropped the cases BF16 itself failed: QA dropped `months-year`, `sides-triangle`, `add-30-40`, `sub-90-40`, `mul-9-6`, `sub-100-45`, `symbol-silver`, `season-after-summer`, `comparative-fast`, `color-sky`, `legs-insect`, `add-146-88`, `sub-500-228`, `div-84-7` (arithmetic/recall errors or rambling echo); `currency-usa` got `usd` added to `accept`; `seq-*` rephrased to "Continue this sequence". Tools: `currency-03/06` rephrased ("British pounds", "Swiss francs"). JSON preset passed 53/53 on first try.
- Outcomes (unchanged_pass / unchanged_fail / regression / improvement; identical token streams vs BF16):

| quant | QA (61) | JSON (53) | tool calls (55) |
|---|---|---|---|
| Q8_0 | 58 / 0 / 3 / 0, identical 56 | 53 / 0 / 0 / 0, identical 53 | 55 / 0 / 0 / 0, identical 53 |
| Q6_K | 57 / 0 / 4 / 0, identical 54 | 53 / 0 / 0 / 0, identical 53 | 55 / 0 / 0 / 0, identical 55 |
| Q5_K_M | 54 / 0 / 7 / 0, identical 49 | 53 / 0 / 0 / 0, identical 53 | 55 / 0 / 0 / 0, identical 54 |
| Q4_K_M | 46 / 0 / 15 / 0, identical 39 | 53 / 0 / 0 / 0, identical 53 | 55 / 0 / 0 / 0, identical 52 |
| Q3_K_M | 55 / 0 / 6 / 0, identical 49 | 53 / 0 / 0 / 0, identical 46 | 54 / 0 / 1 / 0, identical 45 |

Median first divergence on QA: Q8_0 2, Q6_K 1, Q5_K_M/Q4_K_M/Q3_K_M 0. Example regressions: Q4_K_M `days-week` → "70" (BF16 "7", diverges at token 0); Q3_K_M `alarm-08` → argument `"pick up kids\""` (stray quote); Q3_K_M `past-eat` → "eat" (BF16 "ate").
- Fail-closed paths exercised: stale header without `no_bos`/`stop_eog`, missing `gen_text`, `gen_text` token-count mismatch, duplicate `gen_text`, pos line after `gen_text`, prompt tokenization mismatch between ref and quant, unknown schema keyword, duplicate case ids, bad JSON with file:line.

**Open issues**
- QA exact answers are brittle: a single stray character fails the check, and the ranking is non-monotonic (Q3_K_M 6 regressions < Q4_K_M 15). Q3_K_M is the locally derived quant and its QA outputs happened to stay closer to BF16; JSON schema (53/53 for all quants) and tool calls (1 regression total) are the robust presets. Phase 4/6 should not read QA regression counts as a quant ranking.
- LFM3 with `enable_thinking=false` is prefilled with `<think></think>` and sometimes emits `</think>` itself (even echoing the answer); the checked answer is taken after the last `</think>`. Thinking-on gives natural output but 50-90 tokens per case and was not used for the presets.
- `tool_call` check requires exactly one call, matching arguments, and no text outside tool-call blocks; a model that calls two tools fails the case by design.
- `unit_test` hook is implemented and tested (stdin = output, exit 0 = pass, timeout = fail) but no preset uses it yet; `command` must be an argv list (no shell).
- Real-binary checks (`LLAMA_GREEDY_BIN`/`LLAMA_QC_BIN`) do not cover the new `--no-bos`/`--stop-eog`/`gen_text` path; it is verified by the CUDA run above.

## Phase 4 · CLI, report, receipt, CI exit code (roadmap 4)

**Built**
- `quantcheck/cli.py` + `quantcheck/__main__.py`: `python -m quantcheck` with `refpack` (BF16 pack), `run` (reference pack + teacher-forced scoring + free generation and checks, backend cpu|cuda = `QC_NGL` 0|99), `report` (JSON + single self-contained HTML + receipt, threshold verdict) and `verify-receipt` (re-hash every entry). Exit codes 0 pass, 1 thresholds failed (or receipt mismatch), 2 usage/validation error; documented in `docs/quant-check/cli.md`.
- `quantcheck/config.py` + `quantcheck.toml`: thresholds from TOML or JSON (`margin_threshold`, `max_kld`, `max_confident_flip_rate`, `max_outcome_regressions`, `[preset_regressions]`), overridden by `--max-kld`, `--max-confident-flip-rate`, `--max-outcome-regressions`, `--preset-regressions NAME=N`, `--margin-threshold`; unknown keys / bad types / out-of-range fail closed; a report with no `max_*` threshold is exit 2.
- `quantcheck/report.py`: verdict (gate passes when at least one quant meets every threshold; `smallestQuant` = smallest passing GGUF by bytes), fidelity table + inline SVG (KLD on log scale and confident flip rate, threshold lines), per-preset outcome table, flagged examples (top confident flips and outcome regressions with decoded token/answer text and reference margin), `noiseFloor: {"status": "not measured"}`. HTML has inline CSS/SVG only: no scripts, no external assets, text escaped.
- `quantcheck/receipt.py`: `quantcheck-receipt/1` — sha256/bytes of every GGUF, workload files (bytes + canonical case hash + prompts hash), refpack (`manifest.json`, `data.npz`), binary; llama.cpp commit + build flags; backend/threads/n_gpu_layers/GPU/driver; CUDA version (nvcc, else CMake), OS, Python; the `run`/`report`/`verify-receipt` commands and every qc_logits command with `QC_THREADS`/`QC_NGL`. `verify_receipt` re-hashes and recomputes workload hashes.
- `quantcheck/detok.py`: GGUF vocabulary detokenizer (GPT-2 byte-level BPE, SentencePiece `▁`, `<0xXX>`, special tokens verbatim). `outcomes.py`: generation keeps per-position margins; `compare` adds the reference margin at the first divergence token.
- Tests: `test/test_cli.py` (17) — config, detokenizer, report verdict/HTML escaping, receipt build/verify, and CLI end to end with `test/fake_qc_logits.py`: pass, threshold fail (exit 1), corrupted refpack (exit 2), missing model (exit 2), tampered workload/refpack (verify-receipt exit 1), bad config/usage (exit 2).

**How to run**
- Suite: `python -m unittest discover -s test -p "test_*.py"` (190 tests, 8 skipped).
- Full run: `python -m quantcheck run --models docs/results/quant-check/models.json --quants Q8_0,Q6_K,Q5_K_M,Q4_K_M,Q3_K_M --prompts tools/lfm3_prompts.json --workloads workloads/qa-exact.jsonl workloads/json-extract.jsonl workloads/tool-calls.jsonl --backend cuda --threads 8 --out runs/quant-check/lfm3-cuda --k 32 --steps 64 --gen-k 8` (2m57s on CUDA; raw output under `runs/quant-check/lfm3-cuda/work/`).
- Report + gate: `python -m quantcheck report --run runs/quant-check/lfm3-cuda --config quantcheck.toml --out docs/results/quant-check/lfm3-cuda/report.json --html docs/results/quant-check/lfm3-cuda/report.html --receipt docs/results/quant-check/lfm3-cuda/receipt.json`; `python -m quantcheck verify-receipt --receipt docs/results/quant-check/lfm3-cuda/receipt.json`.
- `report` also accepts `--fidelity/--outcomes` directly (the phase 2/3 result files give the same verdict).

**Verified** (`docs/results/quant-check/lfm3-cuda/`, RTX 3080 Ti, driver 621.40, CUDA 12.8, `QC_NGL=99`, threads 8, llama.cpp `e922afc6…`)
- Suite on native Windows: 190 tests green (17 new), 8 skipped (real-binary checks).
- Full run reproduced the phase 2 chat-off fidelity (KLD Q8_0 0.001285, Q6_K 0.010758, Q5_K_M 0.015589, Q4_K_M 0.035064, Q3_K_M 0.112558; confident flips 0 / 2 / 3 / 7 / 43 of 1024) and the phase 3 outcomes (QA regressions 3 / 4 / 7 / 15 / 6; JSON 0 for all; tool calls 0 except Q3_K_M 1) with the same 61/53/55 reference passes.
- Verdict with `quantcheck.toml` (`max_kld=0.02`, `max_confident_flip_rate=0.005`, `max_outcome_regressions=0`, `qa-exact=8`): **PASS, smallest quant meeting all thresholds Q5_K_M (1,258,663,200 B)**; passing Q8_0, Q6_K, Q5_K_M. Failures: Q4_K_M kld 0.0351 > 0.02, confident flip rate 0.00684 > 0.005, qa-exact regressions 15 > 8; Q3_K_M kld 0.1126 > 0.02, flip rate 0.0420 > 0.005, tool-calls regressions 1 > 0.
- Report files: `report.json` 24 KB, `report.html` 27 KB (inline SVG, no `<script>`/`<link>`/`src=`), `receipt.json` 19 KB (6 models, 4 workload entries, refpack manifest+data, `build/bin/qc_logits.exe`, CUDA 12.8, Windows 11, Python 3.12.2, 25 tool commands). `verify-receipt`: 16 hashes verified.
- Flagged examples: 10 confident flips, e.g. Q3_K_M prompt p1 pos 52 (Fibonacci) reference `11` vs quant `40`, reference margin 4.65 nats; 12 regressions, e.g. Q4_K_M `qa-exact` `days-week` `7` → `70`, reference margin 6.62 nats.
- Fail-closed paths exercised by the CLI tests: threshold fail exit 1, corrupted `data.npz` exit 2 before any report file is written, missing model/prompts exit 2, unknown config key exit 2, no thresholds exit 2, tampered workload/refpack `verify-receipt` exit 1, unreadable receipt exit 2.

**Open issues**
- Receipt paths are local (`cache/gguf/…`, `runs/quant-check/lfm3-cuda/refpack`, `build/bin/qc_logits.exe`), so `verify-receipt` passes only where those files exist; a fresh clone must build and download first. `runs/` and `cache/` are gitignored, only `report.json`/`report.html`/`receipt.json` are committed.
- `run` always rebuilds the reference pack (no reuse flag) and builds a single variant (chat off by default; `--chat` for the templated one). `report` accepts the two-variant phase 2 results and averages KLD and flip rate over variants.
- Fidelity prompt labels are `p0`…`p15` because `tools/lfm3_prompts.json` entries carry no `id`; the pack manifest stores those labels.
- Flagged flips are capped at 10 confident + 5 near-tie per quant in the fidelity result (`cli.py`), so the report cannot list flips beyond that; the noise-floor field is `not measured` until phase 5.
- The HTML report is static (inline SVG + tables); the interactive viewer is phase 5.

## Phase 5a · Validate the tool itself (roadmap 6)

**Built**
- `quantcheck/refpack.py`: reference logits now come from a second, teacher-forced (`force`) pass over the BF16 greedy tokens (`reference_logits='force'` default; manifest `workload.referenceLogits`, raw `prompts.force.json` / `force.jsonl`). `'gen'` keeps the old incremental logits. `load_refpack` keeps the top-1 token check for gen packs only.
- `quantcheck/noise.py` (`quantcheck-noise/1`): builds the reference pack with the base configuration, asserts the reference scored against itself is identical (0 flips, KLD 0; otherwise `NoiseError`), then scores BF16 against it at CPU threads 4/8/16/24, on CUDA, and compares gen vs force logits. `floor = {kldMeanMax, kldMaxMax, flipMaxMargin, confidentFlipRateMax, marginThreshold, threads, backends}`; `check_noise_floor` validates the document.
- `quantcheck/report.py`: `noise_floor` + `noise_ref` inputs; measured floor fills `noiseFloor`, adds per-quant `flipsAboveFloor` / `confidentFlipRateAboveFloor` / `kldMeanAboveFloor`, sets the effective margin threshold to `max(margin_threshold, floor.flipMaxMargin)`, gates `kld_above_floor` / `confident_flip_rate_above_floor`, limits flagged flips to above-floor margins, and renders the floor table in the HTML. `metrics.compute` now stores `flips.refMargins`.
- Template gate: `config.py` key `require_template_match` (bool, default false; `quantcheck.toml` sets true), `cli.py` records per-quant `chatTemplate: {sha256, referenceSha256, matches}`, `report.py` fails the quant with `chat_template_mismatch` (printed with `!=`).
- `quantcheck/receipt.py`: `noiseFloor` entry (file + sha256, model sha256, prompts sha256, base, floor values, or `not measured`); `verify-receipt` re-hashes the floor file; a floor measured on a different model than the reference is a receipt error.
- `quantcheck/cli.py`: new `noise` subcommand (`--model --prompts --out --k --steps --chat --threads-list 4,8,16,24 --base-backend cuda --base-threads 8 --no-cuda`); `run` and `report` accept `--noise-floor PATH` (fail closed on missing/invalid file, exit 2).
- `tools/qc_validate.py` (+ `--only` to re-run one step): runs all five validation steps and writes `docs/results/quant-check/validation.json` (`quantcheck-validation/1`) with provenance and `checks`/`passed`. `workloads/kl-text.txt` (fixed KLD text) and generated `workloads/speed-200.json` (200 prompts).
- Tests: `test/test_validation.py` (17) + fake knobs `FAKE_QC_ENV_NOISE` (thread/backend jitter) and `FAKE_QC_GEN_NOISE` (gen-vs-force jitter); one phase-2 test now builds a `gen` pack for the token/top-1 check.

**How to run**
- Validate: `python tools/qc_validate.py` (~12 min on CUDA; raw under `runs/quant-check/validation/`). Floor only: `python -m quantcheck noise --model <BF16.gguf> --out runs/quant-check/noise.json`. Gate with it: add `--noise-floor runs/quant-check/noise.json` to `run`/`report`.
- Suite: `python -m unittest discover -s test -p "test_*.py"` (207 tests, 8 skipped).

**Verified** (`docs/results/quant-check/validation.json`, `docs/quant-check/validation.md`; all five checks pass)
- Ref vs ref: BF16 force pack scored against itself, CUDA t8: 0/1024 flips, KLD 0.0 / 0.0, top-1 1024/1024.
- Noise floor: gen-vs-force 4 flips (mean KLD 5.06e-5, max 0.0156), CPU t4/t8/t16/t24 vs CUDA pack 3 flips (4.37e-5, max 0.00358; identical across thread counts), CUDA base 0. `flipMaxMargin 0.01528` nats, `confidentFlipRateMax 0` — all noise flips are near-ties.
- Planted (each CLI exit 1, flagged by thresholds): Q2_K from BF16 KLD 0.543, 179 confident flips, regressions QA 53/61, JSON 53/53, tools 15/55; Q8_0 with `blk.16.ffn_down.weight` int8 signs flipped (gguf-py) KLD 0.316, 99 confident flips, regressions 31/16/43; wrong chat template caught by `chat_template_mismatch` (template sha `ec8ad4a7…` vs `f45005c5…`); wrong reference model (Q3_K_M pack, Q8_0 quant) KLD 0.1087, 29 confident flips.
- KLD agreement (510 positions, `workloads/kl-text.txt`, `-c 512 -b 512`): llama-perplexity Q4_K_M 0.063116 / 84.902 % same-top, Q8_0 0.001171 / 97.451 %; ours k=32 0.047941 / 0.000920, k=512 0.060872 / 0.001132, same-top identical to 0.01 pp. k=512 gap −3.6 % (Q4_K_M) and −3.3 % (Q8_0); ordering holds.
- Speed (200 prompts × 32 steps = 6400 positions, threads 8, incl. model load): CUDA 10.3 / 9.2 / 9.1 s and CPU 51.2 / 36.5 / 32.8 s for Q8_0 / Q4_K_M / Q3_K_M; refpack 60 s once. Well inside "minutes on a laptop".

**Open issues**
- The wrong-template degradation is invisible to fidelity/outcomes (prompts are rendered with the reference template; the quant only tokenizes them); only `require_template_match = true` catches it.
- Phase 4 artifacts under `docs/results/quant-check/lfm3-cuda/` predate the force-derived reference logits and the template gate (they show `noiseFloor: not measured`); a fresh `run --noise-floor` regenerates them.
- Noise floor is per machine/build/driver; CPU thread count had no effect on this model, CPU vs CUDA and gen-vs-force dominate.
- KLD agreement is checked on one 510-position text; the k=32 lower bound is ~24 % (Q4_K_M) / ~21 % (Q8_0) below full-vocab KLD there.
- Speed covers teacher-forced scoring only; free-generation outcomes are timed per preset (phase 3).

## Phase 5b · Standalone evidence viewer (roadmap 5)

**Built** (`4fbaaa3 feat(viewer): standalone quant check evidence viewer`)
- `web-viewer/` rebuilt as a standalone Vite + React viewer for a `quantcheck-report/1` JSON; the old CertHead pieces (`GgufDemo.tsx`, `lib/gguf.ts`, `lib/ggufData.ts`, `model/tokenizer.ts`, vocab subset, `scripts/lfm3-vocab.mjs`, `test/gguf-web.test.ts`) are removed and `styles.css` is trimmed to the viewer's own classes.
- `src/lib/quantcheck.ts` (842 lines): strict report parser (wrong format, missing field, bad type, non-finite number, negative margin, no thresholds → error) plus `recompute()`, which derives top-1 agreement, mean KLD over variants, flips by class from the stored reference margins and `marginThreshold`, confident flip rate, above-floor values, threshold verdict, the smallest passing quant by bytes, per-preset outcome rows, flagged flips/regressions; any disagreement with the report's stored summary is reported as a mismatch.
- `src/lib/reportData.ts` bundles the committed `docs/results/quant-check/lfm3-cuda/report.json`; `App.tsx` opens or accepts a dropped `report.json` and switches between Fidelity & verdict, Flips, Outcomes and Receipt tabs (receipt tab is display-only). No model, refpack or GGUF is read; nothing runs inference.
- `web-viewer/README.md`: install/dev/test/build/preview and what each tab recomputes.

**How to run**
- `cd web-viewer && npm install && npm run dev` (bundled phase-4 report loads on start; "Open report JSON…" or drop any `report.json`).
- `npm test` (21 vitest tests in `src/lib/quantcheck.test.ts`), `npm run build` (`tsc --noEmit && vite build` → `dist/`), `npm run preview`.

**Verified**
- `npm test`: 21/21 pass — bundled LFM3 report parses and every recomputed number agrees with the stored summary; mismatch detection (changed stored KLD/verdict/flip class/outcome row, broken totals, flagged flips beyond the per-quant totals); fail-closed parsing; verdict boundary and byte tie-break; helpers.
- `npm run build` succeeds; no `@core` / old-path imports remain in `web-viewer/src`.
- `tools/qc_accept.py` runs both viewer steps and the committed report's receipt check: 8/8 checks OK.

**Open issues**
- The viewer checks the report against itself; file hashes are verified only by `python -m quantcheck verify-receipt`.
- Receipt tab shows provenance as recorded; it does not re-hash binaries, models or the refpack.
- No committed `dist/`; build locally (it is gitignored).

## Phase 7 · browser demo (stopped, replaced by a TUI)

A WebGPU browser demo was started and then dropped in favour of a Textual TUI: the TUI runs the real llama.cpp engine on any quant with full logits and the user's own workloads.

**Findings kept**
- Route A (GGUF WebGPU runtime, Space `webml-community/LFM3-1.7B-WebGPU-Pi` @ `3ad7ce87…`): `Lfm3ForCausalLM.forward` throws "forward is not supported; use generate/streamTokenIds" and the lm_head is fused with greedy picking, so no logits; only greedy top-1 per position is reachable. Kernels cover Q4_K_M and QAD-Q4_0 only. The bundle has no licence of its own.
- Route B (transformers.js 4.3.2 + `onnx-community/LFM3-1.7B-ONNX` q4f16): loads on the NVIDIA adapter, but the harness scored 0/64 top-1 agreement (mean KLD ≈ 10) on two prompts when it was stopped, an unresolved alignment bug.
- Recorded llama.cpp columns over the same 1024 reference positions (k=32): Q4_K_M CUDA 967 top-1, KLD 0.035064, 57 flips (50 near / 7 confident); Q4_K_M CPU 968, 0.035105, 56 (49/7); QAD-Q4_0 CUDA 949, 0.080126, 75 (54/21); QAD-Q4_0 CPU 949, 0.079799, 75 (54/21).
- QAD-Q4_0 stays in the model set (`tools/gguf_download.py`, `models.json`, `cdae231`).

**Removed** (recoverable from history): the spike harness and data (`744f916`, `d42cc89`, `8b9a1ca`, `f89b69b`, reverted in `d9ea6b6`) and `export-web` (`6ac3704`, reverted in `2305ee5`).

## Phase 8 · stream (live events under the TUI)

**Built** (`3362587`, `6d53f80`, `49a9458`, `a2f1546`, `2fc91d0`, `1ba0d27`)
- `tools/qc_logits.cpp`: every output line is flushed (`write_text` + `fflush`, header/prompt/end included); rebuilt with `scripts\build_windows.cmd`, warning-free. gen mode still writes a prompt's pos lines together (the prompt line needs the emitted count), force mode line by line.
- `engine.run(..., on_record=, cancel=)`: Popen + tail of `--out`; each complete line is validated by the same checks as `parse_jsonl` (now split into `_check_header` / `_check_end` / `_Body`) and passed on as a flat record. Cancel, timeout, a bad line or a callback error terminate the process; a non-zero exit raises `EngineError` before the rest is read; the finished file is then parsed and header-checked exactly as before. A stale `--out` is removed first. Without the new arguments the old `subprocess.run` path is unchanged.
- `quantcheck/events.py` (`quantcheck-events/1`): `run_start`, `stage`, `position`, `prompt_done`, `quant_summary`, `case`, `verdict`, `error`; strict per-field validation (unknown type/field, non-finite number, bad enum fail closed). `Emitter`: seq + run-relative `t` under a lock, listeners, `subscribe()` queues (None at close), `cancel` event; `EventsWriter` → `<run>/events.jsonl`.
- Wiring (all optional, default off): `build_refpack` / `outcomes.generate` emit stage start/progress/done per finished prompt; `scorer.score` streams one `position` per forced position (forced token, reference and quant top-1 + text, reference margin, flip class, KLD, top-5 ids/logprobs/text) plus `prompt_done` and `quant_summary`; `outcomes.compare` emits one `case` per case. `emitter.cancel` stops the running qc_logits.
- `cli run`: writes `events.jsonl` (`--no-events` skips it), `cmd_run(..., emitter=)` lets a caller watch and cancel. `--backends cuda,cpu` runs the full check per backend (first → `--out`, others → `--out/backends/<name>/`, each a complete run with its own receipt) and writes `devices.json` (`quantcheck-devices/1`: reference greedy tokens per prompt, per-quant KLD/top-1/flips/regressions per backend, outcome class agreement, combined verdict: pass when a quant passes on every backend). `--backend` unchanged.
- `quantcheck/replay.py`: `load_events` validates the whole file first (bad JSON, truncated line, seq gap, time going backwards, missing `run_start`, event after the verdict); `replay(path, speed=1.0|N|None, max_delay=)`.
- Tests: `test/test_events.py` (31); fake `FAKE_QC_STREAM_DELAY` and fault `crash_mid`.

**How to run**
- `python -m quantcheck run ... --backends cuda,cpu --config quantcheck.toml` (events in `<out>/events.jsonl`, comparison in `<out>/devices.json`).
- Replay: `for ev in quantcheck.replay.replay('runs/.../events.jsonl', speed=20): ...`.
- Suite: `python -m unittest discover -s test -p "test_*.py"` (239 tests, 8 skipped).

**Verified**
- Suite: 239 green, 8 skipped (real-binary checks). Single-backend `run` output (28 files: packs, raw JSONL, fidelity/outcomes/run/report/receipt) is byte-identical between `9c78e08` and the new code with events on (frozen clock); tests also pin on/off identity for packs, raw output and the CLI.
- Real binary, CUDA: Q4_K_M gen 16 prompts × 32 steps streamed 546 records (first prompt 0.98 s, end 2.97 s); force 530 records over 0.8–1.3 s.
- `run --quants Q8_0,Q4_K_M --workloads workloads/json-extract.jsonl --backends cuda,cpu --steps 32 --config quantcheck.toml` (6m15s; `runs/quant-check/stream-devices/`, not committed): CPU and CUDA BF16 greedy tokens identical (512/512, 16/16 prompts). Q8_0 KLD 0.001522 / 0.001454, top-1 504 / 506 of 512, flips 8 / 6 (all near-tie); Q4_K_M 0.042929 / 0.042660, 477 / 476, flips 35 (30/5) / 36 (32/4); JSON outcomes 53/53 same class on both. Verdict PASS, smallest Q8_0 on both backends (Q4_K_M fails kld and confident flip rate on both), exit 0. `events.jsonl` 2,736 events (2,048 positions, 212 cases), 1.4 MB, loads in 0.03 s, replays at ×1000 in 0.6 s; both receipts verify (9 hashes each).

**Open issues**
- gen-mode streaming is per prompt (pos lines are buffered until the prompt ends); force mode is per position.
- `events.jsonl` is not in the receipt (it is a progress log, not a result); its `run_start.provenance` records command, binary, llama.cpp commit, GPU, workload hashes.
- A multi-backend run builds one reference pack per backend; CPU free generation dominates its time (outcomes ~4.3 min on CPU vs ~43 s on CUDA here).
- The fflush rebuild changed `build/bin/qc_logits.exe`, so `verify-receipt` on the committed `docs/results/quant-check/lfm3-cuda/receipt.json` now reports 1 of 16 checks failed (binary sha256 `8f54ca5f…` expected, `bbe9e70d…` found) and `tools/qc_accept.py` shows 7/8; all other acceptance checks pass. The receipt is right to flag it; a fresh `run` + `report` regenerates those artifacts (already listed as stale in phase 5a).

## Phase 8 · tui (Textual front end)

**Built** (`855a9bd`, `629b5c0`, `2a864a5`, `3635362`, `f8f4fd8`)
- `python -m quantcheck tui` (`quantcheck/tui/`, `docs/quant-check/tui.md`): live mode takes the `run` arguments, validates them with `cli.prepare_run` before the screen opens and runs `cli.execute_run` in a worker thread fed by an `events.Emitter`; `--replay DIR|events.jsonl [--speed N]` plays a recorded run without a GPU; `--exit-on-done`, `--export-dir`. Textual is imported only by the subcommand: without it `tui` exits 2 (`pip install textual`), without a TTY it exits 2 pointing to `run`. `requirements.txt`: numpy, huggingface_hub, textual (optional).
- Modules: `state.py` (events → rows, flips, cases, device comparison, verdict; pure Python), `sources.py` (live / replay threads), `render.py` (Rich renderables, colour language green agree · amber near-tie · red confident/regression), `app.py` (main screen), `screens.py` (flips → flip detail, outcomes → case detail, devices), `export.py` (report.json/html + receipt through `cli._write_report`, per backend).
- Screen: header (model, devices with GPU and driver, llama.cpp commit, gate), activity line, grid per quant and backend (progress, top-1, log-scale KLD bar with a `max_kld` tick, near-tie/confident flips, regressions per preset, PASS/FAIL; one column per preset from 130 columns), token strip (row summary, gate failures, reference continuation coloured by flip class, ←/→ per prompt), verdict bar (smallest passing quant, exit code). Keys: arrows/enter, tab, `f` (filter all/confident/near-tie), `o`, `d`, `e`, `r`, `q`; quitting returns `run`'s exit code (live run quit early: cancelled, 2; replay: the recorded code).
- Case drill-down reads the check from the recorded workload file (only if its sha256 still matches) and reasons from `outcomes.json`, else re-evaluates the unclipped event text. Device view: per-position quant top-1 agreement on the common reference prefix, disagreements judged against `--noise-floor` (`flipMaxMargin` on the quant margin, `kldMeanMax` on ΔKLD).
- `cli.py`: `prepare_run`/`execute_run` split (`cmd_run` unchanged), `run_commands` shared with `report`, run arguments shared by `run` and `tui`.
- Tests: `test/test_tui.py` (26) with `App.run_test()` on `test/fixtures/tui/events.jsonl` (80 KB, fake binary, Q8_0/Q5_K_M/Q3_K_M × cuda/cpu, regenerated by `test/make_tui_fixture.py`); fake knob `FAKE_QC_NOISE_MAP`; `write_mini_gguf(vocab=)`.

**How to run**
- Live: `python -m quantcheck tui --models docs/results/quant-check/models.json --quants Q8_0,Q6_K,Q5_K_M,Q4_K_M,Q3_K_M,QAD-Q4_0 --backend cuda --threads 8 --config quantcheck.toml --out runs/quant-check/tui`.
- Replay: `python -m quantcheck tui --replay runs/quant-check/stream-devices --speed 20`, or the fixture `--replay test/fixtures/tui`.
- Suite: `python -m unittest discover -s test -p "test_*.py"` (265 tests, 8 skipped).

**Verified**
- Suite: 265 green (26 new), 8 skipped; the phase 8 byte-identity tests still pass on the split `cmd_run`.
- Real engine, CUDA, driven headless by the Textual pilot at 120×34: live run of 6 quants × 3 presets (`--steps 32`, `runs/quant-check/tui-live/`, not committed) took 235.8 s and streamed 5,461 events; every grid row equals `report.json` (KLD Q8_0 0.001522, Q6_K 0.011436, Q5_K_M 0.016391, Q4_K_M 0.042929, Q3_K_M 0.120153, QAD-Q4_0 0.094883; confident flips 0/1/1/5/28/13 of 512); verdict PASS, smallest Q5_K_M, exit 0. `e` wrote report.json/html + receipt.json with the same verdict. Drill-downs: Q3_K_M p2 pos 22 confident flip `)` → `)⏎` (margin 3.893 nats); Q4_K_M qa-exact `days-week` `7` → `70` (margin 6.618, reason from `outcomes.json`).
- Replay of `runs/quant-check/stream-devices` (cuda + cpu, 2,736 events) shows the phase 8 stream numbers; device view: BF16 tokens 512/512, same quant top-1 Q8_0 508/512, Q4_K_M 507/512.
- No TTY: `python -m quantcheck tui --replay test/fixtures/tui` exits 2 with the message.

**Open issues**
- Not run in an interactive Windows Terminal here; checked through the headless pilot (same app, headless driver) and the no-TTY path. Screenshots (now in `docs/results/quant-check/tui/`) are Textual SVG exports converted with Chrome.
- Export of a replay needs the run directory and the files the receipt hashes, like `report`; replaying the fixture alone cannot export (fails closed with the reason).
- Refpack and outcome progress move per prompt/case (gen-mode streaming, see stream open issues); scoring moves per position.
- After a live run `r` replays from memory at `--speed` (default 10); the replay starts from the first event.

## Phase 8 · live (real runs, demo replay, screenshots)

**Built** (`6e3658b`, `013e013`, `f15b80d`, `606eb32`, `13fc722`, `52f4f4e`, `4d74dac`, `5fae749`, `b0d64fc`)
- `tui --headless` (needs `--exit-on-done`): no screen or TTY, prints an ASCII verdict line, returns the run's exit code; a headless replay runs without pauses. A replay uses a noise floor file shipped next to `events.jsonl` when the recorded path is missing.
- UX fixes found in the live run: token strip lists every prompt of the row (confident/near-tie counts + continuation) instead of leaving half the screen empty; gate line lists only the run's presets that differ from the default (it showed `qa-exact ≤ 8` in a json/tool run); verdict bar says "passing on every backend" and names each backend's smallest quant (a CUDA `Q5_K_M PASS` badge next to a combined `Q8_0` read as a contradiction); diverged cases sort before identical ones within a class; devices screen gets a key hint.
- `replay.trim_tops` / `dump_events`, `tools/qc_tui_demo.py` (package a run as a demo replay, checks the replay shows the same rows/flips/cases/verdict, 2 MB limit), `tools/qc_tui_shots.py` (pilot sessions → SVG + PNG; SVGs byte-identical across runs), `tools/qc_accept.py` TUI checks.
- Tests: 5 new in `test/test_tui.py` (31); suite 270, 8 skipped.

**How to run**
- Live (as recorded): `python -m quantcheck tui --models docs/results/quant-check/models.json --quants Q8_0,Q5_K_M,Q4_K_M,Q3_K_M,QAD-Q4_0 --prompts tools/lfm3_prompts.json --workloads workloads/json-extract.jsonl workloads/tool-calls.jsonl --backends cuda,cpu --threads 8 --config quantcheck.toml --noise-floor runs/quant-check/validation/noise-floor.json --out runs/quant-check/tui-lfm3` (`--exit-on-done --headless` for no screen).
- Demo, no GPU or models: `python -m quantcheck tui --replay docs/results/quant-check/tui/run-lfm3 --speed 10`.
- Rebuild: `python tools/qc_tui_demo.py --run runs/quant-check/tui-demo --out docs/results/quant-check/tui/run-lfm3`, then `python tools/qc_tui_shots.py`.

**Verified** (RTX 3080 Ti, driver 621.40, CUDA 12.8, llama.cpp `e922afc6…`, threads 8, k 32, 16 prompts × 64 steps; driven by the Textual pilot at 160×48)
- Live run (`docs/results/quant-check/tui/live-lfm3/`: report + receipt per backend, `devices.json`): 1029 s (CUDA 166 s, CPU 864 s, mostly CPU generation), 12,924 events, every grid row of the final frame equal to the run's summaries; both receipts verify (15 hashes each). Verdict **PASS, smallest quant passing on both backends Q8_0** (CUDA alone Q5_K_M, CPU Q8_0), exit 0.

| quant | CUDA top-1 · KLD · flips n/c | CPU top-1 · KLD · flips n/c | regr. json/tool CUDA · CPU | gate CUDA · CPU | same quant top-1 | fidelity-lfm3 / phase 7 |
|---|---|---|---|---|---|---|
| Q8_0 | 1010 · 0.001316 · 14/0 | 1013 · 0.001628 · 11/0 | 0/0 · 0/0 | PASS · PASS | 1006/1011 | 1009 · 0.001285 · 15/0 |
| Q5_K_M | 983 · 0.015419 · 38/3 | 989 · 0.015912 · 31/4 | 0/0 · 1/0 | PASS · FAIL | 1006/1011 | 985 · 0.015589 · 36/3 |
| Q4_K_M | 964 · 0.035083 · 53/7 | 968 · 0.034463 · 49/7 | 0/0 · 0/2 | FAIL · FAIL | 1005/1011 | 967 · 0.035064 · 50/7; CPU 968 · 0.035105 · 49/7 |
| Q3_K_M | 908 · 0.112552 · 74/42 | 913 · 0.115235 · 68/43 | 0/1 · 0/1 | FAIL · FAIL | 994/1011 | 910 · 0.112558 · 71/43 |
| QAD-Q4_0 | 950 · 0.079854 · 53/21 | 949 · 0.079951 · 54/21 | 0/0 · 0/0 | FAIL · FAIL | 1003/1011 | 949 · 0.080126 · 54/21; CPU 949 · 0.079799 · 54/21 |

- Regressions: Q3_K_M `alarm-08` stray quote (both backends, as in phase 3); CPU only: Q5_K_M `person-08` invalid JSON (diverges at token 23, reference margin 4.44 nats), Q4_K_M `email-02`/`email-03` text outside the tool call (token 2, margins 10.9 / 8.6). Q4_K_M, Q3_K_M, QAD-Q4_0 also fail KLD and confident flip rate above the floor on both backends.
- **Differences, CUDA**: the run scores against force-derived reference logits (phase 5a default); `fidelity-lfm3.json` and phase 7 used gen logits. Re-scoring this run's quant outputs against the gen logits in its own refpack (`refpack/gen.jsonl`) reproduces every CUDA number of `fidelity-lfm3.json` (chat off) and the phase 7 CUDA columns exactly; gen vs force moves top-1 by 1–3 positions and KLD by under 2.5 % (near-tie positions change class).
- **Differences, CPU**: each backend builds its own BF16 reference; the CPU greedy continuation leaves CUDA's in 1 of 16 prompts (1010/1024 positions in the common prefix) and its logits are CPU logits. Phase 7 scored the CPU quant against the CUDA gen pack: doing that for Q4_K_M and QAD-Q4_0 against `runs/quant-check/refpack-bf16-plain` gives 968 · 0.035105 · 49/7 and 949 · 0.079799 · 54/21, the phase 7 numbers exactly.
- Demo replay `docs/results/quant-check/tui/run-lfm3/` (1,876,923 B): recorded live with `tui ... --exit-on-done --headless` (972 s, exit 0); scope cut to `--steps 14` (224 positions per quant and backend) and agreeing positions trimmed to reference top-1 / quant top-2 (events 2,182,104 → 1,832,628 B). CUDA KLD Q8_0 0.00181, Q5_K_M 0.02164, Q4_K_M 0.0519, Q3_K_M 0.1467, QAD-Q4_0 0.1250: the first 14 positions carry more KLD than the full 64, so Q5_K_M fails `max_kld` on both backends here; outcomes equal the full run; verdict PASS, smallest Q8_0 on both, exit 0; BF16 reference tokens CPU vs CUDA 224/224. Headless replay 0.7 s.
- Screenshots (`docs/results/quant-check/tui/`, next to the demo replay, from the demo replay at 150×40; PNG sizes after the fix-round regeneration, SVG intermediates are local and gitignored since then): `tui-grid.png` 483 KB (mid-run during CPU scoring above the final verdict), `tui-flip.png` 93 KB (Q4_K_M CUDA p7 pos 8 ` Book` → ` Dead`, margin 1.697 nats), `tui-outcome.png` 128 KB (Q3_K_M CUDA `alarm-08`, first divergence at token 9), `tui-devices.png` 192 KB (Q3_K_M: 10 positions with a different quant top-1).
- `python tools/qc_accept.py`: 9/10; the TUI checks pass (headless replay exit 0 = recorded, no TTY exit 2); the failing one is the stale `lfm3-cuda` receipt (phase 8 stream open issues).

**Open issues**
- The noise floor is measured on BF16 only (`flipMaxMargin` 0.0153 nats), so most CUDA-vs-CPU quant top-1 disagreements show as "above floor" (live run: 3/5/4/14/4 of 5/5/6/17/8 for Q8_0/Q5_K_M/Q4_K_M/Q3_K_M/QAD-Q4_0; demo: Q3_K_M differs at p14 position 0, identical context, quant margin 0.77 nats): quant kernels differ more between backends than BF16. A per-quant device floor would need its own measurement.
- CPU Q4_K_M breaks the tool-call format in `email-02`/`email-03` where CUDA Q4_K_M passes; reproduced by both runs, not investigated.
- The demo is a reduced scope; the full-scope events (6.9 MB) stay in `runs/quant-check/tui-lfm3/`. The mid-run frame is the replay held at an event, not a live capture (header says REPLAY).
- Still only the headless pilot and the no-TTY path; no interactive Windows Terminal session was run.

## Summary

**What works** (Windows native, CUDA 12.8, RTX 3080 Ti; llama.cpp `e922afc6…`)
- Build (`scripts\build_windows.cmd`) → `build/bin`: `llama_greedy.exe`, `qc_logits.exe` + stock llama tools; model set in `cache/gguf/` with sha256 manifest (`models.json` records the llama-quantize derivation + build flags).
- `python -m quantcheck refpack|run|report|verify-receipt|noise`: reference pack, teacher-forced KLD/top-1/flips, free-generation outcome checks, threshold verdict, self-contained HTML report, hashed receipt, measured noise floor. Exit codes 0/1/2, fail closed; 273 Python tests (8 real-binary skipped) with fake binaries, 25 vitest tests, 10 acceptance checks (`python tools/qc_accept.py`).
- Live stream (phase 8): `run` streams qc_logits output into typed events (`events.jsonl`, cancellable, GPU-free replay via `quantcheck.replay`); `--backends cuda,cpu` adds a CPU-vs-CUDA comparison (`devices.json`).
- TUI (phase 8): `python -m quantcheck tui` watches a run live (same arguments and exit code as `run`) or replays one without a GPU; drill-downs into flips, regressions and devices, export of report + receipt (`docs/quant-check/tui.md`). GPU-free demo: `python -m quantcheck tui --replay docs/results/quant-check/tui/run-lfm3`; live LFM3 CUDA+CPU run in `docs/results/quant-check/tui/live-lfm3/` (PASS, smallest quant passing on both backends Q8_0, exit 0).

**Headline LFM3 results** (`fidelity-lfm3.json`, `outcomes-lfm3.json`, `lfm3-cuda/report.json`)
- Ranking by mean KLD matches the expected order in both chat variants: Q8_0 0.00110 < Q6_K 0.00757 < Q5_K_M 0.01428 < Q4_K_M 0.03862 < Q3_K_M 0.13811.
- Flips by class (chat off, 1024 positions, near / confident): Q8_0 15 (15/0), Q6_K 25 (23/2), Q5_K_M 39 (36/3), Q4_K_M 57 (50/7), Q3_K_M 114 (71/43); chat on: 9 (9/0), 24 (24/0), 33 (30/3), 85 (65/20), 138 (72/66).
- Regressions (QA / JSON / tool calls, 61/53/55 cases; BF16 passes 169/169): Q8_0 3/0/0, Q6_K 4/0/0, Q5_K_M 7/0/0, Q4_K_M 15/0/0, Q3_K_M 6/0/1. QA is brittle (non-monotonic); JSON and tool calls are the robust presets.
- Full CLI run `lfm3-cuda/report.json` (regenerated in the TUI fix round: current `qc_logits.exe`, force-derived reference logits, gated above the measured noise floor; chat off, 1024 positions): KLD Q8_0 0.001316, Q6_K 0.010639, Q5_K_M 0.015419, Q4_K_M 0.035083, Q3_K_M 0.112552; top-1 1010 / 1000 / 983 / 964 / 908; flips (near / confident) 14 (14/0), 24 (22/2), 41 (38/3), 60 (53/7), 116 (74/42); regressions as above.
- Verdict with `quantcheck.toml` (`max_kld 0.02`, `max_confident_flip_rate 0.005`, `max_outcome_regressions 0`, `qa-exact=8`) above the noise floor: **PASS, smallest passing quant Q5_K_M (1,258,663,200 B)**; Q4_K_M fails KLD above floor 0.0350, confident flip rate above floor 0.00684 and qa-exact 15 > 8; Q3_K_M fails 0.1125, 0.0410 and tool-calls 1 > 0.
- Noise floor: gen-vs-force 4 near-tie flips, mean KLD 5.06e-5, max 0.0156; CPU t4/t8/t16/t24 vs CUDA 3 flips (4.37e-5); `flipMaxMargin 0.01528` nats, confident flip rate 0; ref-vs-ref 0 flips.
- KLD vs `llama-perplexity` (510 positions, `workloads/kl-text.txt`): ours k=512 0.060872 / 0.001132 vs 0.063116 / 0.001171 (Q4_K_M / Q8_0) — within 3.6 % / 3.3 %, same-top agreement identical to 0.01 pp; k=32 lower bound is ~24 % / ~21 % below.
- Speed (200 prompts × 32 steps, incl. load): CUDA 10.3 / 9.2 / 9.1 s and CPU 51.2 / 36.5 / 32.8 s for Q8_0 / Q4_K_M / Q3_K_M; full `run` 2m57s on CUDA.
- Validation: all 4 planted degradations caught (Q2_K, sign-flipped Q8_0, wrong chat template, wrong reference model; CLI exit 1).

**Known gaps**
- KLD is a top-k lower bound (k=32 default; k=512 within 3.6 % of full-vocab here).
- `fidelity-lfm3.json` (phase 2) still uses gen reference logits; `lfm3-cuda/` and the TUI runs use force-derived ones (gen vs force moves top-1 by 1–3 positions, KLD by under 2.5 %).
- Wrong-template degradation is caught only by `require_template_match = true`, not by fidelity/outcomes.
- Noise floor is per machine/build/driver; CPU thread count had no effect on this model.
- QA exact-answer regressions are brittle and not a ranking; `unit_test` check type is unused by the presets; `llama_greedy.cpp` still uses deprecated `llama_decode`; RAPL energy is Linux-only.
- Receipt paths are local, so `verify-receipt` needs the built binaries and `cache/gguf/` (build + download first).
- Viewer shows recorded provenance only; it does not re-hash files. It recomputes the above-floor gate but not the chat-template gate (a report with a `chat_template_mismatch` failure does not parse there).
- Backends are CPU and CUDA only; Vulkan/Metal and CertHead pieces are out of scope.
- Acceptance follow-up (done): `README.md` viewer row/wiring note and `build/bin` list updated; `web-viewer/README.md` added; `models.json` carries build flags + derivation provenance and `provenanceNa`; the provenance scan accepts nested provenance keys and per-file N/A fields.

## Fix round (TUI)

Gaps from `runs/accept/tui-review.md` (verdict FAIL), each fixed and checked as the review asks.

| gap | resolution | commit |
|---|---|---|
| 1 stale `lfm3-cuda` receipt | re-ran `run` (5 quants, 3 presets, cuda, `quantcheck.toml`, `--noise-floor runs/quant-check/validation/noise-floor.json`) and `report`; `verify-receipt` 17 hashes OK. Force-derived reference logits: KLD Q8_0 0.001316 … Q3_K_M 0.112552 (was 0.001285 … 0.112558), outcomes unchanged, PASS Q5_K_M. The viewer did not recompute the above-floor gate (4 "not recomputed" notes on the new report): it now parses the measured floor, recomputes and gates `kldMeanAboveFloor` / `confidentFlipRateAboveFloor` (25 vitest tests, build OK). STATUS summary, README, validation.md, web-viewer README updated | `9f92ae9` |
| 2 "(token)" in the case detail | `diverges` shows the text from the first different character on each side (alarm-08: `"time>…"` vs `"label>…"`) or which output ends; case events carry no token text, so the line says "first different text" | `f4d97a0` |
| 3 reason line wraps at 150 columns | "(recomputed from the event text)" on its own line under the reason | `f4d97a0` |
| 4 grid title said "live grid" | held frame titled "quant check · replay, mid-run (CPU scoring)"; PNGs regenerated | `f4d97a0` |
| 5 committed SVG duplicates | `git rm --cached` the 4 SVGs, gitignored, still written locally by `qc_tui_shots.py`; tui.md says so; README embeds `tui-grid.png` | `6bfbd64` |

**Verified**
- `python -m unittest discover -s test -p "test_*.py"`: 273 tests, 8 skipped (3 new in `test_tui.py`: divergence/reason-line rendering, `qc_tui_shots` on the fixture).
- `python tools/qc_accept.py`: 10/10, including `verify-receipt: committed lfm3-cuda`.
- `git ls-files docs/results/quant-check/tui`: PNGs only, no SVG.

**Open issues**
- The python suite failed once inside `qc_accept.py` because a commit landed mid-run (`engine provenance differs ... llamaCommit`: a fake-binary test reads this repo's HEAD); clean re-run passes. Do not commit while the suite runs.

## Phase 8 summary (TUI)

Review after the fix round: `runs/accept/tui-review.md`, **VERDICT: PASS**; its doc notes (old screenshot sizes, test count in `validation.md`) are fixed.

**What works**
- `run` streams typed events (`quantcheck-events/1`, `<out>/events.jsonl`, cancellable); `--backends cuda,cpu` runs the full check per backend and writes `devices.json`; `quantcheck.replay` validates and replays a recorded run without a GPU.
- `python -m quantcheck tui`: live (same arguments and exit code as `run`) or `--replay`; grid, token strip, verdict bar, drill-downs into flips, outcome regressions and devices, export of report + receipt, `--headless --exit-on-done` for CI; without Textual or a TTY it exits 2.
- Committed evidence: demo replay `tui/run-lfm3` (1.88 MB), live CUDA+CPU run `tui/live-lfm3` (both receipts verify, 15 hashes each), 4 PNG screenshots from `tools/qc_tui_shots.py` (README embeds `tui-grid.png`), `lfm3-cuda/` regenerated with the current `qc_logits.exe` (`verify-receipt` OK).
- Checks: 273 Python tests (8 real-binary skipped; `test_events.py` 31, `test_tui.py` 34), 25 vitest tests + viewer build, `tools/qc_accept.py` 10/10.

**Headline numbers** (LFM3-1.7B, BF16 reference, 16 prompts × 64 positions, k 32, above the measured noise floor)
- Live CUDA+CPU run (json-extract + tool-calls): **PASS, smallest quant passing on both backends Q8_0**, exit 0 (CUDA alone Q5_K_M; CPU Q5_K_M fails on the `person-08` JSON regression). KLD CUDA / CPU: Q8_0 0.001316 / 0.001628, Q5_K_M 0.015419 / 0.015912, Q4_K_M 0.035083 / 0.034463, Q3_K_M 0.112552 / 0.115235, QAD-Q4_0 0.079854 / 0.079951. 12,924 events in 1029 s (CPU 864 s).
- `lfm3-cuda` (5 quants, 3 presets, CUDA): KLD 0.001316 / 0.010639 / 0.015419 / 0.035083 / 0.112552, top-1 1010 / 1000 / 983 / 964 / 908 of 1024, **PASS Q5_K_M** (1,258,663,200 B).
- Demo replay (`--steps 14`, 224 positions per quant and backend): PASS Q8_0 on both backends, BF16 reference tokens CPU vs CUDA 224/224, headless replay 0.7 s.

**Known gaps**
- Noise floor is BF16-only, so most CUDA-vs-CPU quant top-1 disagreements show as "above floor" on the devices screen; a per-quant device floor needs its own measurement.
- CPU Q4_K_M breaks the tool-call format in `email-02`/`email-03` where CUDA passes; not investigated.
- gen-mode streaming is per prompt (refpack and outcome progress move per prompt/case); `events.jsonl` is a progress log, not in the receipt.
- Only the Textual headless pilot and the no-TTY path were run; no interactive Windows Terminal session.
- The demo replay is a reduced scope (Q5_K_M fails `max_kld` there); the full events (6.9 MB) stay in `runs/`. Exporting a replay needs the run directory and the hashed files.

