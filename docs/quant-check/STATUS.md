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
