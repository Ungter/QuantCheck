# Certified greedy decoding · prototype experiment report

Measurements behind `proposal-04-certhead.md`. Scope: **empirical** —
single-thread CPU, batch 1; paired sweep means in ms per generated token.
The measurements here are not a guarantee; the machine-checked part is the
row-bound arithmetic and FMA reference model in `proof/math/` (AnTT) plus the
selection layer in `proof/certhead/` (Rattle) — see `docs/rattle-proof-status.md`
for what is proved and the model links that remain open.

## What ran

| | |
|---|---|
| Machine | Intel Core i7-13700K, WSL2 Ubuntu 24.04, logical CPU 2 |
| Compiler | g++ 13.3.0 `-std=c++20 -O3 -mavx2 -mfma -mf16c -ffp-contract=off -Wall -Wextra -fPIC -shared` |
| Runtime | Python 3.12.3, torch 2.8.0+cpu, transformers 4.57.6, numpy 2.3.5 |

Three public models at pinned revisions (see `MODELS` in `experiments/certhead.py`):

| Model | Revision | Head shape | Positions |
|---|---|---|---|
| EleutherAI/pythia-14m | `cf967c0a` | 50304 × 128 | 16 prompts × 24 steps |
| HuggingFaceTB/SmolLM2-135M | `93efa2f0` | 49152 × 576 | 16 prompts × 24 steps |
| Qwen/Qwen2.5-0.5B | `060db649` | 151936 × 896 | 16 prompts × 8 steps |

**Method.** `experiments/certhead.cpp` builds, per model, a packed copy of the
output projection (FP16 for Pythia, BF16 for SmolLM2/Qwen — packing exactness
is checked at load) plus an INT8 proxy row copy with per-row scale and residual
norms. The reference is that file's own packed FP32 FMA reduction, not
`torch.matmul`. At every generated position the harness:

1. decodes one step with the transformer body (torch, fp32, one thread) and
   takes the last hidden vector;
2. scores all rows with the INT8 proxy plus a certified upper bound (row and
   activation residual norms, FP32 reduction-error gamma, guard terms);
3. rescores the proxy winner with the reference scorer, keeps every row whose
   upper bound is **≥** that score (ties included), rescores survivors,
   lowest token ID wins; if more than ⅛ of the vocabulary survives it runs
   the dense scorer instead.

Baseline tokens come from the reference dense scorer. `torch_mv_disagreements`
counts positions where `torch.mv(head, h).argmax()` differed from the packed
reference — 0 on all three models.

## Results — INT8 proxy (`w8`)

| Model | Proxy seed wrong | Decision errors | Row bound checks | Worst bound use | Survivors p50/p95/max | Mean survivors | Fallbacks |
|---|---:|---:|---:|---:|---|---:|---:|
| Pythia-14M | 5/384 | 0/384 | 19,316,736 | 43.5% | 1 / 3 / 4 | 1.27 | 0 |
| SmolLM2-135M | 10/384 | 0/384 | 18,874,368 | 19.7% | 1 / 7 / 28 | 2.54 | 0 |
| Qwen2.5-0.5B | 0/128 | 0/128 | 19,447,808 | 16.8% | 1 / 5.65 / 21 | 2.02 | 0 |

"Row bound checks" = positions × vocabulary rows where
`center − radius ≤ reference ≤ center + radius` held. "Worst bound use" = max
over rows of `|reference − center| / radius`.

### Timing (medians of paired sweeps)

| Model | Dense ms/tok | Screened ms/tok | Head speedup | torch.mv ms/tok | Loop dense | Loop screened | Loop gain |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pythia-14M | 0.298 | 0.235 | 1.27× | 1.09 | 2.16 | 1.81 | +18.8% |
| SmolLM2-135M | 3.24 | 1.72 | 1.89× | 4.62 | 27.76 | 25.16 | +10.5% |
| Qwen2.5-0.5B | 14.40 | 7.93 | 1.82× | 18.72 | 82.89 | 75.87 | +9.3% |

Full-loop numbers include prompt processing and the screened path's fallback
check, exclude loading and proxy construction. Raw sweeps:
`experiments/certhead-results.json`.

## The 4-bit body experiment

The certificate covers the head step only: it assumes the body produced the
hidden vector. To measure how fragile that is, every `torch.nn.Linear` in the
body was row-wise quantized and the same prompts replayed with forced
reference tokens:

| Body quantization | Changed decisions / 896 positions | Prompts affected |
|---|---:|---:|
| INT8 body | 30 | 22/48 |
| INT4 body | 362 | 45/48 |

With an INT4 body even the untouched original head answers differently at 362
of 896 positions — the guarantee is about the head step, not the model.

## TypeScript port and web demo

`src/certhead/` ports the contract to TypeScript (same accumulation order, same tie rules —
see `docs/contract.md`). The TS lane step `Math.fround(acc + w*x)` is double-rounded and is
not bit-identical to the C++ FMA oracle: a binary64 sum on a binary32 midpoint can differ
from `fmaf` by one binary32 ulp and flip a tie. On the pythia-14m fixtures it reproduces this
report's harness statistics exactly: 0/384 screened-vs-dense disagreements, 5 seed errors
rescued, mean 1.27 rows rescored (max 4), 0 fallbacks, worst bound use 38.3% on the audited
subset (43.5% over the full 19.3M row checks in the C++ run). The browser demo replays the
same 384 positions, runs the pythia-14m body in TypeScript (384/384 reference tokens
reproduced) and measures its own timings client-side — see `README.md`. The machine-checked
row bound is for the FMA reference (`dense_dot`), not for the TS double-rounded scorer.

## LFM3-1.7B baseline — contract v2 (width 2,048, INT6 proxy, 64 blocks)

The edge target is **LiquidAI/LFM3-1.7B** (`f72dfe953f534820b0cbbbff63b003fd2d43ced5`):
hidden width 2,048, vocabulary 128,000, tied BF16 embedding/output head (bias-free).
Contract v2 (`docs/contract.md` §9) keeps every rule of v1 and changes the width limit to
2,048 (64 blocks of 32), the proxy to INT6 (limit 31; INT8 at 2,048 would overflow the INT32
proxy dot), and the reduction depth bound to D = m + 5 ≤ 69.

Runtime: WSL2 Ubuntu 24.04, i7-13700K (24 threads), torch 2.16.0+cpu, transformers 5.27.1.
Result files: `docs/results/lfm3-replay.json`, `lfm3-bench.json`, `lfm3-int4-replay.json`,
`gguf-screen.json`, `gguf-audit-llama.json`, `gguf-greedy.json`, `gguf-screen-llama.json`,
`gguf-paired-llama.json`, `demo-transcript.md`.

- **Fixtures** (`tools/lfm3_extract.py`): FP32 body, 16 prompts × 24 greedy steps = 384
  positions; the reference token at each step is the argmax of `torch.mv` over the FP32
  head. The tied head is written as BF16 bits (524 MB); vectors, tokens, prompt ids in
  `cache/lfm3/`.
- **C++ oracle replay** (`tools/lfm3_replay.py`, `build/certhead.so`, BF16 head, INT6 proxy,
  width 2,048, v = 128,000): **384 positions, 0 decision mismatches, 0 bound violations,
  4 seed errors rescued, mean 4.31 rows rescored, 0 fallbacks, worst bound use 12.6%**
  (`cache/lfm3/replay.bits6.json`).
- **Simulated INT4 body** (`tools/lfm3_int4_body.py`): the same 16 prompts × 24 steps with
  every body `torch.nn.Linear` weight (153 layers) quantized per-row symmetric to INT4
  (limit 7) and dequantized — the same simulation as the 4-bit body experiment in the
  prototype report. **324/384 greedy tokens differ** from the FP32-body baseline (15/16
  prompts affected), hidden vectors differ by mean relative 1.15 (max 1.71): a changed body
  changes the head's input. Replaying the INT4-body vectors through the C++ oracle (BF16
  head, INT6, width 2,048): 0 mismatches, 0 violations, 4 seed errors rescued, mean 5.84
  rows rescored, 0 fallbacks, worst bound use 11.7% (`docs/results/lfm3-int4-replay.json`).
  A simulation, not a packed INT4 kernel.
- **Head-step timing** (`tools/lfm3_bench.py`, C++ oracle, same process, 96 positions × 3
  alternating rounds, audit off): dense BF16 scan **30.0 ms/position**, INT6 screen
  **16.2 ms/position — 1.86×** on this x86-64 box (mean 2.98 rows rescored of 128,000).
  Head step only, not end-to-end, single-threaded (the 24 threads belong to the extraction),
  unpacked head data (BF16 head 524 MB, INT6 codes as int8 262 MB — not the packed 196.6 MB
  INT6 form), no body, no cache, no tokenizer.
- **Proofs at v2**: AnTT `proof/math` re-checked cold at width ≤ 2,048 and D ≤ 69 — 294
  declarations admitted, 0 rejected (norm domination for 2,048 entries, `sqsum ≤ 2^51`,
  `acc ≤ 2^53`, `normVal ≤ 2^31`, `row_boundD69` with tail 2^-80, `upper_ge` for the
  rounded-up upper); Rattle `proxy_dot6`
  (INT6×INT16, `d ≤ 2048`, max partial sum 1,040,123,904 < 2^31) proven and tested.
- **GGUF Q6_K head** (`tools/gguf_q6k.py`, `tools/gguf_screen.py`, `tools/gguf_red_test.py`,
  roadmap step 6): the official `LFM3-1.7B-Q4_K_M.gguf` (`cd0c74c575b5c416f3011b5b4c298077f26ca8c2`)
  has `token_embd.weight` = Q6_K, 128,000 × 2,048, 8 blocks of 256 per row, 210 B/block
  (215.0 MB), no `output.weight` (tied). The head is dequantized by a NumPy port of
  llama.cpp's `dequantize_row_q6_K` (`tools/gguf_q6k.py`, pinned checkout
  `e922afc6eaafefa3aafe1ef5a806643171b46841`).
  Reference scores are a **NumPy emulation** of the pinned kernel's `quantize_row_q8_K_ref`
  + `ggml_vec_dot_q6_K_q8_K_generic`; a native cross-check against `libggml-cpu.so` on 8
  vectors agrees on the argmax (8/8) and differs by at most 1.9e-6 per score. The
  certificate is computed on the **Q8_K-reconstructed input** x̂ = d·[b]·qs — the vector the
  kernel actually multiplies by the dequantized weights. A radius built from the original
  x's norms does not cover the kernel score: a crafted valid x (one 1.0 per 256-block, tiny
  values elsewhere) leaves the dense ID outside its own certified interval and makes the
  screen return the wrong ID without a fallback — `tools/gguf_red_test.py` (preserved red
  test) shows 10 x-based violations and 7/8 crafted columns picking wrong, while the x̂-based
  certificate has 0 violations and 8/8 pick the dense ID. The survivor set is scanned in
  ascending ID order (shared `survivors` helper) so ties go to the lowest ID —
  `tools/gguf_tie_test.py` keeps the tied-rows regression (scores [31, 31], dense 0, pick 0).
  On the 384 saved vectors the x̂-based
  contract v2 screen has **0 bound violations, 0 decision mismatches** (7 seed errors rescued,
  mean 4.33 rows in the simulated shortlist, 0 fallbacks, worst bound use 13.5%, max
  ‖x − x̂‖ = 2.29; `cache/gguf/screen.json`) — the scores are precomputed, so "rows rescored"
  is a simulated shortlist, not actual work. Stock llama.cpp greedy decoding of the same 16
  prompts (`tools/llama_greedy.cpp`, `tools/gguf_reference.py`, pinned checkout `e922afc6`)
  gives the Q4_K_M token IDs in `cache/gguf/greedy.json`: prompt tokenization is identical
  to the HF tokenizer on all 16 prompts; the Q4_K_M body's greedy tokens differ from the
  HF FP32-body/BF16-head tokens at 261/384 positions (different body, different trajectory —
  not a screening error). The row bound proved in `proof/math` is for the contract FP32
  reference scorer; the Q6_K/Q8_K kernel bounds (Q8_K activation quantization, Q6_K
  dequantization, block scales, native accumulation) are measured here, not proved.
- **llama.cpp integration** (`tools/llama_patch/`, `tools/apply_llama_patch.py`,
  `tools/gguf_screen_llama.py`): the pinned llama.cpp checkout (`e922afc6`) patched so that
  with `CERTHEAD_SCREEN=1` (exact value `1`) the LFM3 graph replaces the tied-head matmul
  (`build_lora_mm(model.output, cur)`) with a `ggml_custom_4d` op — only for a contiguous
  host Q6_K head and F32 hidden state, with no active LoRA, weight/input scale or Hadamard
  rotation (otherwise the stock matmul runs), and with a greedy-only sampler guard in
  `llama_sampler_sample`. One immutable screening state per (head, data pointer, shape,
  sampled hash), created once and kept alive. INT6 proxy and norms built once from the
  unchanged Q6_K tensor, certificate on the Q8_K-reconstructed input, seed and survivors
  rescored with llama.cpp's own `ggml_vec_dot_q6_K_q8_K` (the seed's score is reused),
  full-scan fallback at v/8 and for non-finite inputs, logits row = the chosen token's
  kernel score with −inf elsewhere. Stock llama.cpp (env unset) is unchanged. Same GGUF,
  16 prompts × 24 steps: **384/384 tokens identical**, every prompt's step-0 logits row has
  one finite entry whose score equals the dense run's logit. With `CERTHEAD_AUDIT=1` the
  patched build checks the interval against the kernel score of every row per decoded token
  and compares the pick with the dense argmax (`tools/gguf_audit_llama.py`, 4 prompts × 24
  steps = 96 decoded positions): **0 violations, 0 pick mismatches**, worst bound use 12.0%,
  mean 3.34 survivors, 0 fallbacks, 1 seed change. `tools/llama_patch/test_screen_op.cpp`
  keeps the op regression cases (dense fallback with a nonzero seed, survivor-path tie,
  per-model state slots). Paired trials
  (`tools/gguf_paired_llama.py`, 4 prompts × 24 steps = 96 positions per run, 3 alternating
  rounds): tokens identical in 3/3 rounds; per-round tokens/s gains **+12.6%, −6.8%, +4.6%
  (median +4.6%, ratio of medians +1.7%)** — noisy on a shared host, not a robust ≥5% claim;
  peak RSS (VmHWM, max sampled, KiB) **1.944 GB dense vs 2.204 GB screened** (the screening
  state: INT6 codes as int8 262 MB + norms). Energy is not measured (no meter in WSL;
  `tools/energy.py` adds opt-in RAPL CPU-package sampling to `tools/gguf_paired_llama.py`
  and fails clearly when no meter is exposed).
  Demo transcript (`tools/gguf_demo.py` → `docs/results/demo-transcript.md`): 3 prompts × 24
  steps, stock and screened llama.cpp print the same text from the same file.
  **Packed, multi-threaded op (current patch).** The figures above are from the earlier
  serial op with unpacked INT6 codes. The current `certhead-screen.cpp` packs the proxy
  (`certhead-int6.h`, 196.6 MB) and runs prep → scan → select → rescore → final as ggml
  graph nodes spread across the CPU workers. Its kernel-rounding term uses the
  offset-including row norm `‖m‖`, `m_i = |d·sc_i|·(u_i+32)`, because the pinned AVX2
  `ggml_vec_dot_q6_K_q8_K` rounds per lane relative to that magnitude
  (`docs/rattle-proof-status.md`, roadmap step 6). Verified with
  `tools/verify_packed_cpu.sh` on a fresh pinned clone, 8 threads, LFM3 4 prompts × 24 steps:
  tokens identical (96/96), audit 0 violations, 0 pick mismatches, worst bound use 12.0%,
  mean 3.34 survivors, 0 fallbacks (`docs/results/gguf-packed-{screen,audit}-llama.json`).
  Paired, 4 alternating rounds: tokens identical 4/4, per-round gains +7.5%, +7.3%,
  −15.2%, −1.6% (ratio of medians 1.003), peak RSS 1.883 → 2.060 GB
  (`docs/results/gguf-packed-paired-llama.json`). **No speedup claim.** The timings are
  whole-process (model load from `/mnt/g` included). Decode only (`llama-bench -p 0 -n 64
  -r 5`, the same patched build, GGUF copied to ext4, screening confirmed by audit lines):
  stock 36.0 ± 0.5 vs screened 35.6 ± 1.4 tok/s at 4 threads, 46.0 ± 1.0 vs 46.9 ± 0.5 at
  8 threads. That is within noise: the Q6_K head is about a fifth of the bytes read per
  token. The packed proxy also reads only
  about 9% fewer head bytes than the Q6_K head itself (196.6 vs 215.0 MB), so a large
  native-GGUF head gain is not expected; the byte savings are on BF16/F16 heads
  (524.3 → 196.6 MB).

## Roadmap additions (not new measurements)

- **Step 4 bridge** (`proof/math/src/Select.antt`): `argmax_over_keep` proves
  that the lowest-ID argmax over the kept rows (`upper_i >= seed_score`, ties
  kept) is the dense lowest-ID argmax whenever `z_i <= upper_i`; `key_argmax`
  uses reflection only over the finite score list, and `placeholder_argmax`
  proves the runner's non-survivor placeholder vector preserves the winner.
  Instantiating the finite-list runtime IEEE key remains an open model link.
- **Step 5 runner** (`proof/certhead/runner/`): a standalone Rattle process
  keeps one packed head resident and answers dense/screen frames over
  stdin/stdout (`certhead_runner_app`). It recomputes/checks scale, codes and
  sequential norms at load and validates both input domains; its I/O and
  arithmetic are unproved. Synthetic non-fallback/fallback/corruption/truncation
  tests (`tools/test_runner.py`) pass. It has not yet been run on the full
  LFM3-1.7B head.
- **Step 6 Q6_K composition** (`proof/math/src/Q6.antt`): the 8-lane generic
  accumulation tree is bounded at `γ_69` (`kernelTree_bound`, depth `nb+9`), and
  `kernel_exact_bound` gives a conditional link to the contract's
  `dot w32 xhat32` via two Cauchy–Schwarz steps. Still open: constructing
  `term` from block decoding, proving `exact t = dot wk q8` and
  `dot w32a q8 = dot w32 xk2`, instantiating the norm inequalities, and
  combining this error with `γ_69` into the implemented radius (the tree bound
  alone can spend the whole rounding budget). Q8_K quantization and native
  dispatch are not refined.
- **Energy**: `tools/energy.py` deduplicates RAPL package aliases and samples
  periodically during each run to handle wraps; `tools/gguf_paired_llama.py
  --energy-meter rapl` records joules and J/token per run. No meter is available
  in WSL, so no energy result is claimed.
- **LFM3-Omni-2B**: `tools/lfm3_omni_extract.py` extracts the same fixtures from
  the tied 128000×2048 BF16 text head of `LiquidAI/LFM3-Omni-2B` (pinned
  `481be81f`) during greedy text generation, using actual EOS sequence lengths
  and storing per-prompt offsets; `tools/lfm3_replay.py` validates lengths,
  fails on screened disagreement, and reports a raw-only dense-head comparison
  by modality (it does not apply Omni's special-id suppression). It has not
  been run here (needs the ~5 GB model plus audio/image assets); the
  audio/vision encoders and speech output are outside the certificate.

## What is not claimed

- Not lossless INT8 compression of the whole model: the body and its cache are
  untouched, and body changes can change the head's input.
- No proof yet that the **running** kernel computes valid bounds. The row-bound
  arithmetic and the FMA reference-reduction model are machine-checked in AnTT
  (`proof/math/`: tree error at γ(m+5), fp64 norms, centre rounding, fp64 radius
  chain, `refTree`, `row_certified`) and the selection layer is proved in Rattle
  (`proof/certhead/`). `row_certified` is conditional on the model links listed in
  `docs/rattle-proof-status.md` (rounded fp64 literals vs the exact-rational model,
  the runtime γ rounding, and the comparison-preserving float bridge to the i64
  pick). It models the C++ FMA reference, not the TS double-rounded scorer (see
  `docs/contract.md` §2). The refinement link from the running
  quantization/norm/radius code to that model is the remaining step.
- 896 positions, one machine, three small models, batch 1, CPU only. No GPU,
  batch, or training claims.
- The LFM3-1.7B baseline runs an **FP32 body** with the tied BF16 head, not the packed INT4
  body; its 384-position replay is a measurement, not a proof. The standalone GGUF screen is a
  NumPy emulation of llama.cpp's Q6_K×Q8_K functions on those saved vectors; the llama.cpp
  integration is a patch on the pinned checkout (`tools/llama_patch/`), not upstream. The
  kernel bounds (Q8_K quantization, Q6_K dequantization, block scales, native accumulation)
  are measured, not proved. The paired timing gains are noisy on a shared host (3 rounds,
  one sign change) and are not a robust edge-device claim; no energy claims.

## Reproduction

Linux/WSL x86-64 with AVX2/FMA/F16C, g++, Python 3.12:

```sh
g++ -std=c++20 -O3 -mavx2 -mfma -mf16c -ffp-contract=off -Wall -Wextra -fPIC -shared \
    experiments/certhead.cpp -o build/certhead.so

# local fixtures only, no model download
python experiments/certhead.py --lib build/certhead.so --cache cache --test-only

# default set: Pythia-14M and SmolLM2-135M (downloads pinned revisions)
python experiments/certhead.py --lib build/certhead.so --cache cache --download

# add Qwen2.5-0.5B
python experiments/certhead.py --lib build/certhead.so --cache cache --download \
    --model Qwen/Qwen2.5-0.5B
```

Run Python without `-O` — validation uses assertions. Tuning flags:
`--steps`, `--rounds`, `--live`, `--skip-body`. Each run prints one JSON line
per model.
