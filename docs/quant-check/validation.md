# Validate the tool itself (roadmap 6, phase 5a)

Measured on this machine: RTX 3080 Ti, driver 621.40, CUDA 12.8, i7-13700K (24 threads),
llama.cpp `e922afc6…`, Windows 11. One command produces the numbers:
`python tools/qc_validate.py` (~12 min) → `docs/results/quant-check/validation.json`
(provenance: weights sha256, prompts/workload sha256, llama.cpp commit + build flags,
backend, threads, GPU, driver). LFM3-1.7B, `tools/lfm3_prompts.json` (16 prompts ×
64 steps = 1024 positions), k=32, CUDA threads 8 unless stated.

## 1. Reference vs reference: 0 flips, KLD 0

The reference pack now stores logits from a teacher-forced (`force`) pass over the
BF16 greedy tokens — the same decode path every quant is scored with
(`workload.referenceLogits = "force"`). BF16 scored against its own pack with the
same backend and threads: **0/1024 flips, mean KLD 0.0, max KLD 0.0, top-1
1024/1024**. Phase 2's pack stored incremental `gen` logits, which is why BF16 vs
its own pack then showed 4/1024 flips (mean KLD 4.9e-5) — that is the gen-vs-force
floor below, not a quant effect. Quant numbers shift in the 4th decimal with the
force-derived reference (Q4_K_M chat-off KLD 0.035064 → 0.035083).

## 2. Noise floor

| configuration (BF16 vs BF16) | mean KLD | max KLD | flips | confident | max flip margin (nats) |
|---|---|---|---|---|---|
| CUDA t8 (base, ref vs ref) | 0 | 0 | 0 | 0 | 0 |
| CPU t4, t8, t16, t24 (vs CUDA pack) | 4.37e-5 | 0.00358 | 3 | 0 | 0.01528 |
| gen (incremental) vs force (batched), CUDA t8 | 5.06e-5 | 0.01556 | 4 | 0 | 0.01528 |

- Floor: `kldMeanMax 5.06e-5`, `kldMaxMax 0.01556`, `flipMaxMargin 0.01528` nats,
  `confidentFlipRateMax 0`. Every noise flip is a near-tie (largest margin 0.0153
  nats, 45× below the ln 2 threshold).
- CPU thread count made no difference at all on this model (all four identical);
  CPU vs CUDA and gen vs force dominate. The floor is measured per machine/build —
  re-measure after an engine or driver update (`python -m quantcheck noise`).
- Wiring: `quantcheck noise` writes `quantcheck-noise/1`; `run --noise-floor PATH`
  and `report --noise-floor PATH` report `flipsAboveFloor`,
  `confidentFlipRateAboveFloor`, `kldMeanAboveFloor`, set the effective margin
  threshold to `max(margin_threshold, floor.flipMaxMargin)`, and gate the KLD and
  flip-rate thresholds on the above-floor values (`kld_above_floor`,
  `confident_flip_rate_above_floor`). Flagged confident flips are limited to
  margins above the floor. The receipt records the floor file sha256, model sha256
  and floor values; `verify-receipt` re-hashes the file and rejects a floor
  measured on a different model.

## 3. Planted degradations (thresholds fail, CLI exit code 1)

| case | planted | exit | flagged by | KLD | confident flips | outcome regressions |
|---|---|---|---|---|---|---|
| q2k | Q2_K made from BF16 with `llama-quantize` (750,160,096 B) | 1 | kld_above_floor, confident_flip_rate_above_floor, 3× outcome_regressions | 0.5428 | 179/1024 (0.175) | QA 53/61, JSON 53/53, tools 15/55 |
| q8-perturbed | Q8_0 copy, `blk.16.ffn_down.weight` int8 signs flipped (written with gguf-py) | 1 | same three | 0.3160 | 99/1024 (0.0967) | QA 31/61, JSON 16/53, tools 43/55 |
| wrong-template | Q8_0 copy with a wrong `chat_template` (no `<think>` prefill, no `<tools>` block) | 1 | `chat_template_mismatch` (`ec8ad4a7…` vs reference `f45005c5…`) | 0.00095 | 0 | 3 / 0 / 0 |
| wrong-model | reference pack built from Q3_K_M, Q8_0 scored against it | 1 | kld, confident_flip_rate | 0.1087 | 29/1024 (0.0283) | QA 2 / 0 / 0 |

The wrong-template case is invisible to fidelity and outcomes by construction: the
pipeline renders prompts with the reference model's template and the quant only
tokenizes that text, so its own template never affects a number. It is caught by
the new `require_template_match = true` gate (set in `quantcheck.toml`), which
compares each quant GGUF's `tokenizer.chat_template` sha256 with the reference's
and fails the quant on a mismatch.

## 4. KLD agreement with llama-perplexity

Fixed text `workloads/kl-text.txt` (6,022 B, sha256 `c6349e6c…`), `-c 512 -b 512`,
CUDA t8. Base log-probs from `llama-perplexity --kl-divergence-base` on BF16, then
`--kl-divergence` for Q4_K_M and Q8_0: 2 chunks, 510 scored positions. Ours: force
prompts built from the same tokens (`prompt = chunk[0..256]`, `reference =
chunk[257..511]`, 255 positions per chunk).

| quant | llama-perplexity mean KLD | same-top % | ours k=32 KLD | ours k=512 KLD | ours same-top % |
|---|---|---|---|---|---|
| Q4_K_M | 0.063116 | 84.902 | 0.047941 | 0.060872 | 84.902 |
| Q8_0 | 0.001171 | 97.451 | 0.000920 | 0.001132 | 97.451 |

Same-top-token % matches to 0.01 pp (both compare the full-vocab argmax with the
reference argmax). Mean KLD agrees at k=512: Q4_K_M −0.00224 (−3.6 %), Q8_0
−3.9e-5 (−3.3 %); ordering Q8_0 < Q4_K_M holds on both. Gap explanation:

- **Top-k bound.** Ours is a coarsened lower bound from the stored top-k; at k=32
  it is 24 % below the full-vocab KLD on Q4_K_M (21 % on Q8_0). k=512 closes most
  of it; the residual is the within-tail divergence.
- **Base cut.** llama-perplexity sums only base tokens with `log p_base > -16`
  (p_base > 1.1e-7); our top-k has no such cut.
- **Precision and batch shape.** llama-perplexity stores base log-probs as uint16
  and decodes a 512-token chunk with logits requested from position 256; our force
  pass decodes 511 tokens in one batch and keeps float64 top-k log-probs, so
  rounding differs at the 1e-4 level.

## 5. Speed: 200 prompts per quant

`workloads/speed-200.json` (200 prompts, sha256 `d9fe6263…`), 32 steps each
(6,400 positions), k=32, threads 8, wall time includes model load. Refpack
(gen + force) 60 s once.

| quant | CUDA (ngl 99) | CPU (ngl 0) |
|---|---|---|
| Q8_0 | 10.3 s | 51.2 s |
| Q4_K_M | 9.2 s | 36.5 s |
| Q3_K_M | 9.1 s | 32.8 s |

Against the proposal's "200 prompts per quant in minutes on a laptop": ~10 s per
quant on the GPU and 0.5–0.9 min on 8 threads of a desktop CPU; a slower laptop
CPU scales roughly linearly with per-token cost (still minutes). Free-generation
outcomes are not part of this timing (169 cases take ~25 s per model on CUDA,
phase 3).

## Reproduce

```
python tools/qc_validate.py                  # all five steps
python tools/qc_validate.py --only planted   # one step, other steps reused from validation.json
python -m quantcheck noise --model <BF16.gguf> --out runs/quant-check/noise.json
```

Tests: `python -m unittest discover -s test -p "test_*.py"` — 273 tests (207 at phase 5a), 8 skipped
(real-binary checks). `test/test_validation.py` (17) covers the validation logic
with `test/fake_qc_logits.py` and its new `FAKE_QC_ENV_NOISE` (thread/backend
jitter) and `FAKE_QC_GEN_NOISE` (gen-vs-force jitter) knobs, so the suite runs
without a GPU.

## Measurement notes

### Tighter KLD lower bound

`metrics.position_kld` coarsens both distributions to the matched top-k tokens
plus one tail bucket, which is a lower bound on KLD(ref || quant). The worst
flips are exactly the positions where the reference token is missing from the
quant's top-k, and the old bound pushed that token into the tail bucket. The
quant already stores `ref_logprob`, its exact log-probability of the reference
token. When that token is in the reference top-k but not the quant's, the
matched set now includes it with `q = exp(ref_logprob)`. The contribution is
computed as `p * (log p - ref_logprob)` to stay finite even when the exponential
underflows; only the remaining bucket mass needs the exponential. This is a finer
partition of the same two distributions, so the value can only rise, never
exceeds the exact KLD, and equals it when `k == vocab` (property-tested on
random full distributions with a fixed seed). `position_kld(..., ref_logprob,
ref_token)` keeps the old signature working when the new arguments are omitted.

## Open issues

- The template gate compares the GGUF `tokenizer.chat_template` only; `run` always
  renders with the reference template, so a quant's own template is otherwise never
  used. If rendering ever switches to the quant's template, keep the gate.
- The noise floor is measured on one machine and one llama.cpp build; CPU thread
  count had no effect here, but that is a property of the kernels, not a guarantee.
- KLD agreement was checked on one 510-position text; the k=32 lower bound is
  ~24 % below full-vocab KLD for Q4_K_M and ~21 % for Q8_0 on it.
- Speed covers teacher-forced scoring only; free generation is timed per preset in
  phase 3 runs.
- `docs/results/quant-check/lfm3-cuda/` was regenerated with the force-derived
  reference logits, the template gate and this noise floor; `fidelity-lfm3.json`
  (phase 2) still uses gen logits.
