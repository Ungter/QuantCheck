# Quant check · Does this GGUF still behave like the original on *my* workload?

**Draft proposal 05 (working title) · Fireworks Buildathon · Indie track · prior-art scan 2026-12-19**

**Pitch:** Teams that ship a local model pick a GGUF quant from public benchmarks run on generic text and one GPU. Quant check runs *their* prompts, tool schemas and output checks on *their* target devices, compares every quant against a reference pack from the original weights, and says where the model stops behaving like the original. It separates near-tie wobbles from confident flips and changed outcomes, and writes a receipt anyone can re-run. It is measured evidence, not a proof.

## Who it is for

- Developers bundling a quantized model in a product (desktop or mobile app, local agent, CI pipeline) who must choose a quant and re-check it after llama.cpp or quant updates.
- Teams with private prompts they cannot send to a public benchmark site.
- **Not:** someone choosing a quant for general chat. QuantDiff (below) already answers that well.

## What it measures

1. **Reference pack (run once, anywhere):** the original weights (BF16, or Q8_0 for very large models) decode the user's prompts greedily. Store the tokens, top-k log-probabilities, log-sum-exp and the top-1 margin per position, plus hashes of the weights, prompts and engine build.
2. **Same context, next token (teacher-forced, prompt-processing speed):** each quant reads the reference tokens in one batched pass per sequence. Report top-1 agreement, KL divergence, and each flip classified by the reference margin: *near-tie* (harmless) or *confident* (behaviour change).
3. **Free generation and outcomes:** first divergence position, and whether the outcome changed: exact answer, JSON schema validity, tool name and arguments (AST match), regex, or the user's unit tests.
4. **Backend as a variable:** the same quant on CPU, Vulkan, Metal or CUDA. First measure the noise floor (reference vs reference across thread counts and backends).

**Output:** a fidelity curve per quant, the smallest quant that meets the user's thresholds, flagged examples, a JSON/HTML report, a receipt, and a non-zero exit code for CI when thresholds fail.

## Prior art (scanned 2026-12-19)

| Tool | What it does | Gap left |
|---|---|---|
| llama.cpp `llama-perplexity --kl-divergence` | KLD, same-top-token %, Δp of a quant vs base logits on a fixed text file | No generation, outcome checks, flip classes or report |
| [QuantDiff](https://quantdiff.com/methodology) | 94 quants of 19 models (LFM3-1.7B included): KLD vs BF16 at 25,500 fixed positions, BFCL-style tool calls, lm-eval subsets with CIs, llama-bench speed, hashes and raw logs | **Closest competitor.** Fixed public test sets, KLD on one CUDA rig; you can't bring your own prompts, checks or devices |
| [LocalBench](https://localbench.substack.com/p/gguf-benchmark-methodology), Unsloth quant docs | KLD vs BF16, Top-1, Unsloth's Divergence-300@32 | Vendor- or site-run, generic text |
| HF Spaces (e.g. abidlabs quant compare) | Side-by-side answers to preset prompts | No metrics |
| [Kimi Vendor Verifier](https://github.com/MoonshotAI/Kimi-Vendor-Verifier) | Benchmark suites and API conformance for Kimi providers (Fireworks is in the K3 table) | One model family, provider-level |
| [OpenRouter Exacto](https://openrouter.ai/blog/announcements/provider-variance-introducing-exacto/) | Routes to providers with lower tool-call error | Provider-level, not user-run |
| Research | [Accuracy is Not All You Need](https://arxiv.org/abs/2407.09141) (flips and KLD correlate); [auditing model substitution](https://arxiv.org/abs/2504.04715); [rank-based uniformity test](https://arxiv.org/abs/2506.06975); [TOPLOC](https://arxiv.org/abs/2501.16007) | Methods, not a workload tool |

**Our gap:** the user's own workload and devices, run locally, with flip classes, outcome checks and a CI gate. The novelty is mostly integration and UX, not new science, so demand must be validated (see Risks).

## Reused from CertHead

- `tools/llama_greedy.cpp`, `tools/llama_greedy_check.py`: paired runs and fail-closed validation (prompt IDs, step counts, thread and build checks).
- `tools/gguf_paired_llama.py`: alternating rounds, peak RSS, opt-in RAPL energy.
- Margin and flip analysis (the 382/384 Q6_K vs BF16 head measurement).
- Receipts: pinned build hashes and provenance fields in `docs/results/*.json`.
- `web-viewer/src/components/GgufDemo.tsx`, `web-viewer/src/lib/gguf.ts`: an evidence viewer that recomputes every number from raw result files.
- CertHead itself becomes an optional "certified head" mode. Rattle is not needed.

## MVP (buildathon scope)

- **Model:** LFM3-1.7B, BF16 reference vs Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q3_K_M. CPU first; Vulkan if a native Linux GPU machine is available.
- **Workloads:** three presets (short-answer QA, JSON extraction with a schema, tool calls) plus a user prompt file.
- **Deliverables:** a CLI (`run`, `report`), the reference-pack format, a JSON/HTML report with receipt, a CI exit code, and the web viewer.

## Roadmap

1. **Reference pack:** BF16 greedy outputs with top-k log-probs, log-sum-exp and margins; hashed.
2. **Teacher-forced scorer:** per-position logits for each quant; top-1 agreement, KLD, flip classes.
3. **Free generation and outcome checks.**
4. **Report, receipt and CI exit code.**
5. **Viewer.**
6. **Validate the tool itself:** reference vs reference gives 0 flips; measure the noise floor across threads and backends; planted degradations are caught; our KLD matches `llama-perplexity` on the same text.

**Success:** our KLD matches `llama-perplexity` on the same text; the quants rank in the expected order; every planted degradation is flagged; 200 prompts per quant finish in minutes on a laptop.

## Risks

- **Differentiation:** QuantDiff answers the generic question, so the demo must show what it can't: the user's own prompts and checks, their device and backend, flip classes, and a CI gate failing on a real regression.
- **Reference cost for large models:** use Q8_0 references or shared reference packs.
- **Storage:** full distributions at 128k+ vocab are large; store top-k plus log-sum-exp and report KLD as a bounded approximation.
- **Noise:** thread count and backend change rounding; report flips above the measured noise floor only.
