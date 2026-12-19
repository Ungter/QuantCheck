# Quant check CLI (phase 4, noise floor + template gate in phase 5a)

`python -m quantcheck` runs the whole check and gates CI. Everything fails
closed: a missing model, a corrupted reference pack, a bad config or a failing
binary prints one line on stderr and exits 2.

## Exit codes

| code | meaning |
|---|---|
| 0 | pass: report written and at least one quant meets every threshold (or a non-gating command succeeded) |
| 1 | thresholds failed: no quant meets every threshold (`report`), or a receipt hash does not match (`verify-receipt`) |
| 2 | usage or validation error (bad flags, missing file, corrupted refpack, bad config, engine failure) |

`run` exits 1 only when it is given thresholds (`--config` or `--max-*`), in
which case it also writes the report and returns the report's verdict.

## Subcommands

### `refpack` — build a reference pack

```
python -m quantcheck refpack --model <BF16.gguf> --prompts tools/lfm3_prompts.json \
    --out runs/refpack [--k 32] [--steps 64] [--chat] [--backend cpu|cuda] [--threads 8]
```

Writes `manifest.json` (weights sha256, prompts hash, llama.cpp commit and build
flags, backend, threads, GPU, driver, data sha256), `data.npz`, and the raw
`prompts.gen.json` / `gen.jsonl`. The stored reference logits come from a second,
teacher-forced (`force`) pass over the greedy tokens (`workload.referenceLogits =
"force"`, raw `prompts.force.json` / `force.jsonl`), so the reference scored
against itself is exactly 0 flips and KLD 0.

### `run` — reference pack + scoring + outcomes

```
python -m quantcheck run --models docs/results/quant-check/models.json \
    --quants Q8_0,Q6_K,Q5_K_M,Q4_K_M,Q3_K_M --prompts tools/lfm3_prompts.json \
    --workloads workloads/qa-exact.jsonl workloads/json-extract.jsonl workloads/tool-calls.jsonl \
    --backend cuda --threads 8 --out runs/quant-check/lfm3-cuda [--k 32] [--steps 64] [--gen-k 8]
```

- `--models` is a manifest with a `quants` map (BF16 = reference); `--quant NAME=PATH`
  (repeatable) plus `--reference PATH` works without a manifest. A missing model
  is exit 2.
- `--backend cpu` = `QC_NGL=0`, `--backend cuda` = `QC_NGL=99` (default cpu).
- Step 1 builds the BF16 reference pack from `--prompts`; step 2 scores every
  quant teacher-forced (top-1 agreement, KLD lower bound, near-tie vs confident
  flips) and step 3 free-generates every workload preset on the reference and
  every quant and classifies outcomes (unchanged pass/fail, regression,
  improvement) with the first divergence position and the reference margin at
  that position.
- Outputs in `--out`: `refpack/`, `work/` (raw qc_logits output),
  `fidelity.json` (`quantcheck-fidelity/1`), `outcomes.json`
  (`quantcheck-outcomes/1`), `run.json` (exact commands and env of the run).
- `--noise-floor PATH` loads a measured noise floor (`quantcheck noise` output),
  passes it to the report step and records it in `run.json` and the receipt.
  - With `--config` or any `--max-*` flag it also writes `report.json`,
  `report.html` and `receipt.json` into `--out` and exits with the verdict.
  - Each quant's GGUF chat template hash is compared with the reference's and
  stored as `chatTemplate: {sha256, referenceSha256, matches}`.

### `noise` — measure the reference-vs-reference noise floor

```
python -m quantcheck noise --model <BF16.gguf> --prompts tools/lfm3_prompts.json \
  --out runs/quant-check/noise.json [--k 32] [--steps 64] [--chat] \
  [--threads-list 4,8,16,24] [--base-backend cuda] [--base-threads 8] [--no-cuda]
```

Builds a BF16 reference pack with the base configuration, checks that the
reference scored against itself is identical (0 flips, KLD 0; otherwise exit 2),
then scores BF16 against that pack at each CPU thread count, on CUDA, and
compares the incremental (`gen`) logits with the batched (`force`) logits. Writes
`quantcheck-noise/1`: `model`, `workload`, `base`, `engine`, `selfCheck`,
`configs` (one per configuration: mean/max KLD, flips, max flip margin) and
`floor` (`kldMeanMax`, `kldMaxMax`, `flipMaxMargin`, `confidentFlipRateMax`,
`marginThreshold`, `threads`, `backends`).

### `report` — JSON + HTML report, receipt, verdict

```
python -m quantcheck report --run runs/quant-check/lfm3-cuda --config quantcheck.toml \
    --out docs/results/quant-check/lfm3-cuda/report.json \
    --html docs/results/quant-check/lfm3-cuda/report.html \
    --receipt docs/results/quant-check/lfm3-cuda/receipt.json
```

`--run DIR` reads `fidelity.json`, `outcomes.json` and (when present)
`run.json`; `--fidelity PATH --outcomes PATH` reads result files directly (the
phase 2/3 results under `docs/results/quant-check/` work too). The reference
pack named in the fidelity result is re-verified (`data.npz` sha256 against its
manifest) before anything is written: a corrupted pack is exit 2.

`--noise-floor PATH` makes the report gate flips and KLD **above the measured
floor**: per quant it adds `flipsAboveFloor`, `confidentFlipRateAboveFloor` and
`kldMeanAboveFloor` (clamped at 0), the effective margin threshold becomes
`max(margin_threshold, floor.flipMaxMargin)`, the KLD and flip-rate thresholds
are applied to the above-floor values (`kld_above_floor`,
`confident_flip_rate_above_floor`), and flagged confident flips are limited to
margins above the floor. Without the option the raw values are gated as before.

The report contains:

- verdict: pass/fail, the **smallest quant (by GGUF bytes) meeting every
  threshold**, the passing quants and every failing (quant, metric, value,
  threshold);
- thresholds (source + values);
- fidelity per quant: mean KLD (log-scale bar chart inline SVG), top-1
  agreement, confident / near-tie flips and the confident flip rate (second
  inline SVG panel);
- outcomes per preset: unchanged pass, regressions, cases, per-preset
  threshold;
- flagged examples: top confident flips (decoded reference/quant token text,
  reference margin, prompt label, reference continuation) and top outcome
  regressions (reference vs quant text, reason, reference margin at the first
  divergence);
- noise floor: `status: "measured"` with the floor values, source file sha256
    and per-configuration table, or `status: "not measured"`;
- receipt summary (hashes, environment, commands).

The HTML is one self-contained file: inline CSS, inline SVG, no scripts, no
external assets. Text is HTML-escaped.

### `verify-receipt` — re-check every hash

```
python -m quantcheck verify-receipt --receipt docs/results/.../receipt.json [--root .]
```

Re-hashes every model, workload file, reference pack (`manifest.json` and
`data.npz`), binary and the noise floor file (when the receipt records one) in
the receipt, and recomputes each workload's canonical case hash. Exit 0 when everything matches, 1 on a missing file or mismatch
(listed on stdout), 2 when the receipt is unreadable or malformed. Paths in the
receipt are resolved against `--root` (default: current directory), so run it
from the repo root (models in `cache/`, refpack in `runs/`, binary in `build/bin`).

## Thresholds

`quantcheck.toml` (repo root) or any `.toml`/`.json` given with `--config`:

```toml
margin_threshold = 0.6931471805599453   # near-tie / confident boundary, nats (default ln 2)
max_kld = 0.02                          # mean KLD lower bound per quant, averaged over variants
max_confident_flip_rate = 0.005         # confident flips / positions per quant
max_outcome_regressions = 0             # default max regressions per quant and preset
require_template_match = false          # fail a quant whose GGUF chat template differs from the reference's

[preset_regressions]                    # per-preset override (preset = workload file stem)
qa-exact = 8
json-extract = 0
tool-calls = 0
```

Flags override the file: `--max-kld`, `--max-confident-flip-rate`,
`--max-outcome-regressions N` (default for all presets), `--preset-regressions
NAME=N` (repeatable), `--margin-threshold`. Unknown keys, wrong types and
out-of-range values are exit 2. A report with no `max_*` threshold at all is
exit 2 (fail closed).

A quant passes when every configured criterion holds (including
`chat_template_mismatch` when `require_template_match = true`). The gate passes
when at least one quant passes; `smallestQuant` is the smallest passing GGUF by
bytes.
QA exact-match counts are brittle (see STATUS phase 3), which is why
`preset_regressions.qa-exact` is looser than the JSON and tool-call presets.

## Receipt (`quantcheck-receipt/1`)

```json
{"format": "quantcheck-receipt/1",
 "model": {"name", "repo", "revision"},
 "models": [{"role": "reference|quant", "name", "path", "sha256", "bytes"}],
 "workloads": [{"kind": "prompts|workload", "name", "path", "fileSha256",
                "contentSha256", "promptsSha256"}],
 "refpack": {"dir", "format", "manifestSha256", "dataFile", "dataSha256",
             "promptsSha256", "modelSha256"},
 "binaries": [{"path", "sha256", "bytes"}],
 "engine": {"llamaCommit", "buildFlags", "backend", "n_gpu_layers", "threads",
            "threadsBatch", "device", "gpu", "driver"},
 "environment": {"os", "system", "release", "machine", "python", "cudaVersion"},
 "noiseFloor": {"status": "measured|not measured", "file", "sha256", "modelSha256",
               "promptsSha256", "base", "kldMeanMax", "kldMaxMax", "flipMaxMargin",
               "confidentFlipRateMax", "marginThreshold", "threads", "backends"},
 "commands": [{"label": "run|report|verify-receipt", "command": "..."},
              {"label": "tool: ...", "env": {"QC_THREADS", "QC_NGL"}, "argv": [...]}]}
```

Every result file carries the same provenance: weights sha256, prompts/workload
hash, llama.cpp commit and build flags, backend, threads, GPU name and driver.

## Tests

`python -m unittest discover -s test -p "test_*.py"` — `test/test_cli.py`
covers config parsing, the detokenizer, report verdicts/HTML, receipt
verification and the CLI end to end with `test/fake_qc_logits.py` (pass,
threshold fail, corrupted refpack, missing model, tampered receipt).
`test/test_validation.py` covers the phase 5a additions: force-derived reference
logits (self-check 0 flips / KLD 0), the noise floor measurement (thread/backend
and gen-vs-force jitter knobs in the fake), the above-floor report gating, the
receipt noise floor entry, the template gate and the `noise` / `--noise-floor`
CLI paths.
`test/test_export_web.py` covers `export-web` with fakes (encodings, structure,
size budget, refpack/force/outcome mismatches, golden fixtures, CLI).

## export-web (phase 7, browser demo data)

```
python -m quantcheck export-web [--run runs/quant-check/lfm3-cuda] [--refpack DIR]
       [--models docs/results/quant-check/models.json] [--config quantcheck.toml]
       [--workloads workloads/json-extract.jsonl workloads/tool-calls.jsonl]
       [--force QUANT:BACKEND=PATH ...] [--cases PRESET:CASE ...]
       [--out web-viewer/src/data/webcheck-lfm3.json]
       [--golden web-viewer/src/data/webcheck-golden.json]
```

Writes two files and fails closed (exit 2) on any hash/shape/token mismatch, a
missing device column or case, or an output over 1,500,000 bytes.

- `webcheck-lfm3.json` (`quantcheck-webcheck/1`): per prompt the label, prompt
  token ids as fed to the model (chat template applied or not, `bosIncluded`),
  reference continuation ids and decoded text, per position reference top-k
  ids/logprobs (k=32), log-sum-exp and top-1 margin; four device columns
  (Q4_K_M, QAD-Q4_0 x CUDA `QC_NGL=99`, CPU `QC_NGL=0` threads 8) with top-1 id,
  top-k ids/logprobs, KLD lower bound vs the reference, flip class
  (agree/near_tie/confident) and the `metrics.py` summary; `tokenText` for
  display; thresholds from `quantcheck.toml`; 4 live outcome cases (prompt ids,
  max_tokens, check spec, BF16 text/ids, Q4_K_M and Q3_K_M outputs, check
  results); provenance (refpack manifest/data sha256, weights sha256, prompts
  hash, llama.cpp commit, build flags, GPU, driver) and the pinned WebGPU
  runtime URL (route A, Space sha `3ad7ce87…`; never vendored).
- `webcheck-golden.json` (`quantcheck-webcheck-golden/1`): parity fixtures for
  the TypeScript port — synthetic and real inputs with the exact outputs of
  `metrics.position_kld`, `metrics.flip_class`, `metrics.compute` and
  `checks.evaluate` (json_schema and tool_call, including the 4 live cases).
  Floats compare with relative 1e-9 / absolute 1e-12.

Encodings: ids = base64 LEB128 varints; reference logprobs = base64 float32 LE;
device logprobs = base64 int16 LE (`round(lp*1000)` nats); lse/margin/kld =
base64 float32 LE. Device column summaries come from `metrics.py` on the
full-precision runs; the stored arrays are for display and parity.
