# Quant check CLI (phase 4, noise floor + template gate in phase 5a)

Install with `pip install "quantcheck[tui]"` (git URL or local path; add `[hf]` for safetensors checkpoints). Installed, the command is `quantcheck` (same as `python -m quantcheck`); bundled prompts, workloads and the demo replay come from the package, and `cache/`/`build/` live under the user cache (`QUANTCHECK_CACHE` overrides). Build the engine with `scripts/build.sh` (Linux/macOS), `scripts\build_windows.cmd` (Windows) or the Dependencies tab of `quantcheck tui`.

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
- `events.jsonl` (`quantcheck-events/1`, `quantcheck/events.py`) records the run
  live: `run_start`, `stage`, one `position` per scored position, `prompt_done`,
  `quant_summary`, one `case` per workload case, then `verdict` (exit code) or
  `error`. It never changes another output; `--no-events` skips it.
  `quantcheck.replay.replay(path, speed=...)` plays it back without a GPU.
- `--backends cuda,cpu` (instead of `--backend`) runs the whole check once per
  backend: the first writes the usual outputs to `--out`, each further one a
  complete run in `--out/backends/<name>/`, and `devices.json`
  (`quantcheck-devices/1`) compares them (reference greedy tokens per prompt,
  per-quant KLD/top-1/flips/regressions per backend, outcome class agreement).
  With thresholds the run passes when at least one quant passes on every
  backend; the exit code follows that combined verdict.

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

Each prompt records all `flipMargins`, including near ties, so a new effective
cutoff applies to the point rate and its interval alike. If a variant lacks
complete prompts or a metric cannot be reconciled with its totals, its interval
is unavailable rather than estimated from partial data.

The report contains:

- verdict: pass/fail, the **smallest quant (by GGUF bytes) meeting every
  threshold** (null, with a note, when any quant size is unknown), the passing
  quants and every failing (quant, metric, value, threshold);
- thresholds (source + values);
- fidelity per quant: mean KLD (log-scale bar chart inline SVG), top-1
  agreement, confident / near-tie flips and the confident flip rate (second
  inline SVG panel), the 95% prompt-bootstrap intervals and the worst confidence
  label across gated fidelity and outcome checks (`clear pass` / `borderline` / `clear fail`);
- outcomes per preset: unchanged pass, regressions, improvements, net
  regressions, the exact McNemar p-value, cases, per-preset threshold and the
  check's confidence label;
- flagged examples: top confident flips (decoded reference/quant token text,
  reference margin, prompt label, reference continuation) and top outcome
  regressions (reference vs quant text, reason, reference margin at the first
  divergence);
- noise floor: `status: "measured"` with the floor values, source file sha256
    and per-configuration table, or `status: "not measured"`;
- receipt summary (hashes, environment, commands).

The HTML is one self-contained file: inline CSS, inline SVG, no scripts, no
external assets. Text is HTML-escaped.

### `share` — shareable results page

```
python -m quantcheck share --run runs/quant-check/lfm3-cuda [--out FILE]
```

Writes ONE self-contained HTML file (default `<run>/results.html`) with inline
CSS, a small vanilla script and inline SVG: no CDNs, fonts or network, so it
works offline from a `file://` URL or GitHub Pages, light and dark via
`prefers-color-scheme`. Sections:

- verdict header: pass/fail, the smallest passing quant, model, devices,
  engine/runtime and creation time;
- tradeoffs: inline SVG scatter of model size vs KLD (log scale) and vs
  implausible-token rate, points coloured PASS/FAIL, and a table with tokens/s
  and peak memory when the run recorded performance data (older runs show size
  only);
- per-quant table: KLD, top-1, near-tie and confident flips, regressions per
  preset, implausible %, acceptance, tokens/s, memory and the gate, plus a
  per-backend table for `--backends` runs (`devices.json`);
- judged answers (from `outputs.json`): every fidelity prompt and outcome case
  with the quant answer token-coloured ok / unusual / implausible (hover a token
  for its ratio and the reference alternatives), a collapsible reference
  answer, and quant + backend selectors; outcome regressions; and provenance
  with receipt hashes and the `verify-receipt` command.

Missing `outputs.json`, `report.json`, `receipt.json`, `devices.json` or
performance data degrade gracefully (the page says what was not recorded); a
missing or malformed `fidelity.json` is exit 2. The run's recorded thresholds
(from `report.json`, else `events.jsonl`) give the gate verdict; a run without
thresholds is shown as ungated. Every string is HTML/JSON escaped (`<`, `>`,
`&` as `\uXXXX` in the embedded data) and rendered with `textContent`; answers
are capped at 200 tokens and 4000 characters per text (the page notes
truncation) so pages stay small. The TUI export (`e`) also writes `results.html`
next to `report.html`.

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

### Headless commands for agents

Every command below takes `--json` (one JSON object on stdout, progress on stderr,
`{"ok": false, "error": …}` with exit 2 on failure). Anything that downloads,
installs, clones or builds prints a plan unless `--yes` is given. The full
workflow is in [AGENTS.md](../../AGENTS.md).

```
quantcheck setup status | install [--transformers] | fetch | build (--cpu|--cuda|--metal)
quantcheck hub inspect <link> | find <link> [--limit N] | download <link> [--quant Q] [--asset KEY] [--reference]
quantcheck models list | download [--quants A,B]
quantcheck dataset list | inspect <link> | import <link>|--preset NAME --out DIR [--use …] [--check …] [--rows N]
quantcheck run … --json            # prints the run summary
quantcheck summary --run DIR [--budget-gb N]
```

`run` also accepts `--prompt TEXT` (repeatable) and `--workloads preset:<name>`.
`hub download`, `models download` and `dataset import` return `runArgs` to pass to `run`.

`summary` and the TUI tradeoffs screen consider quants with known size and KLD.
With thresholds, a quant must pass on every backend. For a memory budget, use
each backend's positive peak memory sample (file size if missing or zero) and
compare the largest footprint to the budget. The best quality is the lowest
KLD that fits, with speed breaking ties. Without a budget the primary pick is
the smallest eligible quant; its footprint accompanies it in the JSON, and the
best-quality pick is reported separately.

### `tui` — interactive terminal UI

```
python -m quantcheck tui                            # interactive benchmark setup
python -m quantcheck tui <run arguments>            # live
python -m quantcheck tui --replay <run dir> [--speed N]   # recorded run, no GPU
```

`--reference` and `--quant NAME=PATH` take GGUF files or local safetensors
checkpoint folders (see [Formats](tui.md#formats)); do not mix the two.

Same arguments and exit code as `run`; needs Textual and a terminal (exit 2
otherwise). See [tui.md](tui.md).

### Reference cache

`run` and `refpack` reuse the expensive reference work: model file hashes, the
reference pack and the reference's answers on each problem set. Entries live in
`cache/reference` (`--cache-dir DIR` to move it, `--no-cache` to bypass it).
The cache key covers the model hash, prompts and settings (chat, k, steps), engine
build or Python runtime versions, backend, GPU layers and threads, so any change
rebuilds. Hits are re-verified and copied into the run, and `fidelity.json` marks
`referencePack.cached`. `verify-receipt` always re-hashes files in full. To clear
the cache, delete the folder.

## Thresholds

`quantcheck.toml` (repo root) or any `.toml`/`.json` given with `--config`:

```toml
margin_threshold = 0.6931471805599453   # near-tie / confident boundary, nats (default ln 2)
max_kld = 0.02                          # mean KLD lower bound per quant, averaged over variants
max_confident_flip_rate = 0.005         # confident flips / positions per quant
max_outcome_regressions = 0             # default max regressions per quant and preset
require_template_match = false          # fail a quant whose GGUF chat template differs from the reference's
gate = "default"                        # "default" (point values) or "strict" (see below)

[preset_regressions]                    # per-preset override (preset = workload file stem)
qa-exact = 8
json-extract = 0
tool-calls = 0
```

Flags override the file: `--max-kld`, `--max-confident-flip-rate`,
`--max-outcome-regressions N` (default for all presets), `--preset-regressions
NAME=N` (repeatable), `--margin-threshold`, `--strict-gate`. Unknown keys,
wrong types and out-of-range values are exit 2. A report with no `max_*`
threshold at all is exit 2 (fail closed).

The **default gate** compares point values: KLD and confident flip rate against
their thresholds, outcome regressions against the preset limit. Every report
also records uncertainty: a 95% prompt-bootstrap interval for the gated mean KLD
and confident flip rate (prompts are resampled with replacement, fixed seed,
2000 resamples; above-floor values when a noise floor is measured), a confidence
label per check (`clear pass` when the interval's upper bound is under the
threshold, `clear fail` when its lower bound is over it, else `borderline`; a
check without an interval is `borderline`), and per outcome row the net
regressions (regressions − improvements) with an exact one-sided McNemar
p-value. The **strict gate** (`gate = "strict"` or `--strict-gate`) passes a
quant only when every check is `clear pass`; outcome rows are then judged on net
regressions, and an outcome check with significantly more regressions than
improvements (p ≤ 0.05) stays `borderline`. Strict borderline failures explain
which interval or p-value blocked a pass, or why evidence is unavailable.
The verdict records `"gate": "strict"`. The report commands recorded by `run`
and by TUI export include the effective threshold overrides and `--strict-gate`
when active, including when a flag overrode the config file.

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
