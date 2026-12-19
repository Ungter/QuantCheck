# Quant check TUI

`python -m quantcheck tui` watches the real llama.cpp engine check every quant
against the BF16 reference, live, then lets you drill into flips, regressions
and devices and leave with the CI verdict and exit code. It also replays a
recorded run without a GPU. Needs Textual (`pip install -r requirements.txt`);
every other command works without it.

![grid mid-run and final verdict](../results/quant-check/tui/tui-grid.png)

## Usage

```
# committed demo: LFM3 BF16 vs 5 quants on CUDA and CPU, no GPU or models needed
python -m quantcheck tui --replay docs/results/quant-check/tui/run-lfm3 --speed 10

# live: same arguments as `run` (models, quants, prompts, workloads, --backend/--backends,
# --threads, --config / --max-*, --noise-floor, --out ...)
python -m quantcheck tui --models docs/results/quant-check/models.json \
    --quants Q8_0,Q5_K_M,Q4_K_M,Q3_K_M,QAD-Q4_0 --backends cuda,cpu --threads 8 \
    --workloads workloads/json-extract.jsonl workloads/tool-calls.jsonl \
    --config quantcheck.toml --noise-floor runs/quant-check/validation/noise-floor.json \
    --out runs/quant-check/tui

# replay a recorded run (run directory or its events.jsonl), no GPU
python -m quantcheck tui --replay runs/quant-check/tui --speed 20
python -m quantcheck tui --replay test/fixtures/tui --speed 2      # committed fake-binary fixture
```

- Live mode runs `run` in a worker thread and writes the same files to `--out`
  (`events.jsonl`, results, report and receipt with thresholds).
- `--speed N`: replay speed (1 = recorded timing, 0 = no pauses; single pauses
  are capped at 1 s). After a live run, `r` replays it at `--speed` (default 10).
- `--exit-on-done`: quit by itself when the run or replay ends (scripted demos).
- `--headless` (with `--exit-on-done`): no screen and no TTY needed, prints the
  verdict line and returns the exit code; a replay then runs without pauses.
  For CI smoke tests: `tui --replay docs/results/quant-check/tui/run-lfm3 --exit-on-done --headless`.
- `--export-dir DIR`: where `e` writes (default `<run>/export`).
- `--replay` takes only `--speed`, `--exit-on-done`, `--headless`, `--export-dir`
  and `--noise-floor`; anything else is exit 2. A noise floor file next to
  `events.jsonl` is used when the recorded path does not exist.

## Screen

- **Header**: model, reference size, devices (GPU name and driver, CPU threads),
  llama.cpp commit, gate thresholds, LIVE / REPLAY.
- **Grid**: one row per quant and backend: progress (scored positions + outcome
  cases), top-1 agreement, mean KLD bar on a log scale (three decades below
  `max_kld` to one above, `│` marks `max_kld`), near-tie and confident flips,
  regressions per preset (one column each from 130 columns, `qa·json·tool` below)
  and the PASS/FAIL badge. Values count up from the position/case events and
  switch to the quant summary when it arrives.
- **Token strip**: the selected row's size, top-1, KLD, flips, regressions and
  gate failures, then the reference continuation of one prompt coloured
  green agree / amber near-tie / red confident, then every prompt of the row on
  one line (confident and near-tie counts, continuation).
- **Footer**: verdict, smallest passing quant, exit code, keys.

![flip detail](../results/quant-check/tui/tui-flip.png)

## Keys

| key | action |
|---|---|
| ↑ ↓, enter | select a row; enter opens its flips |
| tab | switch between grid and token strip (←/→ change the prompt there) |
| f | flips of the selected row; inside, `f` cycles all / confident / near-tie; enter: reference vs quant top-5 with logprobs, margin and context |
| o | outcome cases (regressions first); inside, `o` toggles all / regressions; enter: reference vs quant text with the first divergence highlighted, check spec and reason |
| d | devices (runs with `--backends cuda,cpu`): per-quant KLD, top-1, flips, outcome agreement and the positions where the backends pick a different quant top-1, judged against `--noise-floor` when given |
| e | export `report.json`, `report.html`, `receipt.json` with the `report` code (other backends under `backends/<name>/`) |
| r | replay again |
| q, esc | quit / back |

![outcome regression](../results/quant-check/tui/tui-outcome.png)

![CUDA vs CPU](../results/quant-check/tui/tui-devices.png)

## Exit codes

Quitting returns what `run` returns: 0 pass (or no thresholds), 1 thresholds
failed, 2 error or a live run quit before its verdict (the run is cancelled).
A replay returns the recorded run's code. No Textual, no TTY without
`--headless` (`run` is the scripted path), `--headless` without
`--exit-on-done`, a bad replay file or bad arguments: exit 2 before the screen opens.

## Notes

- Case drill-downs read the check from the workload file recorded in the run
  (shown only if its sha256 still matches) and the reasons from the run's
  `outcomes.json`; without it they are re-evaluated on the event text (marked
  "recomputed from the event text" on its own line). The `diverges` line gives
  the generated token index and the text from the first different character on
  each side (case events carry no token text).
- Export needs the run directory with its result files and the files the
  receipt hashes (models, refpack, binary), like `report`.
- Tests: `test/test_tui.py` drives the app with `App.run_test()` on
  `test/fixtures/tui/events.jsonl` (regenerate with `python test/make_tui_fixture.py`).
- Demo replay: `python tools/qc_tui_demo.py --run <run dir> --out docs/results/quant-check/tui/run-lfm3`
  (trims agreeing positions to reference top-1 / quant top-2, checks the replay
  shows the same numbers, 2 MB limit). Screenshots: `python tools/qc_tui_shots.py`
  (pilot sessions over that replay, SVG export, PNG through headless Chrome,
  written to `docs/results/quant-check/tui/`; only the PNGs are committed, the
  SVGs are gitignored intermediates).
