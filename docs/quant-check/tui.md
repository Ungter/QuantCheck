# Quant check TUI

`python -m quantcheck tui` watches the real llama.cpp engine check every quant
against the BF16 reference, live, then lets you drill into flips, regressions
and devices and leave with the CI verdict and exit code. It also replays a
recorded run without a GPU. Needs Textual (`pip install -r requirements.txt`);
every other command works without it.

![grid mid-run and final verdict](../results/quant-check/tui/tui-grid.png)

## Interactive setup

Run `python -m quantcheck tui` from the repository root in an interactive
terminal. On first use, you can approve a pip install of missing NumPy, Jinja2
or Textual packages into the current Python environment. Nothing is installed
or downloaded without confirmation. Use Tab/Shift+Tab to move, arrow keys and
Space to select, F6 to advance, or click the tabs and buttons.

- **Dependencies** shows what's installed. Install missing Python packages
  (including Hugging Face Hub for downloads), fetch the pinned llama.cpp checkout,
  then build the CPU or CUDA engine. Git, CMake and a C++ compiler are system
  prerequisites; the CUDA build also needs the NVIDIA toolkit and targets sm_86.
  Both builds use the same output folder. The CUDA build supports CPU runs too.
- **Hugging Face** accepts model, tree, blob or resolve links (or `owner/name`).
  *Inspect* pins the commit and shows sizes and warnings; *Download* asks first,
  saves to `cache/hub`, reuses cached files and can add the result as the
  reference or a quant. Only GGUF and safetensors files plus tokenizer/config files
  are fetched; Python code and pickle weights are skipped. Gated repositories use
  your existing `huggingface-cli login`.
- **Models** starts with LFM3-1.7B and Q4_K_M. Select one or more quants.
  *Download selected* fetches missing weights including BF16; Q3_K_M is made
  locally with llama-quantize. Alternatively load your own models.json with
  `quants.BF16.path` and `quants.<name>.path`, or choose *Local files* and add
  named quants alongside your reference: GGUF files, or local safetensors checkpoint
  folders. Browse or paste paths directly.
- **Datasets** has two separate inputs. For fidelity, choose a prompt sample,
  enter one prompt per line, or open JSON like `["2 + 2 =", "The capital of Japan is"]`.
  For outcomes, select the sample problem sets or add your [workload JSONL](workloads.md).
  Deselect the samples to run only your own cases. Select at least one set,
  with a distinct filename stem per set. The launcher rejects `unit_test` checks
  because they can execute commands. A one-line raw case looks like this:

  ```json
  {"id":"sum","prompt":"2 + 2 =","max_tokens":4,"check":{"type":"exact","answer":"4"}}
  ```

- **Run** reviews the selection. Pick CPU, CUDA or both, threads and steps.
  Advanced options include the engine path, chat formatting for fidelity prompts,
  thresholds (default `quantcheck.toml`), a noise floor and the results folder.
  Start with the button or Ctrl+R. Each benchmark gets its own `bench-*` folder
  under `runs/quant-check` by default. Typed prompts are saved there as JSON.
- **Replay** opens the included demo or a saved events.jsonl without models or a GPU.
  Press **n** after a run to reopen setup with your choices intact. Esc returns
  to the previous results, or quits before the first run.

## Formats

| Model | Runtime | Notes |
|---|---|---|
| GGUF file | llama.cpp (`qc_logits`) | CPU, CUDA, or both |
| Transformers safetensors folder: BF16/FP16, GPTQ, AWQ, bitsandbytes, compressed-tensors, FP8 | Transformers + PyTorch | Uses support built into your installed Transformers and quantization packages; no repository code |
| EXL3 safetensors folder | ExLlamaV3 | CUDA only; install `exllamav3` separately |

Compare GGUF files with GGUF files, or folders with folders: token IDs must come
from the same tokenizer. Use an unquantized folder of the same base model as the
reference. Folder runs install their dependencies from **Dependencies → Install
Transformers**; use a CUDA build of PyTorch for GPU runs. Receipts hash every
weight, tokenizer and config file. EXL2 can be downloaded but not scored.

Some EXL3 repositories need files that are not in the link. For example,
`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (~198 GiB) also needs
shards 47 and 48 from `deepseek-ai/DeepSeek-V4.1-Flash-1214`; set
`EXL3_ENGRAM_DIR` to their folder before starting the TUI.

## Direct launch and automation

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

- **Header**: model, devices, llama.cpp commit, KLD limit and LIVE / REPLAY.
  Press **i** for the driver, full thresholds, output path, row metrics and per-device verdicts.
- **Grid**: one row per quant and backend: progress (scored positions + outcome
  cases), top-1 agreement, mean KLD bar on a log scale (three decades below
  `max_kld` to one above, `│` marks `max_kld`), near-tie and confident flips,
  regressions per preset (one column each from 130 columns; narrower screens
  show numeric KLD and combine counts in dataset order)
  and the PASS/FAIL badge. Values count up from the position/case events and
  switch to the quant summary when it arrives. When the run judged the quants'
  own answers against the reference, an **Implausible** column (`Impl.` on
  narrow screens) shows the percent of the quant's answer tokens the reference
  finds implausible, amber when any and red above `max_implausible_rate`.
- **Token strip**: the selected row's gate result and one reference continuation.
  Amber marks near ties and red marks confident flips. When the run recorded the
  quant's own answer, the prompt's first line sits above the continuation
    (muted). Press **p** to show all prompt continuations and flip counts, then
  ↑/↓ to scroll, or **c** to compare full outputs.
- **Footer**: verdict, smallest passing quant, confidence label per quant
  (`clear pass` / `borderline` / `clear fail`, with the borderline checks on
  wide screens), exit code, keys.

## Output viewer

**c** opens the selected row's fidelity prompts; **Enter** on an outcome case in
**o** opens the same viewer for that case, with its check result, pass reasons
and `diverges` line kept above the text. The prompt is collapsed to its first
lines (**t** expands it).

### Reference-judged answer (default)

The quant's own answer is shown as flowing text, each token coloured by how
plausible the reference model finds it: **ok** tokens are normal text, **unusual**
tokens are amber and underlined, **implausible** tokens sit on a red background.
The judgement is against the reference model's own probabilities, not ground
truth: a valid answer that the reference would have worded differently can be
marked unusual, and an error the reference also finds likely is not flagged.

Above the answer, a summary line gives the counts, the share of tokens accepted
by the reference and the reference perplexity of the quant's answer, then a
one-line colour legend. **n** / **N** jump to the next / previous flagged token
(scrolling to it) and a detail line at the bottom names the token, its
probability ratio against the reference's top pick, the reference's top
alternatives with their probabilities and a few words of context.

### Side-by-side and inline diffs

**v** cycles reference-judged → side-by-side → inline. The diff is word-aware and
keeps the exact text, including line breaks. Side by side puts the reference in
the left column and the quant on its backend in the right column, changed blocks
aligned and marked; inline shows deletions on a red background and insertions on
a green background in one flowing text. A summary line gives the change count,
the first different character and the generated token where the two answers
part; **n** / **N** jump to the next / previous change, ←/→ to the previous /
next prompt or case.

Full texts come from the run's `outputs.json` when present, else from the
generation events (clipped only when very long). Runs recorded before outputs
were kept show a muted "Full outputs were not recorded for this run" with what
is available: the reference continuation from the scored positions and the
clipped case texts. Runs without reference judgements show a muted "Reference
judgement was not recorded for this run" and open in the diff layouts (side by
side from 110 columns, inline below).

![flip detail](../results/quant-check/tui/tui-flip.png)

## Keys

| key | action |
|---|---|
| ↑ ↓, enter | select a row; enter opens its flips |
| tab | switch between grid and token strip (←/→ change the prompt there) |
| p | show or hide the full prompt list |
| c | open the selected row's fidelity prompts: reference-judged quant answer by default, with side-by-side and inline diffs |
| i | inspect run details and per-device verdicts |
| n | new benchmark or replay |
| f | flips of the selected row; inside, `f` cycles all / confident / near-tie; enter: reference vs quant top-5 with logprobs, margin and context |
| o | outcome cases (regressions first); inside, `o` toggles all / regressions; enter: the output viewer of the case with check spec, reasons and divergence |
| d | devices (runs with `--backends cuda,cpu`): per-quant KLD, top-1, flips, outcome agreement and the positions where the backends pick a different quant top-1, judged against `--noise-floor` when given |
| s | size & speed: scatter of size against mean KLD (`m` switches to implausible rate when judgements exist), per-quant table of size, tokens/s, speedup, peak memory, KLD with its 95% prompt-bootstrap interval, confidence label, implausible rate and regressions, and a recommendation under a memory budget in GB; without performance data it shows sizes only |
| e | export `report.json`, `report.html`, `receipt.json` with the `report` code (other backends under `backends/<name>/`) |
| r | replay again |
| q, esc | quit / back |

In the output viewer:

| key | action |
|---|---|
| v | cycle reference-judged → side-by-side → inline (without a judgement: toggle side-by-side / inline, inline below 110 columns) |
| n / N | judged: next / previous flagged token; diffs: next / previous change |
| ← / → | previous / next prompt or case |
| t | expand or collapse the prompt text |
| esc | back |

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
