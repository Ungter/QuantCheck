# TUI demo replay (LFM3-1.7B)

`python -m quantcheck tui --replay docs/results/quant-check/tui/run-lfm3` plays this run without a GPU or models (`--speed 10` faster, `--headless --exit-on-done` for CI).

- Recorded (the equivalent `run` command a live `tui` stores): `python -m quantcheck run --models docs/results/quant-check/models.json --quants Q8_0,Q5_K_M,Q4_K_M,Q3_K_M,QAD-Q4_0 --prompts tools/lfm3_prompts.json --workloads workloads/json-extract.jsonl workloads/tool-calls.jsonl --backends cuda,cpu --threads 8 --steps 14 --config quantcheck.toml --noise-floor runs/quant-check/validation/noise-floor.json --out runs/quant-check/tui-demo` (2026-12-19T18:23:26Z, NVIDIA GeForce RTX 3080 Ti, driver 621.40, llama.cpp `e922afc6eaaf`).
- 4,924 events, 2,240 scored positions; verdict PASS, smallest passing quant Q8_0, exit 0.
- `events.jsonl` trimmed by `tools/qc_tui_demo.py` (2,182,104 → 1,832,628 bytes): positions where forced token, reference top-1 and quant top-1 agree keep the reference top-1 and quant top-2 only; flips keep their top-5. Every other field is as recorded.
- `report.json`, `receipt.json`: the first backend's report and receipt as `run` wrote them (receipt paths point at the recording machine). `noise-floor.json`: the noise floor the run used.
- Scope cut to fit 2 MB: --steps 14 (16 prompts x 14 positions per quant and backend) instead of 64; the full-scope live run is in docs/results/quant-check/tui/live-lfm3 (results only, its events.jsonl is 6.9 MB).
