# Quant check

**Does a quantized model still behave like the original — on _your_ prompts, problems and hardware?**

Quant check compares one or more quants of a model against their base (reference) model and tells you which ones you can safely run:

- **Fidelity:** how far each quant's next-token distribution drifts from the base (KLD, top-1 agreement). Flips are split into harmless near-ties and confident mistakes.
- **Behavior on problem sets:** cases the base gets right that the quant gets wrong (regressions), on built-in sets, your own JSONL or Hugging Face datasets.
- **Reference-judged answers:** the base model scores every token the quant writes. Different wording is fine; steps the base would never take are flagged.
- **Size, speed and memory:** tokens/s and peak VRAM/RAM per quant, plus a recommendation under a memory budget.
- **Proof:** a pass/fail verdict against thresholds, a self-contained results page and a receipt that re-hashes every model, dataset and binary.

It works with **GGUF** files (via a pinned llama.cpp engine, CPU or CUDA/Metal) and **safetensors checkpoints** via Transformers (BF16, GPTQ, AWQ, bitsandbytes, FP8, …) or ExLlamaV3 (EXL3). Models and datasets can come straight from Hugging Face links.

![Quant check TUI](docs/results/quant-check/tui/tui-grid.png)

## Install

```
pip install "quantcheck[tui] @ git+https://github.com/Ungter/QuantCheck.git"
# or, from a checkout:
pip install -e ".[tui]"
```

Add `[hf]` for safetensors checkpoints (torch, transformers, safetensors, accelerate).

GGUF models need the `qc_logits` engine, built from the pinned llama.cpp. The TUI's **Dependencies** tab or `quantcheck setup` can build it for you. You can also run `scripts/build.sh` (Linux/macOS: CUDA, Metal or CPU) or `scripts\build_windows.cmd` (Windows, CUDA).

## Use it in the TUI

```
quantcheck tui
```

The setup screen walks you through:

| Tab | What you do |
|---|---|
| **Dependencies** | Check and install packages, fetch llama.cpp, build the engine (CPU / CUDA / Metal) |
| **Hugging Face** | Paste a model link, or find every quant of a base model; download the ones you want |
| **Models** | Pick the bundled LFM3-1.7B set, your own manifest, or local GGUF files / checkpoint folders |
| **Datasets** | Choose fidelity prompts (samples, a JSON file, or type them) and problem sets (built-in, your JSONL, or a Hugging Face dataset) |
| **Run** | CPU, CUDA or both; threads, steps, thresholds |
| **Replay** | Open the included demo or a recorded run, no GPU needed |

While it runs, the dashboard fills in per quant. Keys:

| Key | Opens |
|---|---|
| `f` | flips |
| `o` | problem-set outcomes |
| `c` | reference-judged answers and diffs |
| `s` | size & speed tradeoffs |
| `d` | CPU vs CUDA comparison |
| `e` | exports the report, receipt and `results.html` |
| `n` | starts a new benchmark |

Details are in the [TUI guide](docs/quant-check/tui.md).

## Use it with an LLM agent

Every feature is also available headlessly with machine-readable output, so an agent can take a request like *"is Q4_K_M of this model good enough for my prompts?"* and run it end to end:

- Every command takes `--json`: one JSON object on stdout, with `"ok"`.
- Downloads, installs and builds print a plan until `--yes` is given.
- Nothing ever reads stdin.

**[AGENTS.md](AGENTS.md)** has the full workflow, the JSON shapes and how to explain the results.

## Use it from the CLI

```
# 1. Check what's ready
quantcheck setup status

# 2. Get models: a Hugging Face repo (prints a plan; add --yes to download) ...
quantcheck hub find LiquidAI/LFM3-1.7B
quantcheck hub download LiquidAI/LFM3-1.7B-GGUF --quant Q4_K_M --quant Q8_0 --reference --yes
#    ... or local files: --reference base.gguf --quant Q4_K_M=model-q4.gguf

# 3. Optional: turn a Hugging Face dataset into prompts and a problem set
quantcheck dataset import --preset gsm8k --use both --rows 20 --out runs/data

# 4. Run (exit 0 = pass, 1 = thresholds failed, 2 = error)
quantcheck run --reference base.gguf --quant Q4_K_M=q4.gguf --quant Q8_0=q8.gguf \
    --prompt "Explain the chain rule." --workloads preset:qa-exact preset:tool-calls \
    --backend cuda --config quantcheck.toml --out runs/my-check

# 5. Read and share the results
quantcheck summary --run runs/my-check --budget-gb 8
quantcheck share --run runs/my-check              # writes runs/my-check/results.html
quantcheck verify-receipt --receipt runs/my-check/receipt.json
```

Thresholds live in [`quantcheck.toml`](quantcheck.toml) (max KLD, confident flip rate, regressions per problem set, implausible-token rate) or come from `--max-*` flags. Repeat runs reuse the base model's work from a cache.

The full reference is in the [CLI docs](docs/quant-check/cli.md), and the problem-set format is in [workloads.md](docs/quant-check/workloads.md). Every command also lists its flags with `--help`.

## Try the demo without a GPU

```
quantcheck tui --replay docs/results/quant-check/tui/run-lfm3
```

This replays a recorded run of LFM3-1.7B BF16 against five quants on CUDA and CPU.

## Development

```
python -X utf8 -m unittest discover -s test -p "test_*.py"
```

The suite uses a fake engine, so it needs no GPU or models. The repository layout and conventions are in [AGENTS.md](AGENTS.md#2-working-on-this-repository).
