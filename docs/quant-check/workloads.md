# Workloads

A workload is a JSONL file, one case per line (blank lines ignored). `quantcheck/workloads.py`
loads and validates it fail-closed (bad JSON, unknown fields, duplicate ids → `WorkloadError`
naming file and line).

## Case shape

```json
{"id": "capital-france",
 "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}],
 "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {...}}}],
 "max_tokens": 40,
 "check": {"type": "exact", "answer": "Paris"},
 "enable_thinking": false}
```

- Exactly one of `messages` (chat case) or `prompt` (raw completion, no chat template).
- `messages`: roles `system|user|assistant|tool`, string content. Chat cases are rendered with
  the GGUF's own `tokenizer.chat_template` (LFM3: `<tools>` in the system prompt, ChatML turns,
  `<tool_call>/<function=>/<parameter=>` tool-call syntax) via jinja2 exactly the way
  transformers does (`trim_blocks`, `lstrip_blocks`, `keep_trailing_newline`, pass-through
  `{% generation %}` blocks). Rendered text is tokenized without an added BOS because the
  template carries `{{ bos_token }}` itself.
- `tools`: optional, chat cases only, OpenAI-style function schemas, passed to the template.
- `enable_thinking`: optional (default `false`); LFM3's template prefills `<think></think>` when
  false and an open `<think>` when true.
- `max_tokens`: required, 1..1024 (generation stops earlier at end-of-generation).
- The checked answer is the generated text **after the last `</think>`** marker (reasoning is
  not checked; `quantcheck/outcomes.py:answer_text`).

## Checks (`quantcheck/checks.py`)

| type | fields | passes when |
|---|---|---|
| `exact` | `answer`, `accept?: [str]` | normalized output equals the normalized answer (or alias) |
| `regex` | `pattern`, `flags?: "ims"`, `fullmatch?: bool` | pattern matches (search, or fullmatch) |
| `json_schema` | `schema` | output parses as one JSON value (raw or one ``` fence) and validates |
| `tool_call` | `name`, `arguments?: {}` | exactly one tool call, matching name, arguments AST-equal (order-insensitive) |
| `unit_test` | `command: [argv]`, `timeout_s?: 10` | the command exits 0 (output text on stdin); timeout = fail |

Normalization: NFKC, lowercase, collapsed whitespace, no wrapping quotes/backticks, no trailing
`.!`. The JSON-Schema subset is implemented locally: `type, properties, required,
additionalProperties, items, enum, const, minimum, maximum, minLength, maxLength, minItems,
maxItems, pattern` (+ documentation keys). Any other keyword is rejected when the workload
loads — never silently ignored.

## Presets

| file | cases | shape |
|---|---|---|
| `workloads/qa-exact.jsonl` | 61 | short-answer QA, exact check (capitals, counts, easy arithmetic, sequences, opposites, plurals, past tenses, languages, currencies) |
| `workloads/json-extract.jsonl` | 53 | extract facts from a short text as JSON, schema check (typed fields, enums, bounds, arrays of strings/objects, nested objects) |
| `workloads/tool-calls.jsonl` | 55 | one tool call from OpenAI-style tool schemas (weather, currency, alarms, email, stocks, flights, wiki), name + arguments AST check |

All three presets were calibrated on the BF16 reference (greedy, CUDA): BF16 passes every case.
Cases BF16 itself failed during calibration were fixed (rephrased, or accept aliases added) or
dropped — see `docs/quant-check/STATUS.md` phase 3 for the list.

## Run

```
python tools/qc_outcomes.py                 # all presets, BF16 + 5 quants, CUDA (QC_NGL default 99)
python tools/qc_outcomes.py --only BF16     # calibration: per-case pass/fail of the reference
```

Output: `docs/results/quant-check/outcomes-lfm3.json` (per preset: reference pass/fail, per
quant outcome classes, first divergence position per case, regression/improvement examples);
raw generation JSONL under `runs/quant-check/outcomes/<preset>-<model>/`.
