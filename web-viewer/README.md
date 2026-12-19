# Quant check · evidence viewer

Standalone Vite + React viewer for a `quantcheck-report/1` JSON. Nothing here runs a model: every displayed number is recomputed in the browser from the report's raw per-quant arrays and flagged examples, then compared with the summary the report stores. A disagreement is shown in red ("summary mismatch"), and a malformed report is rejected with an error.

## Run

```
cd web-viewer
npm install
npm run dev      # dev server (reads docs/results/quant-check/lfm3-cuda/report.json from the repo)
npm test         # 21 vitest tests (src/lib/quantcheck.test.ts)
npm run build    # tsc --noEmit + vite build -> dist/
npm run preview  # serve dist/
```

The build reads one file above `web-viewer/`: `docs/results/quant-check/lfm3-cuda/report.json` (`src/lib/reportData.ts`), which is committed, so the repo works as-is. `vite.config.ts` allows the dev server to serve `..` for that import.

## Load a report

- **Bundled:** the phase-4 CUDA run (`docs/results/quant-check/lfm3-cuda/report.json`) loads on start.
- **Any other report:** "Open report JSON…" or drop a `report.json` anywhere on the page. Produce one with `python -m quantcheck report --run <dir> --config quantcheck.toml --out report.json` (see `docs/quant-check/cli.md`).

## What it recomputes

| Tab | Recomputed from the raw fields |
|---|---|
| Fidelity & verdict | top-1 agreement rate, mean KLD across variants, flips by class (near-tie / confident, split by the report's `marginThreshold`), confident flip rate, above-floor values, which quants pass every threshold, and the smallest passing quant by GGUF bytes |
| Flips | flagged confident/near-tie flips re-classified from their reference margin, checked against the per-quant totals |
| Outcomes | per-preset regressions / improvements / unchanged counts and the per-preset regression limit |
| Receipt | provenance shown as recorded: model/revision, llama.cpp commit + build flags, backend/threads/n_gpu_layers, GPU/driver, noise floor, thresholds (display only) |

Not covered: re-hashing files (`python -m quantcheck verify-receipt` does that) and anything that needs the GGUF or the refpack.
