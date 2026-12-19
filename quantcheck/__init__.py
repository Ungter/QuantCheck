"""Quant check core: reference packs, teacher-forced scoring, fidelity metrics,
free generation and outcome checks.

Phases 1-4 of docs/proposal-05-quant-check.md. The heavy lifting is done by
build/bin/qc_logits(.exe) (tools/qc_logits.cpp); this package builds reference
packs from its `gen` output, scores quants with its `force` output, computes
the metrics in metrics.py, runs workloads (workloads.py, template.py,
checks.py, outcomes.py) against a reference model, and turns the results into a
report, a receipt and a CI verdict (report.py, receipt.py, config.py, cli.py).
A run streams live events (events.py) that replay.py plays back without a GPU.
Everything is fail-closed: bad input or a tampered manifest raises instead of
returning a number.
"""
from . import (checks, config, detok, engine, events, gguf_meta, metrics, outcomes, receipt,  # noqa: F401
               refpack, replay, report, scorer, template, workloads)

__all__ = ['checks', 'config', 'detok', 'engine', 'events', 'gguf_meta', 'metrics', 'outcomes',
           'receipt', 'refpack', 'replay', 'report', 'scorer', 'template', 'workloads']
