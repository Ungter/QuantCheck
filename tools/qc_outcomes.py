"""Phase 3 run: free generation + outcome checks on the workload presets.

  python tools/qc_outcomes.py [--workloads workloads/qa-exact.jsonl ...]
         [--quants Q8_0,Q6_K,Q5_K_M,Q4_K_M,Q3_K_M] [--only BF16]
         [--out docs/results/quant-check/outcomes-lfm3.json]

For each workload file every model (BF16 reference + the quant set) decodes the
same rendered prompts greedily (qc_logits gen, --stop-eog, --no-bos for chat
prompts). Each case's check runs on the answer text; per quant the outcome is
classified (unchanged_pass / unchanged_fail / regression / improvement) and the
first divergence position in the generated tokens is recorded against BF16.
Exits non-zero on any engine or validation failure.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantcheck import engine, outcomes, template, workloads  # noqa: E402

DEFAULT_WORKLOADS = ['workloads/qa-exact.jsonl', 'workloads/json-extract.jsonl',
                     'workloads/tool-calls.jsonl']
TEXT_LIMIT = 400


def clip(text, limit=TEXT_LIMIT):
    return text if len(text) <= limit else text[:limit] + '...'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--models', default='docs/results/quant-check/models.json')
    ap.add_argument('--workloads', nargs='+', default=DEFAULT_WORKLOADS)
    ap.add_argument('--quants', default='Q8_0,Q6_K,Q5_K_M,Q4_K_M,Q3_K_M')
    ap.add_argument('--out', default='docs/results/quant-check/outcomes-lfm3.json')
    ap.add_argument('--runs-dir', default='runs/quant-check/outcomes')
    ap.add_argument('--bin', default='build/bin/qc_logits.exe')
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--ngl', type=int, default=99)
    ap.add_argument('--only', default='', help='comma list of models (e.g. BF16) for calibration')
    ap.add_argument('--llama-repo', default='third_party/llama.cpp')
    ap.add_argument('--build-dir', default='build')
    args = ap.parse_args()

    models = json.loads(Path(args.models).read_text(encoding='utf-8'))
    quants = models['quants']
    quant_names = [q.strip() for q in args.quants.split(',') if q.strip()]
    missing = [q for q in ['BF16'] + quant_names if q not in quants]
    if missing:
        raise SystemExit(f'models manifest lacks {missing}')
    only = [m.strip() for m in args.only.split(',') if m.strip()]
    gpu = engine.gpu_info()
    runs = Path(args.runs_dir)
    runs.mkdir(parents=True, exist_ok=True)

    ref_model = quants['BF16']
    try:
        tinfo = template.load_chat_template(ref_model['path'])
    except template.TemplateError as exc:
        raise SystemExit(f'chat template: {exc}')
    print(f"template sha256={tinfo['templateSha256']} bos={tinfo['bosToken']!r} "
          f"eos={tinfo['eosToken']!r}", flush=True)

    def gen_and_engine(model_name, prepared, preset_tag):
        model = quants[model_name]
        work = runs / f'{preset_tag}-{model_name}'
        t0 = time.monotonic()
        gen = outcomes.generate(model['path'], prepared, work, binary=args.bin, k=args.k,
                                threads=args.threads, ngl=args.ngl)
        elapsed = time.monotonic() - t0
        return gen, elapsed

    out_presets = []
    for wpath in args.workloads:
        try:
            wl = workloads.load_workload(wpath)
        except workloads.WorkloadError as exc:
            raise SystemExit(str(exc))
        tag = Path(wpath).stem
        try:
            prepared = outcomes.prepare_cases(tinfo, wl['cases'])
        except outcomes.OutcomesError as exc:
            raise SystemExit(str(exc))
        psha = outcomes.prompts_sha256(prepared)
        print(f'\n== {wpath}: {wl["caseCount"]} cases, sha256={wl["sha256"][:16]}, '
              f'promptsSha256={psha[:16]}', flush=True)

        ref_gen, ref_secs = gen_and_engine('BF16', prepared, tag)
        ref_rows = outcomes.evaluate_cases(prepared, ref_gen)
        ref_pass = sum(1 for r in ref_rows if r['passed'])
        print(f'[BF16] {ref_pass}/{len(ref_rows)} pass ({ref_secs:.1f}s)', flush=True)
        for r in ref_rows:
            if not r['passed']:
                print(f'  BF16 FAIL {r["id"]}: {r["reason"]}', flush=True)
        if only:
            for name in only:
                if name == 'BF16':
                    continue
                gen, secs = gen_and_engine(name, prepared, tag)
                rows = outcomes.evaluate_cases(prepared, gen)
                npass = sum(1 for r in rows if r['passed'])
                print(f'[{name}] {npass}/{len(rows)} pass ({secs:.1f}s)', flush=True)
                for r in rows:
                    if not r['passed']:
                        print(f'  {name} FAIL {r["id"]}: {r["reason"]}', flush=True)
            continue

        preset = {
            'file': str(wpath).replace('\\', '/'),
            'sha256': wl['sha256'],
            'caseCount': wl['caseCount'],
            'promptsSha256': psha,
            'reference': {'quant': 'BF16', 'sha256': ref_model['sha256'],
                          'passed': ref_pass, 'failed': len(ref_rows) - ref_pass,
                          'cases': [{'id': r['id'], 'passed': r['passed'], 'reason': r['reason']}
                                    for r in ref_rows]},
            'quants': {},
        }
        for name in quant_names:
            qmodel = quants[name]
            q_gen, secs = gen_and_engine(name, prepared, tag)
            try:
                cmp = outcomes.compare(prepared, ref_gen, q_gen)
            except outcomes.OutcomesError as exc:
                raise SystemExit(f'{name}: {exc}')
            summary = cmp['summary']
            rows = []
            regressions, improvements = [], []
            for r in cmp['cases']:
                div = r['firstDivergence']
                rows.append({'id': r['id'], 'class': r['class'],
                             'firstDivergence': div['position'], 'kind': div['kind']})
                item = {'id': r['id'], 'firstDivergence': div,
                        'refText': clip(r['refText']), 'quantText': clip(r['quantText']),
                        'refReason': r['refReason'], 'quantReason': r['quantReason']}
                if r['class'] == 'regression':
                    regressions.append(item)
                elif r['class'] == 'improvement':
                    improvements.append(item)
            hdr_prov = engine.provenance(_header_of(runs / f'{tag}-{name}'), args.threads,
                                         args.ngl, llama_repo=args.llama_repo,
                                         build_dir=args.build_dir, gpu=gpu)
            preset['quants'][name] = {
                'quant': name, 'sha256': qmodel['sha256'],
                'engine': hdr_prov,
                'summary': summary,
                'regressions': regressions,
                'improvements': improvements,
                'cases': rows,
            }
            oc = summary['outcomes']
            dv = summary['divergence']
            print(f"[{name}] pass {summary['quantPassed']}/{summary['cases']} "
                  f"unchanged_pass={oc['unchanged_pass']} unchanged_fail={oc['unchanged_fail']} "
                  f"regression={oc['regression']} improvement={oc['improvement']} "
                  f"identical={dv['identical']}/{summary['cases']} "
                  f"medianFirstDiv={dv['medianFirstPosition']} ({secs:.1f}s)", flush=True)
        out_presets.append(preset)

    if only:
        return
    ref_hdr = _header_of(runs / f'{Path(args.workloads[0]).stem}-BF16')
    out = {
        'format': 'quantcheck-outcomes/1',
        'createdUtc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'model': models['model'],
        'repo': models['repo'],
        'revision': models['revision'],
        'llamaCommit': models['llamaCommit'],
        'engine': engine.provenance(ref_hdr, args.threads, args.ngl, llama_repo=args.llama_repo,
                                    build_dir=args.build_dir, gpu=gpu),
        'chatTemplate': {'sha256': tinfo['templateSha256'], 'model': tinfo['modelPath'],
                         'bosToken': tinfo['bosToken'], 'eosToken': tinfo['eosToken'],
                         'enableThinkingDefault': template.DEFAULT_ENABLE_THINKING},
        'generation': {'tool': 'qc_logits gen', 'k': args.k, 'stopEog': True,
                       'greedy': True, 'answerText': 'text after the last </think>'},
        'weights': {name: {'path': q['path'], 'sha256': q['sha256'], 'bytes': q['bytes']}
                    for name, q in quants.items()},
        'expectedOrder': quant_names,
        'presets': out_presets,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
    print(f'\nwrote {out_path} ({out_path.stat().st_size} bytes)')


def _header_of(workdir):
    """JSON header of the first raw gen file under workdir (for provenance)."""
    files = sorted(Path(workdir).glob('gen.*.jsonl'))
    if not files:
        raise SystemExit(f'no gen output under {workdir}')
    with open(files[0], 'r', encoding='utf-8') as f:
        return json.loads(f.readline())


if __name__ == '__main__':
    main()
