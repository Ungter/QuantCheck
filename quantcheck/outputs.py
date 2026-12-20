"""Full generated outputs of a run: <run>/outputs.json (format quantcheck-outputs/1).

outputs.json keeps the complete texts of the fidelity-prompt generations (reference
and every quant on the same prompts) and of the outcome cases, without the clip of
the event stream. load_outputs() reads it fail closed; the lookup helpers return
None when the document or the entry is missing or malformed.
"""
import json
import sys
from pathlib import Path

OUTPUTS_FORMAT = 'quantcheck-outputs/1'
OUTPUTS_FILE = 'outputs.json'


def _texts(entry, quant):
    ref = entry.get('reference')
    q = (entry.get('quants') or {}).get(quant) if isinstance(entry.get('quants'), dict) else None
    if not isinstance(ref, dict) or not isinstance(q, dict):
        return None
    rtext, qtext = ref.get('text'), q.get('text')
    if not isinstance(rtext, str) or not isinstance(qtext, str):
        return None
    return rtext, qtext


def load_outputs(run_dir):
    """Read <run_dir>/outputs.json -> document, or None (fail closed).

    A missing file is not an error (older runs have none) and returns None silently;
    an unreadable file or a document with another format prints one line to stderr
    and returns None."""
    path = Path(run_dir) / OUTPUTS_FILE
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        print(f'{path}: unreadable outputs file: {exc}', file=sys.stderr)
        return None
    if not isinstance(doc, dict) or doc.get('format') != OUTPUTS_FORMAT:
        fmt = doc.get('format') if isinstance(doc, dict) else None
        print(f'{path}: unsupported outputs format {fmt!r}', file=sys.stderr)
        return None
    if not isinstance(doc.get('prompts'), list) or not isinstance(doc.get('cases'), list):
        print(f'{path}: outputs document is missing the prompts/cases lists', file=sys.stderr)
        return None
    return doc


def full_prompt_texts(doc, prompt_index, quant):
    """(reference text, quant text) of one fidelity prompt generation, or None."""
    if not isinstance(doc, dict):
        return None
    for entry in doc.get('prompts') or []:
        if isinstance(entry, dict) and entry.get('index') == prompt_index:
            return _texts(entry, quant)
    return None


def full_case_texts(doc, preset, case_id, quant):
    """(reference text, quant text) of one outcome case, or None."""
    if not isinstance(doc, dict):
        return None
    for entry in doc.get('cases') or []:
        if isinstance(entry, dict) and entry.get('preset') == preset and entry.get('id') == case_id:
            return _texts(entry, quant)
    return None


def judgement(doc, kind, ident, quant):
    """Stored reference judgement of one quant answer, or None.

    kind 'prompt': ident is the prompt index; kind 'case': ident is (preset, id).
    Returns the full stored {'tokens': [...], 'summary': {...}} or None when the
    document, entry or judgement is missing or malformed."""
    if not isinstance(doc, dict):
        return None
    if kind == 'prompt':
        entries = doc.get('prompts') or []
        match = lambda e: e.get('index') == ident          # noqa: E731
    elif kind == 'case':
        if not isinstance(ident, (tuple, list)) or len(ident) != 2:
            return None
        preset, case_id = ident
        entries = doc.get('cases') or []
        match = lambda e: e.get('preset') == preset and e.get('id') == case_id   # noqa: E731
    else:
        return None
    for entry in entries:
        if not isinstance(entry, dict) or not match(entry):
            continue
        quants = entry.get('quants')
        q = quants.get(quant) if isinstance(quants, dict) else None
        j = q.get('judgement') if isinstance(q, dict) else None
        if (isinstance(j, dict) and isinstance(j.get('tokens'), list)
                and isinstance(j.get('summary'), dict)):
            return j
        return None
    return None
