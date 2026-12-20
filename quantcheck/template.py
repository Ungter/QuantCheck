"""Render chat workloads through a GGUF's own chat template.

The template comes from the GGUF metadata (`tokenizer.chat_template`, read by
gguf_meta.py) and is rendered with jinja2, the same way Hugging Face's
apply_chat_template does (trim_blocks, lstrip_blocks, keep_trailing_newline).
Tools and messages go through the template unchanged, so the model sees the
exact prompt its authors designed (for LFM3: <tools> in the system prompt and
<tool_call>/<function=>/<parameter=> syntax). Everything fails closed.
"""
import hashlib
from pathlib import Path

import jinja2
import jinja2.ext
import jinja2.nodes
from jinja2.sandbox import ImmutableSandboxedEnvironment

from . import gguf_meta

DEFAULT_ENABLE_THINKING = False
ALLOWED_ROLES = ('system', 'user', 'assistant', 'tool')
_TEMPLATE_KEYS = ('tokenizer.chat_template', 'tokenizer.ggml.tokens',
                  'tokenizer.ggml.bos_token_id', 'tokenizer.ggml.eos_token_id')


class TemplateError(RuntimeError):
    """The template is missing or failed to render the case."""


def load_chat_template(model_path):
    """Read the default template and special tokens without importing repository code."""
    if Path(model_path).is_dir():
        from .checkpoints import template_info, tokenizer_for
        return template_info(model_path, tokenizer_for(model_path))
    try:
        meta = gguf_meta.read_metadata(model_path, _TEMPLATE_KEYS)
    except gguf_meta.GgufError as exc:
        raise TemplateError(str(exc)) from None
    template = meta.get('tokenizer.chat_template')
    if not isinstance(template, str) or not template.strip():
        raise TemplateError(f'{model_path}: GGUF has no tokenizer.chat_template')
    tokens = meta.get('tokenizer.ggml.tokens')
    if not isinstance(tokens, list):
        tokens = []

    def tok_str(key):
        idx = meta.get(key)
        if isinstance(idx, int) and 0 <= idx < len(tokens) and isinstance(tokens[idx], str):
            return tokens[idx]
        return ''

    return {
        'modelPath': str(model_path).replace('\\', '/'),
        'template': template,
        'templateSha256': hashlib.sha256(template.encode('utf-8')).hexdigest(),
        'bosToken': tok_str('tokenizer.ggml.bos_token_id'),
        'eosToken': tok_str('tokenizer.ggml.eos_token_id'),
    }


class _GenerationBlock(jinja2.ext.Extension):
    """Hugging Face's `{% generation %}...{% endgeneration %}` marker: render as-is.

    transformers registers this block tag to track assistant spans; the GGUF
    copy of the LFM3 template uses it around the assistant message body. Jinja2
    itself does not know the tag, so we register a pass-through block."""
    tags = {'generation'}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(['name:endgeneration'], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method('_render'), [], [], body).set_lineno(lineno)

    def _render(self, caller=None):
        return caller()


def _env():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        keep_trailing_newline=True, extensions=[_GenerationBlock])
    env.globals['raise_exception'] = _raise_exception
    return env


def _raise_exception(message):
    raise TemplateError(f'chat template: {message}')


def validate_messages(messages):
    if not isinstance(messages, list) or not messages:
        raise TemplateError('messages must be a non-empty list')
    out = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or set(m) - {'role', 'content'}:
            raise TemplateError(f'messages[{i}]: expected {{"role","content"}}')
        if m.get('role') not in ALLOWED_ROLES:
            raise TemplateError(f"messages[{i}]: role {m.get('role')!r} not in {ALLOWED_ROLES}")
        if not isinstance(m.get('content'), str):
            raise TemplateError(f'messages[{i}]: content must be a string')
        out.append({'role': m['role'], 'content': m['content']})
    return out


def render_chat(template, messages, tools=None, *, bos_token='', eos_token='',
                enable_thinking=DEFAULT_ENABLE_THINKING, add_generation_prompt=True):
    """Render messages (+ optional tool schemas) with the GGUF chat template."""
    if not isinstance(template, str) or not template.strip():
        raise TemplateError('empty chat template')
    msgs = validate_messages(messages)
    if tools is not None and not isinstance(tools, list):
        raise TemplateError('tools must be a list of tool schemas')
    ctx = {
        'messages': msgs,
        'tools': tools or None,
        'bos_token': bos_token,
        'eos_token': eos_token,
        'add_generation_prompt': bool(add_generation_prompt),
        'enable_thinking': bool(enable_thinking),
        'preserve_thinking': False,
    }
    try:
        out = _env().from_string(template).render(**ctx)
    except TemplateError:
        raise
    except jinja2.TemplateError as exc:
        raise TemplateError(f'chat template failed: {exc}') from None
    if not isinstance(out, str) or not out:
        raise TemplateError('chat template rendered an empty prompt')
    return out


def render_case(info, case):
    """Workload case -> (kind, prompt text). kind is 'raw' or 'chat'."""
    if not isinstance(info, dict) or 'template' not in info:
        raise TemplateError('missing template info')
    if 'prompt' in case:
        if not isinstance(case['prompt'], str) or not case['prompt']:
            raise TemplateError(f"case {case.get('id')}: empty raw prompt")
        return 'raw', case['prompt']
    if 'messages' not in case:
        raise TemplateError(f"case {case.get('id')}: needs messages or prompt")
    text = render_chat(info['template'], case['messages'], case.get('tools'),
                       bos_token=info.get('bosToken', ''), eos_token=info.get('eosToken', ''),
                       enable_thinking=case.get('enable_thinking', DEFAULT_ENABLE_THINKING))
    return 'chat', text
