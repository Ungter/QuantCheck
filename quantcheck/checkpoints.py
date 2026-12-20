"""Local Hugging Face checkpoints. Import optional runtimes only when selected."""
from hashlib import sha256
import json
import sys
from pathlib import Path

from . import model_files


class CheckpointError(ValueError):
    """A checkpoint can't be scored or compared safely."""


def command():
    return [sys.executable, '-m', 'quantcheck.hf_logits']


def runtime_for(path):
    """Choose the engine using the checkpoint's configuration, not the repository name."""
    path = Path(path)
    if path.is_file():
        return 'llama.cpp'
    try:
        config = json.loads((path / 'config.json').read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise CheckpointError(f'{path}: cannot read checkpoint config.json: {exc}') from None
    if not isinstance(config, dict):
        raise CheckpointError(f'{path}: expected an object in config.json')
    text = config.get('text_config')
    quant = config.get('quantization_config')
    if quant is None and isinstance(text, dict):
        quant = text.get('quantization_config')
    if quant is not None and not isinstance(quant, dict):
        raise CheckpointError(f'{path}: invalid quantization_config')
    method = str((quant or {}).get('quant_method', '')).strip().lower()
    if method == 'exl3':
        return 'exllamav3'
    if method in ('exl2', 'exllamav2'):
        raise CheckpointError(f'{path}: EXL2 is not supported by the EXL3 engine')
    return 'transformers'


def tokenizer_for(path):
    """Never execute repository code or fetch a fallback tokenizer from the network."""
    path = Path(path)
    if not path.is_dir():
        raise CheckpointError(f'Checkpoint folder not found: {path}')
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise CheckpointError(f'Install the Transformers dependencies to read checkpoints: {exc}') from None
    try:
        return AutoTokenizer.from_pretrained(str(path.absolute()), local_files_only=True,
                                             trust_remote_code=False)
    except Exception as exc:
        raise CheckpointError(f'{path}: cannot load the local tokenizer without remote code: {exc}') from None


def template_info(path, tokenizer):
    template = tokenizer.chat_template
    if isinstance(template, dict):
        template = template.get('default')
    if template is not None and not isinstance(template, str):
        raise CheckpointError(f'{path}: invalid chat template')
    return {'modelPath': Path(path).as_posix(), 'template': template,
            'templateSha256': sha256(template.encode('utf-8')).hexdigest() if template else None,
            'bosToken': tokenizer.bos_token or '', 'eosToken': tokenizer.eos_token or ''}


def validate_group(reference, quants, backends, *, needs_chat):
    """Forced token ids are comparable only when they mean the same thing on both sides."""
    paths = [reference, *quants.values()]
    if not any(Path(p).is_dir() for p in paths):
        return None
    if not all(Path(p).is_dir() for p in paths):
        raise CheckpointError('Use checkpoint folders for both reference and quants, or GGUF files for both. '
                              'Mixed GGUF and checkpoint token IDs cannot be verified.')
    runtimes = {}
    for path in paths:
        model_files.model_size(path)  # also checks missing shards before launching a potentially huge reference
        runtime = runtime_for(path)
        if runtime == 'exllamav3':
            if 'cpu' in backends:
                raise CheckpointError('EXL3 requires CUDA. Choose CUDA only, not CPU or both.')
            from .exl3 import Exl3Error, validate_exl3
            try:
                validate_exl3(path)
            except Exl3Error as exc:
                raise CheckpointError(str(exc)) from None
        runtimes[str(path)] = runtime
    ref = tokenizer_for(reference)
    if needs_chat and not template_info(reference, ref)['template']:
        raise CheckpointError('The reference has no default chat template. Use raw prompt cases '
                              'and disable chat formatting, or select a chat checkpoint.')
    vocab = ref.get_vocab()
    for name, path in quants.items():
        other = tokenizer_for(path)
        if (other.get_vocab() != vocab or other.bos_token_id != ref.bos_token_id
                or other.eos_token_id != ref.eos_token_id):
            raise CheckpointError(f'{name}: tokenizer IDs differ from the reference. '
                                  'Compare checkpoints of the same base model.')
    return runtimes
