"""Optional stock ExLlamaV3 adapter for local EXL3 safetensors checkpoints.

Detected from config.json (verified against
Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw):

    quantization_config.quant_method == "exl3"
    quantization_config.version          minimum ExLlamaV3 runtime version ("1.7.1")

Upstream API used (exllamav3 1.7.x, no trust_remote_code and no model scripts):

    Config.from_directory(path)
    Model.from_config(config)
    Cache(model, max_num_tokens=..., max_batch_size=1)
    model.load(max_chunk_size=...)          # no device -> ExLlamaV3 autosplits over CUDA GPUs
    model.prefill(ids, params) / model.forward(ids, params)
    params = {"attn_mode": "flash_attn", "cache": cache, "past_len": pos,
              "batch_shape": (1, max_num_tokens), ["recurrent_states": states]}

External Engram tables (DeepSeek-V4.1 example): set EXL3_ENGRAM_DIR or config.json
"engram_table_dir" (top-level or text_config) to a local directory of original
.safetensors shards. Files are attached with config.stc.add_tensor_files(), which is
equivalent to symlinking them into the checkpoint directory. Symlinks/copies already
in the checkpoint directory also work. Missing tables fail closed.

This module does not install or import anything until Exl3Model is constructed, and
never downloads files. It was verified against the upstream API, not on a GPU.
"""
from __future__ import annotations

import json
import os
import re
import struct
from pathlib import Path

PAGE_SIZE = 256                 # exllamav3 Cache token-page granularity
PREFILL_CHUNK = 2048            # tokens per model.prefill() call
MIN_TORCH_VERSION = (2, 6, 0)   # exllamav3 pyproject.toml
MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024
ENGRAM_DIR_ENV = "EXL3_ENGRAM_DIR"
_VERSION_RE = re.compile(r"^\s*v?(\d+(?:\.\d+)*)")


class Exl3Error(RuntimeError):
    """The checkpoint, external tables or optional CUDA runtime cannot be used."""


def _version_tuple(text, what):
    if not isinstance(text, str) or not text.strip():
        raise Exl3Error(f"{what}: version is missing")
    match = _VERSION_RE.match(text)
    if not match:
        raise Exl3Error(f"{what}: cannot parse version {text!r}")
    return tuple(int(part) for part in match.group(1).split("."))


def _version_at_least(actual, required):
    width = max(len(actual), len(required))
    actual = actual + (0,) * (width - len(actual))
    required = required + (0,) * (width - len(required))
    return actual >= required


def _read_config(model_path):
    path = Path(model_path)
    if not path.is_dir():
        raise Exl3Error(f"{path}: checkpoint directory not found")
    config_path = path / "config.json"
    try:
        with open(config_path, encoding="utf-8") as handle:
            config = json.load(handle)
    except OSError as exc:
        raise Exl3Error(f"{path}: cannot read config.json: {exc}") from None
    except ValueError as exc:
        raise Exl3Error(f"{path}: malformed config.json: {exc}") from None
    if not isinstance(config, dict):
        raise Exl3Error(f"{path}: config.json must contain an object")
    return path, config


def _quant_config(config):
    quant = config.get("quantization_config")
    if quant is None and isinstance(config.get("text_config"), dict):
        quant = config["text_config"].get("quantization_config")
    return quant


def _engram_layers(config):
    for source in (config.get("text_config"), config):
        if isinstance(source, dict):
            layers = source.get("engram_layer_ids")
            if isinstance(layers, list) and layers:
                return layers
    return []


def _engram_table_dir(config):
    quant = _quant_config(config)
    for source in (config, config.get("text_config"), quant):
        if isinstance(source, dict):
            value = source.get("engram_table_dir")
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def _vocab_size(config):
    for source in (config, config.get("text_config")):
        if isinstance(source, dict) and "vocab_size" in source:
            value = source["vocab_size"]
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
    raise Exl3Error("config.json has no valid vocab_size")


def _checkpoint_info(model_path):
    path, config = _read_config(model_path)
    quant = _quant_config(config)
    if not isinstance(quant, dict):
        raise Exl3Error(f"{path}: not an EXL3 checkpoint (no quantization_config)")
    method = quant.get("quant_method")
    if not isinstance(method, str) or method.strip().lower() != "exl3":
        raise Exl3Error(
            f"{path}: not an EXL3 checkpoint "
            f"(quantization_config.quant_method={method!r}, expected 'exl3')"
        )
    version = quant.get("version")
    if not isinstance(version, str) or not version.strip():
        raise Exl3Error(f"{path}: EXL3 config has no quantization_config.version")
    _version_tuple(version, f"{path}: quantization_config.version")
    info = {
        "quant_method": "exl3",
        "version": version.strip(),
        "codebook": quant.get("codebook"),
        "vocab_size": _vocab_size(config),
        "engram_layers": _engram_layers(config),
        "engram_table_dir": _engram_table_dir(config),
    }
    return path, config, info


def detect_exl3(model_path):
    """Return EXL3 metadata from a local checkpoint's config.json; fail closed."""
    return _checkpoint_info(model_path)[2]


def is_exl3_checkpoint(model_path):
    """True when config.json declares quantization_config.quant_method == 'exl3'."""
    try:
        detect_exl3(model_path)
        return True
    except Exl3Error:
        return False


def _safetensors_files(directory):
    files = sorted(
        path for path in Path(directory).glob("*.safetensors")
        if path.is_file()
    )
    if not files:
        raise Exl3Error(f"{directory}: no .safetensors files found")
    return files


def _safetensors_keys(path):
    try:
        with open(path, "rb") as handle:
            raw_size = handle.read(8)
            if len(raw_size) != 8:
                raise Exl3Error(f"{path}: truncated safetensors header")
            size = struct.unpack("<Q", raw_size)[0]
            if size == 0 or size > MAX_SAFETENSORS_HEADER:
                raise Exl3Error(f"{path}: invalid safetensors header size {size}")
            raw_header = handle.read(size)
            if len(raw_header) != size:
                raise Exl3Error(f"{path}: truncated safetensors header")
    except OSError as exc:
        raise Exl3Error(f"{path}: cannot read safetensors header: {exc}") from None
    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise Exl3Error(f"{path}: malformed safetensors header: {exc}") from None
    if not isinstance(header, dict):
        raise Exl3Error(f"{path}: safetensors header is not an object")
    return [key for key in header if key != "__metadata__"]


_ENGRAM_TABLE_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.engram\.embed\.weight$")


def _missing_engram_layers(files, layers):
    """Quantized projections are not enough; each Engram layer needs its embedding table."""
    if not all(isinstance(layer, int) and not isinstance(layer, bool) for layer in layers):
        raise Exl3Error(f"invalid engram_layer_ids {layers!r}")
    wanted = set(layers)
    for path in files:
        for key in _safetensors_keys(path):
            match = _ENGRAM_TABLE_RE.search(key)
            if match:
                wanted.discard(int(match.group(1)))
        if not wanted:
            break
    return sorted(wanted)


def _external_engram_files(path, config, info, checkpoint_files):
    layers = info["engram_layers"]
    if not layers:
        return []
    if not (path / "tokenizer.json").is_file():
        raise Exl3Error(
            f"{path}: Engram layers {layers} require the local tokenizer.json "
            "used by ExLlamaV3's Engram token map"
        )
    env_dir = os.environ.get(ENGRAM_DIR_ENV, "").strip()
    setting = env_dir or info["engram_table_dir"]
    external = []
    if setting:
        directory = Path(setting).expanduser()
        if not directory.is_absolute():
            directory = path / directory
        if not directory.is_dir():
            source = ENGRAM_DIR_ENV if env_dir else "engram_table_dir"
            raise Exl3Error(
                f"{path}: {source} directory not found: {directory}"
            )
        external = _safetensors_files(directory)
        if directory.resolve() == path.resolve():
            external = []
    missing = _missing_engram_layers(checkpoint_files + external, layers)
    if missing:
        hint = (
            f" in {setting!r}" if setting else
            " (set EXL3_ENGRAM_DIR or config.json engram_table_dir, or symlink/copy "
            "the original shards into the checkpoint directory)"
        )
        raise Exl3Error(
            f"{path}: Engram layers {layers} require external Engram tables; "
            f"no Engram tensors found for layers {missing}{hint}"
        )
    return external


def _load_deps():
    try:
        import torch
    except Exception as exc:
        raise Exl3Error(
            "EXL3 inference requires PyTorch with CUDA (torch>=2.6.0)"
        ) from exc
    try:
        import exllamav3
    except Exception as exc:
        raise Exl3Error(
            "EXL3 inference requires the optional stock 'exllamav3' package"
        ) from exc
    return torch, exllamav3


def _runtime_version(exl):
    version = getattr(exl, "__version__", None)
    if not isinstance(version, str) or not version.strip():
        version_mod = getattr(exl, "version", None)
        if version_mod is not None:
            version = getattr(version_mod, "__version__", None)
    if not isinstance(version, str) or not version.strip():
        try:
            from importlib.metadata import version as package_version
            version = package_version("exllamav3")
        except Exception:
            version = None
    if not isinstance(version, str) or not version.strip():
        raise Exl3Error("cannot determine the installed exllamav3 version")
    return version.strip()


def _validate_runtime(torch, exl, required_version):
    torch_version = getattr(torch, "__version__", None)
    if not _version_at_least(
        _version_tuple(torch_version, "torch"), MIN_TORCH_VERSION
    ):
        raise Exl3Error(
            f"PyTorch >= {'.'.join(map(str, MIN_TORCH_VERSION))} is required, "
            f"found {torch_version}"
        )
    exl_version = _runtime_version(exl)
    if not _version_at_least(
        _version_tuple(exl_version, "exllamav3"),
        _version_tuple(required_version, "checkpoint"),
    ):
        raise Exl3Error(
            f"checkpoint requires exllamav3 >= {required_version}, "
            f"found {exl_version}"
        )
    cuda = getattr(torch, "cuda", None)
    is_available = getattr(cuda, "is_available", None)
    if not callable(is_available) or not is_available():
        raise Exl3Error(
            "the EXL3 adapter is CUDA-only; torch.cuda.is_available() is false"
        )
    torch_build = getattr(torch, "version", None)
    if getattr(torch_build, "hip", None):
        raise Exl3Error("the EXL3 adapter is CUDA-only (ROCm/HIP build detected)")
    if not getattr(torch_build, "cuda", None):
        raise Exl3Error(
            "the EXL3 adapter requires a CUDA build of PyTorch "
            "(torch.version.cuda is empty)"
        )
    device_count = getattr(cuda, "device_count", None)
    if callable(device_count) and device_count() < 1:
        raise Exl3Error("the EXL3 adapter requires at least one CUDA device")
    return exl_version


def validate_exl3(path):
    """Check external files and the CUDA runtime before loading the reference."""
    root, config, info = _checkpoint_info(path)
    _external_engram_files(root, config, info, _safetensors_files(root))
    _validate_runtime(*_load_deps(), info['version'])


class Exl3Model:
    """Single-sequence ExLlamaV3 next-token logits adapter for an EXL3 checkpoint.

    next_logits(ids) accepts the full token prefix and returns a float32 tensor of
    shape [vocab_size]. Consecutive calls that extend the previous prefix reuse the
    KV/recurrent state; a shorter or unrelated prefix resets the cache and state.
    """

    def __init__(self, model_path: str, max_seq_len: int):
        if isinstance(max_seq_len, bool) or not isinstance(max_seq_len, int) or max_seq_len < 1:
            raise Exl3Error(f"max_seq_len must be a positive integer, got {max_seq_len!r}")
        path, config_dict, info = _checkpoint_info(model_path)
        self.model_path = str(path)
        self.max_seq_len = max_seq_len
        self._vocab_size = info["vocab_size"]
        self.checkpoint_version = info["version"]
        self._checkpoint_files = _safetensors_files(path)
        external_files = _external_engram_files(
            path, config_dict, info, self._checkpoint_files
        )

        torch, exl = _load_deps()
        self._torch = torch
        self._exl = exl
        self.version = _validate_runtime(torch, exl, self.checkpoint_version)

        config = exl.Config.from_directory(str(path))
        if external_files:
            add_files = getattr(getattr(config, "stc", None), "add_tensor_files", None)
            if not callable(add_files):
                raise Exl3Error(
                    "exllamav3 Config has no stc.add_tensor_files(); cannot attach "
                    "external Engram shards"
                )
            for file_path in external_files:
                add_files(str(file_path))
        vocab = getattr(config, "vocab_size", None)
        if not isinstance(vocab, int) or isinstance(vocab, bool) or vocab <= 0:
            raise Exl3Error(f"{path}: exllamav3 Config has no valid vocab_size")
        self._vocab_size = vocab
        self._cache_tokens = ((max_seq_len + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE
        self._model = exl.Model.from_config(config)
        self._cache = exl.Cache(
            self._model,
            max_num_tokens=self._cache_tokens,
            max_batch_size=1,
        )
        try:
            self._model.load(max_chunk_size=min(self._cache_tokens, PREFILL_CHUNK))
        except Exception as exc:
            raise Exl3Error(
                f"{path}: ExLlamaV3 failed to load the checkpoint: {exc}"
            ) from exc
        self._prefix = None
        self._logits = None
        self._states = None
        self._closed = False

    @property
    def vocab_size(self):
        return self._vocab_size

    def _params(self, past_len):
        params = {
            "attn_mode": "flash_attn",
            "cache": self._cache,
            "past_len": past_len,
            "batch_shape": (1, self._cache_tokens),
        }
        if self._states is not None:
            params["recurrent_states"] = self._states
        return params

    def _adopt_states(self, params):
        states = params.get("recurrent_states")
        if states is not None:
            self._states = states

    def _release_states(self):
        states = self._states
        self._states = None
        if not states:
            return
        for state in states:
            free = getattr(state, "free", None)
            if callable(free):
                free()
            else:
                release = getattr(self._cache, "release_state", None)
                if callable(release):
                    release(state)

    def _reset(self):
        self._release_states()
        self._prefix = None
        self._logits = None

    def _tensor(self, tokens):
        return self._torch.tensor([list(tokens)], dtype=self._torch.long)

    def _check_logits(self, logits):
        torch = self._torch
        if not torch.is_tensor(logits):
            raise Exl3Error("ExLlamaV3 model.forward returned a non-tensor")
        shape = tuple(logits.shape)
        if not shape or shape[-1] < self._vocab_size:
            raise Exl3Error(
                f"ExLlamaV3 logits shape {shape} is smaller than vocab_size "
                f"{self._vocab_size}"
            )
        if any(dim != 1 for dim in shape[:-1]):
            raise Exl3Error(
                f"ExLlamaV3 logits shape {shape} is not a single position"
            )
        # Upstream lm_head output is padded to a multiple of 128; crop the real vocab.
        cropped = logits[..., :self._vocab_size]
        return cropped.detach().reshape(self._vocab_size).to(torch.float32)

    def next_logits(self, ids):
        if self._closed:
            raise Exl3Error("Exl3Model is closed")
        if not isinstance(ids, (list, tuple)) or not ids:
            raise Exl3Error("ids must be a non-empty list of token ids")
        tokens = []
        for token in ids:
            if isinstance(token, bool) or not isinstance(token, int):
                raise Exl3Error(f"token id must be an integer, got {token!r}")
            if not 0 <= token < self._vocab_size:
                raise Exl3Error(
                    f"token id {token} out of range for vocab_size {self._vocab_size}"
                )
            tokens.append(token)
        if len(tokens) > self.max_seq_len:
            raise Exl3Error(
                f"prefix length {len(tokens)} exceeds max_seq_len {self.max_seq_len}"
            )
        if self._prefix == tokens:
            return self._logits.clone()

        try:
            if self._prefix is not None and len(tokens) > len(self._prefix) \
                    and tokens[:len(self._prefix)] == self._prefix:
                start = len(self._prefix)
            else:
                self._reset()
                start = 0

            # Everything except the last token goes through prefill, in chunks.
            end = len(tokens) - 1
            position = start
            while position < end:
                chunk = tokens[position:min(position + PREFILL_CHUNK, end)]
                params = self._params(position)
                self._model.prefill(input_ids=self._tensor(chunk), params=params)
                self._adopt_states(params)
                position += len(chunk)

            params = self._params(len(tokens) - 1)
            logits = self._model.forward(
                input_ids=self._tensor([tokens[-1]]), params=params
            )
            self._adopt_states(params)
            result = self._check_logits(logits)
        except Exl3Error:
            self._reset()
            raise
        except Exception as exc:
            self._reset()
            raise Exl3Error(f"ExLlamaV3 forward failed: {exc}") from exc

        self._prefix = tokens
        self._logits = result
        return result.clone()

    def close(self):
        if self._closed:
            return
        self._reset()
        self._closed = True
        unload = getattr(self._model, "unload", None)
        if callable(unload):
            unload()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
