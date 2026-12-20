"""Offline tests for the optional ExLlamaV3 EXL3 adapter.

No torch, no exllamav3 and no GPU: a fake torch tensor plus a fake exllamav3
implementing the exact upstream calls used by quantcheck.exl3. The checkpoint is
a temporary config.json and minimal safetensors headers.
"""
import copy
import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quantcheck import exl3  # noqa: E402


def _shape_of(data):
    if isinstance(data, list):
        if not data:
            return (0,)
        return (len(data),) + _shape_of(data[0])
    return ()


def _flatten(data):
    if isinstance(data, list):
        out = []
        for item in data:
            out.extend(_flatten(item))
        return out
    return [data]


def _slice_last(data, stop):
    if isinstance(data, list):
        if data and isinstance(data[0], list):
            return [_slice_last(item, stop) for item in data]
        return data[:stop]
    return data


class FakeTensor:
    def __init__(self, data, shape=None, dtype=None, device="cuda:0"):
        self.data = data
        self.shape = tuple(shape) if shape is not None else _shape_of(data)
        self.dtype = dtype
        self.device = device

    @property
    def ndim(self):
        return len(self.shape)

    def numel(self):
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def detach(self):
        return self

    def clone(self):
        return FakeTensor(copy.deepcopy(self.data), self.shape, self.dtype, self.device)

    def to(self, dtype):
        return FakeTensor(copy.deepcopy(self.data), self.shape, dtype, self.device)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        flat = _flatten(self.data)
        if -1 in shape:
            known = 1
            for dim in shape:
                if dim != -1:
                    known *= dim
            shape = tuple(len(flat) // known if dim == -1 else dim for dim in shape)
        if shape == (len(flat),):
            return FakeTensor(flat, shape, self.dtype, self.device)
        raise NotImplementedError(f"fake reshape {self.shape} -> {shape}")

    def __getitem__(self, key):
        if isinstance(key, tuple) and len(key) == 2 and key[0] is Ellipsis \
                and isinstance(key[1], slice):
            stop = key[1].stop
            width = min(stop, self.shape[-1])
            return FakeTensor(
                _slice_last(self.data, stop),
                self.shape[:-1] + (width,),
                self.dtype,
                self.device,
            )
        raise NotImplementedError(f"fake getitem {key!r}")

    def tolist(self):
        return copy.deepcopy(self.data)


class FakeTorch:
    def __init__(self, version="2.6.0", cuda_version="12.4", hip=None,
                 available=True, devices=2):
        self.__version__ = version
        self.version = SimpleNamespace(cuda=cuda_version, hip=hip)
        self.cuda = SimpleNamespace(
            is_available=lambda: available,
            device_count=lambda: devices,
        )
        self.long = "long"
        self.float32 = "float32"

    def tensor(self, data, dtype=None, device=None):
        return FakeTensor(data, dtype=dtype, device=device or "cuda:0")

    def is_tensor(self, value):
        return isinstance(value, FakeTensor)


class FakeState:
    def __init__(self, cache):
        self.cache = cache
        self.freed = False
        self.position = 0

    def free(self):
        if self.freed:
            raise AssertionError("recurrent state freed twice")
        self.freed = True
        self.cache.freed_states.append(self)


class FakeCache:
    def __init__(self, model, max_num_tokens, max_batch_size=16):
        self.model = model
        self.max_num_tokens = max_num_tokens
        self.max_batch_size = max_batch_size
        self.tokens = []
        self.freed_states = []
        self.released_states = []

    def release_state(self, state):
        self.released_states.append(state)


LAST_CONFIGS = []


class FakeConfig:
    def __init__(self, directory, vocab_size, recurrent=False):
        self.directory = directory
        self.vocab_size = vocab_size
        self.recurrent = recurrent
        self.stc = SimpleNamespace(add_tensor_files=self._add_files, added=[])

    def _add_files(self, path):
        self.stc.added.append(path)

    @classmethod
    def from_directory(cls, directory):
        with open(Path(directory) / "config.json", encoding="utf-8") as handle:
            config = json.load(handle)
        vocab = config.get("vocab_size")
        if not isinstance(vocab, int):
            vocab = config.get("text_config", {}).get("vocab_size")
        instance = cls(directory, vocab, bool(config.get("_fake_recurrent", False)))
        LAST_CONFIGS.append(instance)
        return instance


class FakeModel:
    def __init__(self, config):
        self.config = config
        self.recurrent = config.recurrent
        self.load_calls = []
        self.prefill_calls = []
        self.forward_calls = []
        self.unloaded = False
        self.bad_shape = False

    @classmethod
    def from_config(cls, config):
        return cls(config)

    def load(self, **kwargs):
        self.load_calls.append(kwargs)

    def _ensure_states(self, params):
        if self.recurrent and "recurrent_states" not in params:
            params["recurrent_states"] = [FakeState(params["cache"])]
        for state in params.get("recurrent_states", []) or []:
            if state.freed:
                raise AssertionError("forward used a freed recurrent state")
            state.position = len(params["cache"].tokens)

    def _check_past(self, params):
        cache = params["cache"]
        past = params["past_len"]
        if past == 0:
            cache.tokens = []
        elif past != len(cache.tokens):
            raise AssertionError(
                f"past_len {past} does not match cached {len(cache.tokens)} tokens"
            )

    def prefill(self, input_ids, params):
        ids = input_ids.tolist()[0]
        self._check_past(params)
        params["cache"].tokens.extend(ids)
        self._ensure_states(params)
        self.prefill_calls.append((list(ids), params["past_len"]))
        return FakeTensor([0.0] * len(ids), (1, len(ids), 1), dtype="hidden")

    def forward(self, input_ids, params):
        ids = input_ids.tolist()[0]
        self._check_past(params)
        params["cache"].tokens.extend(ids)
        self._ensure_states(params)
        self.forward_calls.append((list(ids), params["past_len"]))
        tokens = params["cache"].tokens
        base = sum((index + 1) * token for index, token in enumerate(tokens)) % 97
        # Upstream lm_head is padded; the adapter must crop to vocab_size.
        row = [float(base + index) / 10.0
               for index in range(self.config.vocab_size + 5)]
        if self.bad_shape:
            return FakeTensor([row], (2, len(row)), dtype="float16")
        return FakeTensor([[row]], (1, 1, len(row)), dtype="float16")

    def unload(self):
        self.unloaded = True


def fake_exl(version="1.7.1"):
    module = SimpleNamespace()
    setattr(module, "__version__", version)
    module.Config = FakeConfig
    module.Model = FakeModel
    module.Cache = FakeCache
    return module


def write_safetensors(path, keys):
    header = {
        key: {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}
        for key in keys
    }
    raw = json.dumps(header).encode("utf-8")
    Path(path).write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0\0")


def write_checkpoint(path, *, quant_method="exl3", version="1.7.1", vocab=8,
                     engram_layers=None, engram_table_dir=None,
                     recurrent=False, safetensors=True, tensor_keys=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    quant = {"quant_method": quant_method}
    if version is not None:
        quant["version"] = version
    quant["codebook"] = "mul1"
    config = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "quantization_config": quant,
        "text_config": {"vocab_size": vocab},
    }
    if engram_layers:
        config["text_config"]["engram_layer_ids"] = engram_layers
    if engram_table_dir is not None:
        config["engram_table_dir"] = engram_table_dir
    if recurrent:
        config["_fake_recurrent"] = True
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if safetensors:
        keys = tensor_keys or ["model.embed.weight", "model.layers.0.weight"]
        write_safetensors(path / "model-00001-of-00001.safetensors", keys)
    if engram_layers:
        (path / "tokenizer.json").write_text("{}", encoding="utf-8")
    return path


class Exl3AdapterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        os.environ.pop(exl3.ENGRAM_DIR_ENV, None)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def make(self, name="model", **kwargs):
        return write_checkpoint(self.root / name, **kwargs)

    def build(self, path, max_seq_len=8, *, torch=None, exl=None, exl_version="1.7.1"):
        torch = torch or FakeTorch()
        exl = exl or fake_exl(exl_version)
        with mock.patch.object(exl3, "_load_deps", return_value=(torch, exl)):
            model = exl3.Exl3Model(str(path), max_seq_len)
        return model, torch, exl

    def assert_init_error(self, path, pattern, *, torch=None, exl=None,
                          exl_version="1.7.1", max_seq_len=8):
        torch = torch or FakeTorch()
        exl = exl or fake_exl(exl_version)
        with mock.patch.object(exl3, "_load_deps", return_value=(torch, exl)):
            with self.assertRaisesRegex(exl3.Exl3Error, pattern):
                exl3.Exl3Model(str(path), max_seq_len)

    # -- config detection and fail-closed checks ---------------------------------

    def test_detect_exl3_from_config(self):
        path = self.make(engram_layers=[1, 14], engram_table_dir="engram")
        info = exl3.detect_exl3(path)
        self.assertEqual(info["quant_method"], "exl3")
        self.assertEqual(info["version"], "1.7.1")
        self.assertEqual(info["codebook"], "mul1")
        self.assertEqual(info["vocab_size"], 8)
        self.assertEqual(info["engram_layers"], [1, 14])
        self.assertEqual(info["engram_table_dir"], "engram")
        self.assertTrue(exl3.is_exl3_checkpoint(path))

    def test_non_exl3_and_missing_config_fail_closed(self):
        path = self.make("fp8", quant_method="fp8")
        self.assertFalse(exl3.is_exl3_checkpoint(path))
        with self.assertRaisesRegex(exl3.Exl3Error, "not an EXL3 checkpoint"):
            exl3.detect_exl3(path)
        with self.assertRaisesRegex(exl3.Exl3Error, "checkpoint directory not found"):
            exl3.detect_exl3(self.root / "missing")
        no_version = self.make("noversion", version=None)
        with self.assertRaisesRegex(exl3.Exl3Error, "quantization_config.version"):
            exl3.detect_exl3(no_version)
        self.assert_init_error(self.make("noshards", safetensors=False),
                               r"no \.safetensors files")

    def test_missing_or_incompatible_runtime_fails_closed(self):
        path = self.make()
        with mock.patch.object(exl3, "_load_deps",
                               side_effect=exl3.Exl3Error("requires PyTorch")):
            with self.assertRaisesRegex(exl3.Exl3Error, "requires PyTorch"):
                exl3.Exl3Model(str(path), 8)
        self.assert_init_error(path, "PyTorch >=", torch=FakeTorch(version="2.5.9"))
        self.assert_init_error(path, "CUDA-only", torch=FakeTorch(available=False))
        self.assert_init_error(path, "CUDA build", torch=FakeTorch(cuda_version=None))
        self.assert_init_error(path, "CUDA-only", torch=FakeTorch(hip="6.0"))
        self.assert_init_error(path, "at least one CUDA device",
                               torch=FakeTorch(devices=0))
        self.assert_init_error(path, r"requires exllamav3 >= 1\.7\.1",
                               exl_version="1.7.0")

    def test_loads_with_cache_and_autosplit_and_exposes_api(self):
        path = self.make(vocab=12)
        model, torch, _ = self.build(path, max_seq_len=300)
        self.assertEqual(model.vocab_size, 12)
        self.assertEqual(model.version, "1.7.1")
        self.assertEqual(model.checkpoint_version, "1.7.1")
        self.assertEqual(model._cache.max_num_tokens, 512)   # rounded to PAGE_SIZE
        self.assertEqual(model._cache.max_batch_size, 1)
        self.assertEqual(len(model._model.load_calls), 1)
        self.assertNotIn("device", model._model.load_calls[0])  # let ExLlamaV3 autosplit
        self.assertEqual(model._model.load_calls[0]["max_chunk_size"], 512)
        self.assertEqual(torch.cuda.device_count(), 2)

    # -- prefix cache, recurrent state and reset ---------------------------------

    def test_next_logits_reuses_prefix_and_resets_on_unrelated_input(self):
        path = self.make(vocab=10, recurrent=True)
        model, _, _ = self.build(path, max_seq_len=8)
        fake_model = model._model

        out = model.next_logits([1, 2, 3])
        self.assertEqual(fake_model.prefill_calls, [([1, 2], 0)])
        self.assertEqual(fake_model.forward_calls, [([3], 2)])
        self.assertEqual(tuple(out.shape), (10,))
        self.assertEqual(out.dtype, "float32")
        state1 = model._states[0]
        self.assertFalse(state1.freed)

        same = model.next_logits([1, 2, 3])
        self.assertEqual(len(fake_model.prefill_calls), 1)
        self.assertEqual(len(fake_model.forward_calls), 1)
        self.assertEqual(same.tolist(), out.tolist())
        self.assertIsNot(same, out)

        model.next_logits([1, 2, 3, 4])
        self.assertEqual(len(fake_model.prefill_calls), 1)
        self.assertEqual(fake_model.forward_calls[-1], ([4], 3))
        self.assertIs(model._states[0], state1)

        model.next_logits([1, 2, 3, 4, 5, 6])
        self.assertEqual(fake_model.prefill_calls[-1], ([5], 4))
        self.assertEqual(fake_model.forward_calls[-1], ([6], 5))

        # Unrelated prefix: release recurrent state, start at past_len=0.
        model.next_logits([7])
        self.assertTrue(state1.freed)
        self.assertEqual(fake_model.forward_calls[-1], ([7], 0))
        self.assertEqual(len(fake_model.prefill_calls), 2)
        state2 = model._states[0]
        self.assertIsNot(state2, state1)

        model.next_logits([7, 8])
        self.assertEqual(fake_model.forward_calls[-1], ([8], 1))
        state3 = model._states[0]
        # Shorter, non-extension prefix also resets.
        model.next_logits([7])
        self.assertTrue(state3.freed)
        self.assertEqual(fake_model.forward_calls[-1], ([7], 0))

    def test_chunked_prefill_and_invalid_ids(self):
        path = self.make(vocab=10)
        model, _, _ = self.build(path, max_seq_len=6)
        fake_model = model._model
        with mock.patch.object(exl3, "PREFILL_CHUNK", 2):
            model.next_logits([1, 2, 3, 4, 5, 6])
        self.assertEqual(fake_model.prefill_calls,
                         [([1, 2], 0), ([3, 4], 2), ([5], 4)])
        self.assertEqual(fake_model.forward_calls, [([6], 5)])

        for bad in ([], [1, True], [-1], [10], [1] * 7):
            with self.assertRaises(exl3.Exl3Error):
                model.next_logits(bad)
        with self.assertRaisesRegex(exl3.Exl3Error, "non-empty"):
            model.next_logits("123")

    def test_bad_logits_shape_fails_closed_and_resets(self):
        path = self.make(vocab=8, recurrent=True)
        model, _, _ = self.build(path, max_seq_len=4)
        fake_model = model._model
        fake_model.bad_shape = True
        with self.assertRaisesRegex(exl3.Exl3Error, "not a single position"):
            model.next_logits([1, 2])
        self.assertIsNone(model._prefix)
        self.assertIsNone(model._states)
        self.assertTrue(model._cache.freed_states)

    def test_close_releases_state_and_unloads(self):
        path = self.make(vocab=8, recurrent=True)
        model, _, _ = self.build(path, max_seq_len=4)
        model.next_logits([1, 2])
        state = model._states[0]
        model.close()
        self.assertTrue(state.freed)
        self.assertTrue(model._model.unloaded)
        model.close()  # idempotent
        with self.assertRaisesRegex(exl3.Exl3Error, "closed"):
            model.next_logits([1])

    # -- external Engram tables ---------------------------------------------------

    def test_engram_tables_required_and_local_shards_attached(self):
        path = self.make("engram", vocab=8, engram_layers=[1, 14])
        self.assert_init_error(path, "EXL3_ENGRAM_DIR")

        tables = self.root / "tables"
        tables.mkdir()
        shard1 = tables / "model-00047-of-00048.safetensors"
        shard2 = tables / "model-00048-of-00048.safetensors"
        write_safetensors(shard1, ["model.layers.1.engram.embed.weight"])
        write_safetensors(shard2, ["model.layers.14.engram.embed.weight"])

        configured = self.make("configured", vocab=8, engram_layers=[1, 14],
                               engram_table_dir=str(tables))
        model, _, _ = self.build(configured)
        self.assertEqual(model._model.config.stc.added, [str(shard1), str(shard2)])

        env_tables = self.root / "env_tables"
        env_tables.mkdir()
        env_shard = env_tables / "shard.safetensors"
        write_safetensors(env_shard, ["model.layers.1.engram.embed.weight",
                                      "model.layers.14.engram.embed.weight"])
        env_model_path = self.make("env", vocab=8, engram_layers=[1, 14],
                                   engram_table_dir="does-not-exist")
        with mock.patch.dict(os.environ, {exl3.ENGRAM_DIR_ENV: str(env_tables)}):
            model, _, _ = self.build(env_model_path)
        self.assertEqual(model._model.config.stc.added, [str(env_shard)])

    def test_engram_errors_and_in_checkpoint_shards(self):
        path = self.make("engram", vocab=8, engram_layers=[1, 14])
        missing = self.root / "missing"
        with mock.patch.dict(os.environ, {exl3.ENGRAM_DIR_ENV: str(missing)}):
            self.assert_init_error(path, "directory not found")
        empty = self.root / "empty"
        empty.mkdir()
        with mock.patch.dict(os.environ, {exl3.ENGRAM_DIR_ENV: str(empty)}):
            self.assert_init_error(path, r"no \.safetensors files")
        wrong = self.root / "wrong"
        wrong.mkdir()
        write_safetensors(wrong / "shard.safetensors", ["model.embed.weight"])
        with mock.patch.dict(os.environ, {exl3.ENGRAM_DIR_ENV: str(wrong)}):
            self.assert_init_error(path, "no Engram tensors found")

        (path / "tokenizer.json").unlink()
        self.assert_init_error(path, "tokenizer.json")

        inline = self.make("inline", vocab=8, engram_layers=[1, 14],
                           tensor_keys=["model.layers.1.engram.embed.weight",
                                        "model.layers.14.engram.embed.weight"])
        model, _, _ = self.build(inline)
        self.assertEqual(model._model.config.stc.added, [])
        projections = self.make("projections", vocab=8, engram_layers=[1, 14],
                                tensor_keys=["model.layers.1.engram.q_weight",
                                             "model.layers.14.engram.q_weight"])
        self.assert_init_error(projections, r"no Engram tensors found for layers \[1, 14\]")


if __name__ == "__main__":
    unittest.main()
