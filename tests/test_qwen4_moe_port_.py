"""Port of the vcruz CUDA fork's Qwen4-MoE CPU tests (config-parse + n-gram golden), adapted to this tree.

PROVENANCE: vcruz305/exllamav3 @ 63dc3d4651be74e84aceb502aa50ea44a39c2899, tests/qwen4_moe/ --
test_config_parse_cpu.py + test_ngram_codec_golden_cpu.py + test_ngram_source_cpu.py (and _stubs.py),
ported 2026-12-11. All expected values and the golden vectors (tests/fixtures/qwen4_moe_port/,
written by the fork's tools/make_sage_golden.py from sage_exl3.qwen4_35b_a3b) are VERBATIM from the
fork; both the 128-wide (qwen4_moe) and 160-wide (Flash-Next) golden cases are kept. Only harness
bits were adapted: the fork's _stubs module is installed inline below, and fixture paths point at
tests/fixtures/qwen4_moe_port/. The trailing '_' marks this file GPU-free.
"""

import hashlib
import json
import os
import shutil

import numpy as np
import pytest
import torch
from safetensors.torch import save_file


# --- fork tests/qwen4_moe/_stubs.py, inlined (CPU-only import shims) ---------------------------------------------
# exllamav3 imports its compiled extension (``exllamav3.ext``) and ``triton`` while the package is being imported.
# Without CUDA the extension cannot be built, and the code under test (config parsing, the n-gram codec and hash
# reference, the GDN norm's torch path) never calls into it. So on a CPU-only host, ``exllamav3.ext`` is stubbed,
# and ``triton`` is stubbed only when it is not importable. On a CUDA host nothing is stubbed, so a missing real
# module fails loudly.

import importlib.util
import sys
import types


class _Sink:
    """Attribute and call sink: module-level references resolve; calls return another sink."""

    def __getattr__(self, name):
        return _sink_attr(name)

    def __call__(self, *args, **kwargs):
        return _Sink()

    def __iter__(self):
        return iter(())


def _sink_attr(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return _Sink()


def _identity_decorator(*args, **kwargs):
    # @triton.jit and @triton.autotune(...) are both identity decorators for import purposes
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda fn: fn


def _stub_module(name, attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    setattr(mod, "__getattr__", _sink_attr)  # PEP 562 module __getattr__
    return mod

def _absent(name):
    # sys.modules first: find_spec() raises for a stand-in that was installed without a __spec__
    return name not in sys.modules and importlib.util.find_spec(name) is None


def _install_stubs():
    """Install the stand-ins this host needs. Returns the names installed (for the test receipt)."""
    installed = []
    if not torch.cuda.is_available() and "exllamav3.ext" not in sys.modules:
        sys.modules["exllamav3.ext"] = _stub_module("exllamav3.ext", {"exllamav3_ext": _Sink()})
        installed.append("exllamav3.ext")
    if _absent("triton"):
        language = _stub_module("triton.language", {})
        sys.modules["triton"] = _stub_module("triton", {"jit": _identity_decorator,
                                                        "autotune": _identity_decorator, "language": language})
        sys.modules["triton.language"] = language
        installed.append("triton")
    return installed


_install_stubs()  # CPU hosts have no exllamav3_ext / triton; see the stub block above

from exllamav3.architecture.architectures import ARCHITECTURES  # noqa: E402
from exllamav3.architecture.qwen4_exp import Qwen4ExpConfig, Qwen4ExpModel  # noqa: E402
from exllamav3.architecture.qwen4_moe import Qwen4MoeConfig, Qwen4MoeModel  # noqa: E402
from exllamav3.conversion.ngram import NgramSource, NgramTableReader  # noqa: E402
from exllamav3.modules.quant.exl3_lib.ngram_codec import (  # noqa: E402
    ROW_DIM, check_row_dim, dequant_rows, mul1_codebook, pack_rows, ring_dim, unpack_rows, words_per_row,
)

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures", "qwen4_moe_port")
FIXTURE = os.path.join(FIXTURES, "Qwen4-35B-A3B.config.json")
GOLD = np.load(os.path.join(FIXTURES, "sage_golden.npz"))
CASES = [(128, 5), (128, 3), (160, 5)]  # (row_dim, K)
PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
pytestmark = pytest.mark.nogpu
CPU = torch.device("cpu")


# --- fork test_config_parse_cpu.py ---------------------------------------------------------------------------------
"""Qwen4MoeConfig parses the pinned Qwen/Qwen4-35B-A3B config.json, and the architecture is registered (CPU only)."""


@pytest.fixture
def model_dir(tmp_path):
    shutil.copy(FIXTURE, tmp_path / "config.json")
    return str(tmp_path)


def _raw():
    with open(FIXTURE, encoding="utf8") as f:
        return json.load(f)


def test_architecture_registered_and_qwen4_exp_untouched():
    moe = ARCHITECTURES["Qwen4MoeForConditionalGeneration"]
    assert moe["config_class"] is Qwen4MoeConfig
    assert moe["model_class"] is Qwen4MoeModel
    assert ARCHITECTURES["Qwen4ExpForConditionalGeneration"]["model_class"] is Qwen4ExpModel
    assert Qwen4ExpConfig.text_model_class() is Qwen4ExpModel
    assert Qwen4MoeConfig.text_model_class() is Qwen4MoeModel


def test_text_geometry(model_dir):
    c = Qwen4MoeConfig(model_dir)
    assert c.architecture == "Qwen4MoeForConditionalGeneration"
    expected = dict(
        hidden_size=2048, num_hidden_layers=40, num_q_heads=16, num_kv_heads=2, head_dim=256,
        linear_num_key_heads=16, linear_num_value_heads=32, linear_key_head_dim=128,
        linear_value_head_dim=128, linear_conv_kernel_dim=4, full_attention_interval=4,
        num_experts=256, num_experts_per_tok=8, moe_intermediate_size=512,
        shared_expert_intermediate_size=512, hc_mult=4, vocab_size=248320,
        max_position_embeddings=1048576, rms_norm_eps=1e-6, output_gate_type="sigmoid",
        image_token_id=248056,
    )
    for name, value in expected.items():
        assert getattr(c, name) == value, name


def test_layer_types_are_the_full_attention_every_fourth_layer(model_dir):
    c = Qwen4MoeConfig(model_dir)
    want = ["full_attention" if i % 4 == 3 else "linear_attention" for i in range(40)]
    assert list(c.layer_types) == want
    assert list(c.layer_types) == _raw()["text_config"]["layer_types"]
    full = [i for i, t in enumerate(c.layer_types) if t == "full_attention"]
    assert full == [3, 7, 11, 15, 19, 23, 27, 31, 35, 39]


def test_qsa_indexer_fields(model_dir):
    # The task brief said index_n_heads=32. The pinned config says indexer_n_heads=4; the config wins.
    c = Qwen4MoeConfig(model_dir)
    assert c.indexer_n_heads == 4
    assert c.indexer_kv_heads == 1
    assert c.indexer_head_dim == 128
    assert c.indexer_budget == 2048
    assert c.indexer_compress_ratio == 4


def test_ple_and_ngram_fields(model_dir):
    c = Qwen4MoeConfig(model_dir)
    assert c.ple_layer_ids == [2]  # 1-based: decoder layer index 1
    assert c.ple_embed_dim == 2048
    assert c.ple_conv_kernel_size == 4
    assert c.ngram_size == 3
    assert c.heads_per_ngram == 8
    assert c.ple_eos_token_id == 248044
    # the n-gram row width is ple_embed_dim / heads: 2048 / 16 = 128 for qwen4_moe
    heads = (c.ngram_size - 1) * c.heads_per_ngram
    assert c.ple_embed_dim // heads == 128


def test_mtp_and_vision(model_dir):
    c = Qwen4MoeConfig(model_dir)
    assert c.mtp_num_hidden_layers == 1
    raw = _raw()["text_config"]
    assert raw["mtp"]["layer_types"] == ["full_attention"]
    assert raw["mtp_num_hidden_layers"] == 1
    v = _raw()["vision_config"]
    assert (v["depth"], v["out_hidden_size"], v["hidden_size"], v["spatial_merge_size"],
            v["temporal_patch_size"], v["deepstack_visual_indexes"]) == (27, 2048, 1152, 2, 2, [])


def test_wrong_architecture_is_rejected(model_dir, tmp_path):
    # Config.__init__ asserts the architecture string: the two families must not accept each other
    with pytest.raises(AssertionError):
        Qwen4ExpConfig(model_dir)
    other = tmp_path / "flash"
    other.mkdir()
    raw = _raw()
    raw["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    with open(other / "config.json", "w", encoding="utf8") as f:
        json.dump(raw, f)
    with pytest.raises(AssertionError):
        Qwen4MoeConfig(str(other))


# --- fork test_ngram_codec_golden_cpu.py ---------------------------------------------------------------------------
"""N-gram codec, hash and gated-norm parity against the SAGE-EXL3 reference (CPU only).

Expected values come from tests/qwen4_moe/fixtures/sage_golden.npz, which tools/make_sage_golden.py writes from
sage_exl3.qwen4_35b_a3b (ngram.py, forward.py). Comparisons are bit-exact on the integer and fp16 outputs.
"""


def _packed(dim, k):
    return torch.from_numpy(GOLD[f"d{dim}k{k}_packed"].astype(np.int16))


def _bias(dim, k):
    return torch.from_numpy(GOLD[f"d{dim}k{k}_bias"].astype(np.int16)).view(torch.float16)


@pytest.mark.parametrize("dim,k", CASES)
def test_codebook_matches_sage_table_bit_for_bit(dim, k):
    table = mul1_codebook(CPU).numpy()
    assert hashlib.sha256(np.ascontiguousarray(table).tobytes()).hexdigest() == str(GOLD["codebook_sha256"])


@pytest.mark.parametrize("dim,k", CASES)
def test_unpack_states_match_sage(dim, k):
    packed = _packed(dim, k)
    states, scales = unpack_rows(packed, k)
    assert np.array_equal(states.numpy(), GOLD[f"d{dim}k{k}_states"])
    assert torch.equal(scales.view(torch.int16), packed[:, 0])


@pytest.mark.parametrize("dim,k", CASES)
def test_pack_rows_reproduces_sage_words(dim, k):
    # encoder side: the codec's pack must emit SAGE's exact u16 words for the same decoded states
    packed = _packed(dim, k)
    states, scales = unpack_rows(packed, k)
    repacked = pack_rows(states, scales, k)
    assert torch.equal(repacked, packed)


@pytest.mark.parametrize("dim,k", CASES)
def test_dequant_rows_bit_exact_vs_sage_dequant_ngram_rows(dim, k):
    packed = _packed(dim, k)
    ids = torch.from_numpy(GOLD[f"d{dim}k{k}_ids"])
    bias = _bias(dim, k)
    # the torch codec returns fp32; SAGE's reference returns fp16 (one final round to nearest even)
    out = dequant_rows(packed, k, mul1_codebook(CPU), bias.float()[ids]).half()
    assert np.array_equal(out.view(torch.int16).numpy(), GOLD[f"d{dim}k{k}_out"])


@pytest.mark.parametrize("dim,k", CASES)
def test_row_words_and_ring_width_agree(dim, k):
    words = GOLD[f"d{dim}k{k}_packed"].shape[1]
    assert words == words_per_row(k, dim)
    assert ring_dim(words, k) == dim


def test_flash_next_default_is_kept():
    assert ROW_DIM == 160
    assert words_per_row(5) == 1 + 160 * 5 // 16 == 51


@pytest.mark.parametrize("dim,k,ok", [
    (128, 5, True), (160, 5, True), (256, 8, True), (128, 1, True),
    (130, 5, False), (8, 2, False), (272, 5, False), (128, 0, False), (128, 9, False),
])
def test_check_row_dim_accepts_only_decodable_rings(dim, k, ok):
    if ok:
        check_row_dim(dim, k)
    else:
        with pytest.raises(ValueError):
            check_row_dim(dim, k)


# --- n-gram hash (ple_hash_row_ids / ngram_head_params) ----------------------------------------------------------

def test_head_params_for_the_qwen4_config():
    sizes = GOLD["head_sizes"]
    offs = GOLD["head_offsets"]
    assert sizes.shape == (16,) and offs.shape == (16,)
    assert int(GOLD["total_vocab_size"]) == 160_003_086
    assert int(GOLD["padded_vocab_size"]) == 160_003_584 == 128 * 1_250_028
    assert np.array_equal(offs, np.concatenate([[0], np.cumsum(sizes)[:-1]]))
    assert (sizes > 10_000_000).all() and (sizes < 10_000_400).all()


def test_hash_row_ids_match_sage_including_eos_segments():
    from exllamav3.modules.ngram_embedding import NGramEmbedding

    eos = int(GOLD["eos_token_id"])
    emb = NGramEmbedding(
        config = None, key = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding",
        ngram_size = int(GOLD["ngram_size"]), heads_per_ngram = int(GOLD["heads_per_ngram"]),
        ple_embed_dim = 2048, eos_token_id = eos,
    )
    assert emb.head_dim == 128 and emb.num_heads == 16
    emb.layer_multipliers = torch.from_numpy(GOLD["multipliers"])
    emb.head_offsets = torch.from_numpy(GOLD["head_offsets"])
    emb.head_vocab_sizes = torch.from_numpy(GOLD["head_sizes"])
    ids = torch.from_numpy(GOLD["hash_input_ids"])
    history = torch.cat([torch.full((ids.shape[0], emb.context_len), eos, dtype = torch.long), ids], dim = 1)
    got = emb.compute_ngram_ids(history, ids.shape[1]).numpy()
    assert np.array_equal(got, GOLD["hash_row_ids"])


def test_embedding_row_width_follows_ple_embed_dim():
    from exllamav3.modules.ngram_embedding import NGramEmbedding

    for ple_dim, width in ((2048, 128), (2560, 160)):
        emb = NGramEmbedding(config = None, key = "x", ngram_size = 3, heads_per_ngram = 8,
                             ple_embed_dim = ple_dim, eos_token_id = 248044)
        assert emb.head_dim == width


class _FakeTable:
    def __init__(self, num_rows, row_words):
        self.num_rows = num_rows
        self.row_words = row_words
        self.on_disk = True


@pytest.mark.parametrize("ple_dim,row_words,K", [(2048, 41, 5), (2560, 51, 5), (2048, 25, 3)])
def test_set_table_derives_K_from_the_row_width(ple_dim, row_words, K):
    from exllamav3.modules.ngram_embedding import NGramEmbedding

    emb = NGramEmbedding(config = None, key = "x", ngram_size = 3, heads_per_ngram = 8,
                         ple_embed_dim = ple_dim, eos_token_id = 248044)
    dim = ple_dim // 16
    emb._set_table(_FakeTable(160_003_584, row_words), quantized = True)
    assert emb.K == K and emb.head_dim == dim
    assert emb.weights_numel() == 160_003_584 * dim


def test_set_table_rejects_a_row_width_that_does_not_match_the_head_width():
    from exllamav3.modules.ngram_embedding import NGramEmbedding

    emb = NGramEmbedding(config = None, key = "x", ngram_size = 3, heads_per_ngram = 8,
                         ple_embed_dim = 2048, eos_token_id = 248044)
    with pytest.raises(AssertionError):
        emb._set_table(_FakeTable(10, 51), quantized = True)  # 51 words = 160-wide rows, not 128


# --- fork test_ngram_source_cpu.py ---------------------------------------------------------------------------------
"""Converter and reader row width: the source table's width, and a quantized table's header (CPU only).

These write small safetensors files in the layouts the converter reads and writes, and check that the row width comes
from the file (not from a Flash-Next constant), for both 128 (qwen4_moe) and 160 (Flash-Next) wide tables.
"""


def _write_source(model_dir, dim, rows_per_shard=4, shards=2):
    tensors = {}
    for s in range(shards):
        tensors[f"{PREFIX}.shard_{s}.weight"] = torch.randn(rows_per_shard, dim).to(torch.bfloat16)
    base = "model.language_model.layers.1.ple.ple_embedding"
    tensors[f"{base}.ngram_heads_offsets"] = torch.arange(16, dtype=torch.int64)
    tensors[f"{base}.ngram_heads_vocab_sizes"] = torch.full((16,), 3, dtype=torch.int64)
    tensors[f"{base}.layer_multipliers"] = torch.tensor([3, 5, 7], dtype=torch.int64)
    name = "model-00001-of-00001.safetensors"
    save_file(tensors, os.path.join(model_dir, name))
    index = {"metadata": {}, "weight_map": {k: name for k in tensors}}
    with open(os.path.join(model_dir, "model.safetensors.index.json"), "w", encoding="utf8") as f:
        json.dump(index, f)


@pytest.mark.parametrize("dim", [128, 160])
def test_source_row_width_comes_from_the_shards(tmp_path, dim):
    _write_source(str(tmp_path), dim)
    src = NgramSource(str(tmp_path))
    assert src.row_dim == dim
    assert src.num_rows == 2 * 4
    assert src.num_heads == 16
    assert src.rows_per_shard == 4


def test_source_rejects_a_width_the_decoder_cannot_run(tmp_path):
    _write_source(str(tmp_path), 130)
    with pytest.raises(ValueError):
        NgramSource(str(tmp_path))


def _write_table(path, packed_by_shard, dim, K, metadata_row_dim=True):
    tensors = {}
    for s, packed in enumerate(packed_by_shard):
        tensors[f"{PREFIX}.shard_{s}.trellis"] = packed.contiguous()
    tensors[f"{PREFIX}.head_bias"] = torch.zeros(16, dim, dtype=torch.float16)
    tensors[f"{PREFIX}.head_offsets"] = torch.arange(16, dtype=torch.int64)
    tensors[f"{PREFIX}.head_vocab_sizes"] = torch.full((16,), 3, dtype=torch.int64)
    tensors[f"{PREFIX}.layer_multipliers"] = torch.tensor([3, 5, 7], dtype=torch.int64)
    meta = {"format": "exl3_ngram_trellis", "codebook": "mul1", "K": str(K), "version": "1",
            "rows": str(sum(p.shape[0] for p in packed_by_shard)),
            "shard_rows": str(packed_by_shard[0].shape[0])}
    if metadata_row_dim:
        meta["row_dim"] = str(dim)
    save_file(tensors, path, metadata=meta)


@pytest.mark.parametrize("dim,K", [(128, 5), (160, 5)])
def test_reader_serves_packed_rows_and_takes_the_width_from_the_header(tmp_path, dim, K):
    words = words_per_row(K, dim)
    gen = torch.Generator().manual_seed(dim + K)
    rows = [torch.randint(-32768, 32767, (4, words), generator=gen, dtype=torch.int32).to(torch.int16)
            for _ in range(2)]
    path = str(tmp_path / "ngram_embedding.safetensors")
    _write_table(path, rows, dim, K)
    reader = NgramTableReader(path)
    try:
        assert reader.K == K and reader.row_dim == dim
        assert reader.num_rows == 8 and reader.row_words == words
        want = torch.cat(rows)
        got = reader.read_rows_packed(torch.tensor([0, 3, 4, 7]))
        assert torch.equal(got, want[[0, 3, 4, 7]])
    finally:
        reader.close()


def test_reader_derives_the_width_when_the_header_has_none(tmp_path):
    dim, K = 128, 5
    rows = [torch.zeros((4, words_per_row(K, dim)), dtype=torch.int16)]
    path = str(tmp_path / "ngram_embedding.safetensors")
    _write_table(path, rows, dim, K, metadata_row_dim=False)
    reader = NgramTableReader(path)
    try:
        assert reader.row_dim == 128
    finally:
        reader.close()


def test_reader_rejects_a_header_whose_width_disagrees_with_its_words(tmp_path):
    rows = [torch.zeros((4, words_per_row(5, 128)), dtype=torch.int16)]
    path = str(tmp_path / "ngram_embedding.safetensors")
    _write_table(path, rows, 160, 5)  # header says 160-wide, the words are 128-wide
    with pytest.raises(AssertionError):
        NgramTableReader(path)


def test_encoder_packs_128_wide_rows_that_the_reader_decodes(tmp_path):
    # the converter's pack_rows, at the qwen4_moe width, must round-trip through the reader's unpack
    dim, K = 128, 5
    gen = torch.Generator().manual_seed(11)
    states = torch.randint(0, 65536, (4, dim), generator=gen, dtype=torch.int64)
    scales = torch.rand(4, generator=gen).to(torch.float16) + 0.5
    packed = pack_rows(states, scales, K)
    assert packed.shape == (4, words_per_row(K, dim))
    path = str(tmp_path / "ngram_embedding.safetensors")
    _write_table(path, [packed], dim, K)
    reader = NgramTableReader(path)
    try:
        got = reader.read_rows_packed(torch.arange(4))
        assert torch.equal(got, packed)
    finally:
        reader.close()


# --- gfx12 grouped-MoE dispatch gates (Qwen4 port) -----------------------------------------------------------------
# The grouped-route decision is pure Python; these tests pin the EXL3_HIP_MOE_GROUPED knob
# semantics, the Qwen4 envelope, the per-expert bitrate exclusions and the gfx12 router shape
# gates without a GPU. Design: doc/gfx1201-grouped-moe-notes.md.

from exllamav3.modules import block_sparse_mlp as _bsmlp_mod
from exllamav3.modules import block_sparse_mlp_routing as _bsmlr_mod
from exllamav3.modules.block_sparse_mlp_routing import RoutingCFG


def _qwen4_cfg(gate_shape=(2048, 256), num_experts=256, topk=8, logits_dtype=torch.float,
               gate_dtype=torch.half, per_expert_scale=None, router_bias=None, contiguous=True):
    if contiguous:
        gate = torch.zeros(gate_shape, dtype=gate_dtype)
    else:
        gate = torch.zeros((gate_shape[1], gate_shape[0]), dtype=gate_dtype).T
    return RoutingCFG(
        gate_tensor=gate, gate_tensor_t=None, num_experts=num_experts,
        num_experts_per_tok=topk,
        router_logits_bsz1=torch.empty((1, num_experts), dtype=torch.half),
        routing_weights_bsz1=torch.empty((1, topk), dtype=torch.half),
        selected_experts_bsz1=torch.empty((1, topk), dtype=torch.long),
        e_score_correction_bias=None, e_score_bias_h=None, routed_scaling_factor=None,
        n_group=None, topk_group=None, per_expert_scale=per_expert_scale,
        router_bias=router_bias, logits_dtype=logits_dtype,
    )


def test_grouped_mode_parsing(monkeypatch):
    for value, expected in [(None, "auto"), ("auto", "auto"), ("0", "0"), ("1", "1"),
                            ("AUTO", "auto"), (" 1 ", "1"), ("bogus", "auto"), ("", "auto")]:
        with monkeypatch.context() as env:
            if value is None:
                env.delenv("EXL3_HIP_MOE_GROUPED", raising=False)
            else:
                env.setenv("EXL3_HIP_MOE_GROUPED", value)
            assert _bsmlp_mod._hip_moe_grouped_mode() == expected


_Q4 = dict(hidden_size=2048, intermediate_size_padded=512, num_experts=256,
           num_experts_per_tok=8)


def _route_ok(mode="auto", ks=(4, 5, 6, 8), mul1=(True,)*4, mcg=(False,)*4, generic=True, **over):
    return _bsmlp_mod._hip_moe_grouped_route_ok(
        mode, over.get("hidden_size", _Q4["hidden_size"]),
        over.get("intermediate_size_padded", _Q4["intermediate_size_padded"]),
        over.get("num_experts", _Q4["num_experts"]),
        over.get("num_experts_per_tok", _Q4["num_experts_per_tok"]),
        list(ks), list(mul1), list(mcg), generic)


def test_qwen4_envelope_route_is_on_by_default():
    assert _route_ok()
    assert not _route_ok(mode="0")


def test_grouped_mode_one_forces_any_eligible_shape():
    assert _route_ok(mode="1", hidden_size=3072, intermediate_size_padded=896,
                     num_experts=128, num_experts_per_tok=8)
    assert not _route_ok(hidden_size=3072, intermediate_size_padded=896,
                         num_experts=128, num_experts_per_tok=8)


def test_grouped_route_bitrate_and_generic_exclusions():
    assert not _route_ok(ks=(4, 5, 6, 9))          # K above the mk envelope
    assert not _route_ok(ks=(2, 4))                # K below the mk envelope
    assert not _route_ok(mcg=(False, True, False, False))
    assert not _route_ok(mul1=(True, False, True, True))
    # generic_ok False stands in for the load_local mk_shape_ok exclusions: device,
    # quantized, gated+silu, dims % 128, interm fp16, act_limit 0, tp, lora block,
    # full expert layer, biases, trimmed downs, no_reconstruct
    assert not _route_ok(generic=False)
    assert not _route_ok(ks=())


def test_fn_router_constants_are_untouched():
    assert (_bsmlr_mod._HIP_ROUTER_HIDDEN, _bsmlr_mod._HIP_ROUTER_EXPERTS,
            _bsmlr_mod._HIP_ROUTER_TOP_K) == (2560, 512, 10)


def test_router_shape_gate_fn_and_qwen4():
    assert _bsmlr_mod._hip_router_shapes_supported(_qwen4_cfg())
    fn = _qwen4_cfg(gate_shape=(2560, 512), num_experts=512, topk=10, logits_dtype=torch.half)
    assert _bsmlr_mod._hip_router_shapes_supported(fn)
    # the Qwen4 gate requires the fp32-logit std path
    assert not _bsmlr_mod._hip_router_shapes_supported(_qwen4_cfg(logits_dtype=torch.half))
    assert not _bsmlr_mod._hip_router_shapes_supported(_qwen4_cfg(gate_dtype=torch.float))
    assert not _bsmlr_mod._hip_router_shapes_supported(_qwen4_cfg(contiguous=False))
    assert not _bsmlr_mod._hip_router_shapes_supported(
        _qwen4_cfg(per_expert_scale=torch.ones(256, dtype=torch.bfloat16)))
    assert not _bsmlr_mod._hip_router_shapes_supported(
        _qwen4_cfg(router_bias=torch.zeros(256, dtype=torch.half)))
    assert not _bsmlr_mod._hip_router_shapes_supported(
        _qwen4_cfg(topk=9))


def test_router_call_supported_uses_runtime_hidden(monkeypatch):
    monkeypatch.setattr(_bsmlr_mod, "_hip_router_device_supported", lambda device: True)
    cfg = _qwen4_cfg()
    y = torch.zeros((1, 2048), dtype=torch.half)
    assert _bsmlr_mod._hip_router_call_supported(1, cfg, y, {})
    assert not _bsmlr_mod._hip_router_call_supported(
        1, cfg, torch.zeros((1, 2560), dtype=torch.half), {})
    assert not _bsmlr_mod._hip_router_call_supported(
        17, cfg, torch.zeros((17, 2048), dtype=torch.half), {})
    assert not _bsmlr_mod._hip_router_call_supported(
        1, cfg, y, {"activate_all_experts": True})
    monkeypatch.setenv("EXL3_HIP_ROUTER", "0")
    assert not _bsmlr_mod._hip_router_call_supported(1, cfg, y, {})


def test_build_hip_mk_tables_covers_k8():
    from types import SimpleNamespace

    def fake(k):
        return SimpleNamespace(inner=SimpleNamespace(
            trellis=torch.zeros(8, dtype=torch.int16),
            suh=torch.zeros(4, dtype=torch.int16),
            svh=torch.zeros(4, dtype=torch.int16),
            K=k, mul1=True, mcg=False))

    gates = [fake(4), fake(6), fake(8), fake(5)]
    ups = [fake(4), fake(5), fake(6), fake(8)]
    downs = [fake(8), fake(8), fake(4), fake(6)]
    tables = _bsmlp_mod._build_hip_mk_tables("cpu", gates, ups, downs)
    assert tables.gate_ks == [4, 5, 6, 8]
    assert tables.up_ks == [4, 5, 6, 8]
    assert tables.down_ks == [4, 6, 8]
    assert tables.gate_K.tolist() == [4, 6, 8, 5]
    assert tables.gate_K.dtype == torch.int32
    assert tables.gate_trellis.dtype == torch.int64


# --- router tie policy + MTP-head single-K tables (router/MTP audit) ----------------------------------
# Tie policy under audit (CPU pins; the GPU half lives in tests/test_hip_routing_std_gfx12.py):
#   - routing_std_gfx12.cu resolves exact-logit ties by LOWEST EXPERT ID. wave_reduce_best takes
#     the shuffle partner on key ties only when other_idx < idx; every selection phase (per-wave
#     candidates, compaction, final) runs that comparator over a field of distinct (key, idx)
#     pairs, so the result is the deterministic global order (logit desc, expert id asc).
#   - the CUDA-fork reference (routing.cu warp_topk_shared + warp_reduce_best_f32) breaks ties by
#     LOWEST LANE, then lowest strided slot: (pos % 32, pos // 32) -- NOT lowest expert id. The
#     two orders differ only when tied logits straddle lanes non-monotonically (e.g. experts 1
#     vs 32: kernel picks 1 first, the fork reference picks 32 first).
#   - torch.topk's tie policy is undocumented and arbitrary on both selected set and order
#     (torch 2.15.0+cpu: all-zeros top-8-of-16 -> [12, 9, 10, 11, 14, 15, 8, 13]; tied maxima
#     [1, 32] -> [32, 1]).
# Verdict: all divergences fire only at exact ties -- zero-logit-gap coin-flip margins. At any
# nonzero gap every path selects the same set, so no multi-logit-gap flip risk. Kernels untouched.


def _kernel_tie_order(row, top_k):
    """The gfx12 router's selection order: logit descending, expert id ascending on ties."""
    return sorted(range(len(row)), key=lambda i: (-float(row[i]), i))[:top_k]


def _fork_reference_tie_order(row, top_k):
    """routing.cu warp_topk_shared tie order: lowest lane (pos % 32) first, then lowest strided
    slot (pos // 32) within the lane -- the fork reference's documented tie break."""
    return sorted(range(len(row)), key=lambda i: (-float(row[i]), i % 32, i // 32))[:top_k]


def test_router_tie_selection_deterministic_and_fork_divergence_pinned():
    # Straddling exact tie: experts 1 and 32 share the max logit. Both orders must select the
    # same SET {1, 32} but disagree on ORDER -- the divergence exists only at this zero gap.
    logits = torch.full((256,), -4.0)
    logits[[1, 32]] = 2.0
    kernel = _kernel_tie_order(logits, 2)
    fork = _fork_reference_tie_order(logits, 2)
    assert kernel == [1, 32]          # lowest-id total order, deterministic
    assert fork == [32, 1]            # lane 0 slot 1 beats lane 1 slot 0 in the fork reference
    assert sorted(kernel) == sorted(fork)
    # Determinism across repeated selections (the GPU tie-oracle test pins the same for the
    # native kernel over 8 launches).
    assert all(_kernel_tie_order(logits, 2) == kernel for _ in range(8))

    # torch.topk on the same tied row: the selected set is forced (the two strict maxima), the
    # order is torch's arbitrary tie policy -- observed [32, 1] on torch 2.15.0+cpu, matching
    # neither the kernel's nor the fork's guaranteed order in general. Deterministic per run.
    topk = [torch.topk(logits, 2).indices.tolist() for _ in range(8)]
    assert all(ids == topk[0] for ids in topk)
    assert sorted(topk[0]) == [1, 32]

    # A broader exact-tie field (three-way max + seven-way boundary, the Qwen4 GPU test's
    # shape): the kernel order is the lowest-id order over the full field, deterministically.
    logits2 = torch.full((256,), -4.0)
    logits2[[5, 40, 200]] = 2.0
    logits2[[7, 8, 9, 10, 11, 12, 13]] = 1.0
    expected = [5, 40, 200, 7, 8, 9, 10, 11]
    assert all(_kernel_tie_order(logits2, 8) == expected for _ in range(8))


def test_routing_std_torch_tied_logits_fallback_is_deterministic():
    # The fp32 torch fallback path (rows > 16, EXL3_HIP_ROUTER=0, or a non-gfx12 device):
    # synthetic all-equal logits (zero hidden -> zero logits at the Qwen4 shape) must route
    # deterministically, pick distinct experts, and give equal softmax weights.
    cfg = _qwen4_cfg()
    y = torch.zeros((3, 2048), dtype=torch.half)
    selected, weights = _bsmlr_mod._routing_std_torch(cfg, y, {})
    for _ in range(8):
        selected2, weights2 = _bsmlr_mod._routing_std_torch(cfg, y, {})
        assert torch.equal(selected, selected2)
        assert torch.equal(weights, weights2)
    assert selected.shape == (3, 8)
    assert selected.dtype == torch.long
    assert len(set(selected[0].tolist())) == 8
    assert torch.equal(weights, torch.full((3, 8), 0.125, dtype=torch.half))


def test_rows_16_gate_covers_router_and_grouped_moe_call_sites():
    # routing_std_gfx12_bsz1 TORCH_CHECKs 1 <= rows <= MAX_ROUTER_ROWS (16); the only
    # production launcher (routing_std -> _hip_router_call_supported) gates the same bound
    # before the call, and the multirow workspace is sized (16, experts). MTP verify windows
    # are 1 target + ndt drafts per sequence (generator max_q_size = num_draft_tokens + 1;
    # ndt=2 -> 3 rows, default ndt=4 -> 5), but concurrent sequences multiply the window, so
    # >16 rows is reachable: routing.cu is in ROCM_EXCLUDE_FILES, ext.routing_std does not
    # exist on ROCm, and the fallback is _routing_std_torch (correct selection, torch tie
    # policy) -- no TORCH_CHECK violation is reachable from any call site.
    assert _bsmlr_mod._HIP_ROUTER_MAX_ROWS == 16
    assert _bsmlr_mod._hip_grouped_rows_eligible(16)
    assert not _bsmlr_mod._hip_grouped_rows_eligible(17)
    assert not _bsmlr_mod._hip_prefill_rows_eligible(16)
    assert _bsmlr_mod._hip_prefill_rows_eligible(17)


def test_router_call_supported_boundary_16(monkeypatch):
    monkeypatch.setattr(_bsmlr_mod, "_hip_router_device_supported", lambda device: True)
    cfg = _qwen4_cfg()
    assert _bsmlr_mod._hip_router_call_supported(16, cfg, torch.zeros((16, 2048), dtype=torch.half), {})
    assert not _bsmlr_mod._hip_router_call_supported(17, cfg, torch.zeros((17, 2048), dtype=torch.half), {})


def test_mtp_head_single_k_tables_and_suh_svh_width_rule():
    from types import SimpleNamespace

    # MTP head = one full qwen4 decoder block (build_qwen4_block via qwen4_exp_mtp.py):
    # hidden 2048, inter 512, 256 experts, top-8, fp32 std router. The pack gives the head
    # single-K experts: gate K4, up K4, down K5. Width rule (quantize.py: su = randn(in) ->
    # suh has in_features entries, sv = randn(out) -> svh has out_features; exl3.py
    # get_weight_tensor broadcasts suh (in, 1) and svh (1, out) over the (in, out) weight):
    #   gate/up: suh (2048,), svh (512,)    down: suh (512,), svh (2048,)
    # LinearEXL3 itself does not validate these widths, and the grouped kernels read the
    # scale tables at the stage width (the hidden-wide input stage reads `hidden` values per
    # row), so a wrong-side table at that stage reads past the tensor -- the usvh/OOB finding
    # this audit reports against exl3_gemv.cu / exl3_gemv.hip stage 1.
    HIDDEN, INTER, E = 2048, 512, 8

    def fake(in_w, out_w, k):
        return SimpleNamespace(inner=SimpleNamespace(
            trellis=torch.zeros(16, dtype=torch.int16),
            suh=torch.zeros(in_w, dtype=torch.half),
            svh=torch.zeros(out_w, dtype=torch.half),
            K=k, mul1=True, mcg=False))

    gates = [fake(HIDDEN, INTER, 4) for _ in range(E)]
    ups = [fake(HIDDEN, INTER, 4) for _ in range(E)]
    downs = [fake(INTER, HIDDEN, 5) for _ in range(E)]
    assert all(g.inner.suh.numel() == HIDDEN and g.inner.svh.numel() == INTER for g in gates)
    assert all(u.inner.suh.numel() == HIDDEN and u.inner.svh.numel() == INTER for u in ups)
    assert all(d.inner.suh.numel() == INTER and d.inner.svh.numel() == HIDDEN for d in downs)

    tables = _bsmlp_mod._build_hip_mk_tables("cpu", gates, ups, downs)
    # Single-K envelope: one sorted K per projection -> one host-side launch list per set.
    assert tables.gate_ks == [4]
    assert tables.up_ks == [4]
    assert tables.down_ks == [5]
    assert tables.gate_K.tolist() == [4] * E
    assert tables.up_K.tolist() == [4] * E
    assert tables.down_K.tolist() == [5] * E
    # Per-expert pointer identity across the tables (a dropped or misaligned expert would make
    # the kernel read another expert's weights -- the vacuous-check class this audit exists for).
    for i, (g, u, d) in enumerate(zip(gates, ups, downs)):
        assert tables.gate_trellis[i] == g.inner.trellis.data_ptr()
        assert tables.gate_suh[i] == g.inner.suh.data_ptr()
        assert tables.gate_svh[i] == g.inner.svh.data_ptr()
        assert tables.up_trellis[i] == u.inner.trellis.data_ptr()
        assert tables.up_suh[i] == u.inner.suh.data_ptr()
        assert tables.up_svh[i] == u.inner.svh.data_ptr()
        assert tables.down_trellis[i] == d.inner.trellis.data_ptr()
        assert tables.down_suh[i] == d.inner.suh.data_ptr()
        assert tables.down_svh[i] == d.inner.svh.data_ptr()
    # K dispatch (run_mk_stage + union_ks in exl3_gemv.cu/.hip): gate+up issue one launch per
    # bitrate present -> a single K4 two-projection launch for the MTP head; down gets a single
    # K5 launch. The head takes the runtime-top_k mk path (top_k = selected.size(1) = 8, checked
    # 1..32 host-side), not the compile-time K3 route (hidden 2560 / top-10 / K == 3 hard-wired).
    assert sorted(set(tables.gate_ks) | set(tables.up_ks)) == [4]
    assert tables.down_ks == [5]


def test_hip_route_capture_safe(monkeypatch):
    # The block-graph gate's MoE probe: True only where a grouped route (no
    # host readback) covers the shape; the fallback tolist shapes must be False.
    from types import SimpleNamespace
    for k in ("EXL3_HIP_GROUPED_MOE", "EXL3_HIP_GROUPED_MOE_PREFILL",
              "EXL3_HIP_GROUPED_MOE_MULTIROW", "EXL3_GEMV"):
        monkeypatch.delenv(k, raising = False)
    def mlp(**over):
        d = dict(tp_mode = None, act_limit = 0, support_hip_mk = True,
                 support_hip_mk_prefill = True, support_hip_grouped = False,
                 num_local_experts = None, num_experts = 128)
        d.update(over)
        return SimpleNamespace(**d)
    safe = _bsmlp_mod.BlockSparseMLP.hip_route_capture_safe
    # config-B shape: decode eligibility rows<=1 (PREFILL_MIN_ROWS=2), prefill 2..512
    monkeypatch.setattr(_bsmlp_mod, "_hip_grouped_rows_eligible", lambda r: 1 <= r <= 1)
    monkeypatch.setattr(_bsmlp_mod, "_hip_prefill_rows_eligible", lambda r: 2 <= r <= 512)
    assert safe(mlp(), 1)
    assert safe(mlp(), 3)                      # verify/draft via prefill arm
    monkeypatch.setenv("EXL3_HIP_GROUPED_MOE_PREFILL", "0")
    assert not safe(mlp(), 3)                  # prefill-off = fallback = tolist = unsafe
    assert safe(mlp(), 1)                      # decode arm unaffected by that knob
    monkeypatch.delenv("EXL3_HIP_GROUPED_MOE_PREFILL", raising = False)
    # decode-eligibility above 1 row requires MULTIROW on
    monkeypatch.setattr(_bsmlp_mod, "_hip_grouped_rows_eligible", lambda r: 1 <= r <= 16)
    monkeypatch.setattr(_bsmlp_mod, "_hip_prefill_rows_eligible", lambda r: False)
    monkeypatch.setenv("EXL3_HIP_GROUPED_MOE_MULTIROW", "0")
    assert not safe(mlp(), 4)
    assert safe(mlp(), 1)
    # global kill-switches and non-replicable routes never capture
    assert safe(mlp(tp_mode = "tp"), 1) is False
    assert safe(mlp(act_limit = 1), 1) is False
    monkeypatch.setenv("EXL3_GEMV", "0")
    assert safe(mlp(), 1) is False
    monkeypatch.delenv("EXL3_GEMV", raising = False)
    assert safe(mlp(support_hip_mk = False, support_hip_mk_prefill = False), 1) is False
    assert safe(mlp(support_hip_grouped = True), 1)   # K3 grouped arm (FN envelope)


def test_block_graph_export_tap_decline(monkeypatch):
    # A graph replay early-returns above the export hook (transformer.py), so any
    # block whose layer feeds params["export_states"] must never be graphed.
    from types import SimpleNamespace
    import torch
    from exllamav3.modules.block_graph import BlockGraphRunner
    monkeypatch.setattr(torch.version, "hip", "6.4.test", raising = False)
    def runner(layer_idx):
        return BlockGraphRunner(SimpleNamespace(layer_idx = layer_idx, attn = None, mlp = None))
    # tapped layer, attn-input taps: declined
    r = runner(20)
    assert r.slot_key(torch.zeros(1), {"export_attn_input_layers": {20, 24}}) is None
    assert r.stats["declines"]["export_tap"] == 1
    # tapped layer, layer-output taps (MTP path): declined
    r = runner(19)
    assert r.slot_key(torch.zeros(1), {"export_state_layers": {19, 23}}) is None
    assert r.stats["declines"]["export_tap"] == 1
    # untapped layer with the same params: no export_tap decline (falls through
    # to the ordinary eligibility checks, which decline for other reasons)
    r = runner(21)
    r.slot_key(torch.zeros(1), {"export_attn_input_layers": {20, 24}})
    assert r.stats["declines"]["export_tap"] == 0
    # no export keys in params: non-drafter runs fully unaffected
    r = runner(20)
    r.slot_key(torch.zeros(1), {})
    assert r.stats["declines"]["export_tap"] == 0
    # over-decline is deliberate: every layer_instance of a tapped layer stays
    # eager (only instance 0 taps, but declining all instances cannot starve)
    r = runner(20)
    assert r.slot_key(torch.zeros(1), {"export_attn_input_layers": {20},
                                       "layer_instance": 1}) is None
    assert r.stats["declines"]["export_tap"] == 1
