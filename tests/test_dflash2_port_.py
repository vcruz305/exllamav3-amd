"""DFlash2 drafter port: CPU tests (config parse, tap wiring, conv/walk numerics, sample path).

PROVENANCE: ported from the vcruz CUDA fork's tests (tests/qwen4_moe/test_dflash2_tap_cpu.py,
tests/kernels/draft/test_dflash2_dynconv.py, tests/modules/draft/test_dflash2.py), adapted to
this tree. The RADIXARK_CONFIG literal is the RadixArk/Qwen4-35B-A3B-Dflash2 config.json as
published; test_downloaded_config_matches_the_literal pins it against the cached checkpoint
(rev 162f0a55) when present, which is the cb9d9b21 -> 162f0a55 rev-compat check.

Numerics bars: the torch conv/walk paths are checked against fp64 references (the kernel paths
are GPU-only; the CPU dispatch must equal the torch reference within fp32 accumulation error).
The trailing '_' marks this file GPU-free.
"""

import json
import os
import sys
import types
import importlib.util
from types import SimpleNamespace

import pytest
import torch

# --- fork tests/qwen4_moe/_stubs.py, inlined (same as tests/test_qwen4_moe_port_.py) -------------------------------
# On a CPU-only host ``exllamav3.ext`` is stubbed (module-level references resolve; calls return
# another sink) and ``triton`` is stubbed only when it is not importable. NOTE: the sink makes
# ``ext.HAS_DFLASH2`` truthy -- the code under test must (and does) gate on ``is_cuda`` first.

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
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda fn: fn


def _stub_module(name, attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    setattr(mod, "__getattr__", _sink_attr)  # PEP 562 module __getattr__
    return mod


def _absent(name):
    return name not in sys.modules and importlib.util.find_spec(name) is None


def _install_stubs():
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


_install_stubs()

import exllamav3.architecture.dflash2 as arch_dflash2  # noqa: E402
from exllamav3.architecture.architectures import ARCHITECTURES  # noqa: E402
from exllamav3.architecture.dflash2 import DFlash2Config, DFlash2Model  # noqa: E402
from exllamav3.modules.arch_specific.dflash import DFlashInputLayer  # noqa: E402
from exllamav3.modules.arch_specific.dflash2 import (  # noqa: E402
    DFlash2Selector, _grouped_dynamic_convolve, _grouped_dynamic_convolve_torch,
)

pytestmark = pytest.mark.nogpu
CPU = torch.device("cpu")

# RadixArk/Qwen4-35B-A3B-Dflash2 config.json as published (rev cb9d9b21; the downloaded
# rev-162f0a55 copy is compared field-by-field in test_downloaded_config_matches_the_literal)
RADIXARK_CONFIG = """{
  "hidden_size": 2048,
  "vocab_size": 248320,
  "draft_vocab_size": 248320,
  "max_position_embeddings": 1048576,
  "initializer_range": 0.02,
  "num_hidden_layers": 5,
  "model_type": "qwen3",
  "tie_word_embeddings": false,
  "intermediate_size": 6144,
  "hidden_act": "silu",
  "rms_norm_eps": 1e-06,
  "use_gemma_norm": false,
  "num_attention_heads": 16,
  "attention_bias": false,
  "attention_dropout": 0.0,
  "is_causal": true,
  "layer_types": [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "sliding_attention"
  ],
  "sliding_window": 2048,
  "use_sliding_window": true,
  "max_window_layers": 5,
  "rope_theta": 10000000,
  "partial_rotary_factor": 1.0,
  "rope_scaling": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 1.0,
    "rope_type": "default",
    "use_fope": false
  },
  "rope_parameters": {
    "rope_theta": 10000000,
    "partial_rotary_factor": 1.0,
    "rope_type": "default",
    "use_fope": false
  },
  "rope_is_neox_style": true,
  "is_neox_style": true,
  "attention_sink_bias": false,
  "pad_token_id": null,
  "bos_token_id": null,
  "eos_token_id": null,
  "num_key_value_heads": 2,
  "head_dim": 128,
  "block_size": 8,
  "num_target_layers": null,
  "has_embed_tokens": false,
  "dflash_config": {
    "block_size": 8,
    "target_layer_ids": [
      19,
      23,
      27,
      31,
      35
    ],
    "num_target_layers": null,
    "mask_token_id": 248077,
    "mask_token": "<|MASK|>",
    "attention_mode": "gqa",
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "selector_rank": 256,
    "selector_top_k": 16,
    "output_multiplier": 1.0,
    "final_logit_softcapping": null,
    "projector_type": null,
    "attention_sink_bias": false,
    "attention_value_scale": null
  },
  "architectures": [
    "DFlash2DraftModel"
  ],
  "torch_dtype": "bfloat16",
  "specforge_artifact": {
    "format": "sglang",
    "version": 1,
    "converter_version": 1,
    "sglang_commit": "c19e9c7d19a873498c4fee1d789596c1a2b6e6f0"
  },
  "dtype": "bfloat16"
}"""

DOWNLOADED_DIR = os.path.expanduser(os.environ.get("EXL3_DFLASH2_DIR", "~/models/Qwen4-35B-A3B-Dflash2"))
HAS_DRAFTER = os.path.exists(os.path.join(DOWNLOADED_DIR, "config.json"))

LAYER_OUTPUT_TAPS = {19, 23, 27, 31, 35}
ATTN_INPUT_TAPS = [20, 24, 28, 32, 36]   # target_layer_ids + 1, in slot order


def _write_config(directory, text = RADIXARK_CONFIG):
    directory = str(directory)
    os.makedirs(directory, exist_ok = True)
    with open(os.path.join(directory, "config.json"), "w", encoding = "utf8") as f:
        f.write(text)
    return directory


@pytest.fixture
def radixark_dir(tmp_path):
    return _write_config(tmp_path)


# --- registration and config parse ------------------------------------------------------------------------------

def test_registered_in_architectures():
    entry = ARCHITECTURES["DFlash2DraftModel"]
    assert entry["model_class"] is DFlash2Model
    assert entry["config_class"] is DFlash2Config


def test_config_parse(radixark_dir):
    cfg = DFlash2Config(radixark_dir)
    assert cfg.arch_string == "DFlash2DraftModel"
    assert cfg.vocab_size == 248320
    assert cfg.hidden_size == 2048
    assert cfg.num_hidden_layers == 5
    assert cfg.intermediate_size == 6144
    assert cfg.num_q_heads == 16
    assert cfg.num_kv_heads == 2
    assert cfg.head_dim == 128
    assert cfg.block_size == 8
    assert cfg.conv_kernel_size == 2
    assert cfg.conv_group_size == 16
    assert cfg.selector_rank == 256
    assert cfg.selector_top_k == 16
    assert cfg.input_embedding_scale == 1.0
    assert cfg.output_multiplier == 1.0
    assert cfg.final_logit_softcapping == 0.0
    assert cfg.mask_token_id == 248077
    assert cfg.is_causal is True
    assert cfg.declared_tap_site is None
    # tap_shift 0: the reference extract hidden_states[id + 1] IS the output of layer id
    assert cfg.tap_shift == 0
    assert cfg.target_layer_ids == [19, 23, 27, 31, 35]
    # All five layers sliding + causal: left window sw - 1, no right window
    assert all(cfg.block_window(i) == (2047, 0) for i in range(5))


def test_config_window_directions(tmp_path):
    causal = json.loads(RADIXARK_CONFIG)
    causal["is_causal"] = False
    cfg = DFlash2Config(_write_config(tmp_path / "noncausal", json.dumps(causal)))
    assert cfg.is_causal is False
    # Non-causal blocks see the same span ahead of the query (the fork's ring right bound);
    # this tree's paged-cache Attention cannot express it and DFlash2Model rejects it
    assert cfg.block_window(0) == (2047, 2047)
    del causal["is_causal"]
    cfg = DFlash2Config(_write_config(tmp_path / "null", json.dumps(causal)))
    assert cfg.is_causal is None
    assert cfg.block_window(0) == (2047, 0)   # causal default when the checkpoint is silent


@pytest.mark.skipif(not HAS_DRAFTER, reason = "drafter checkpoint not on this host")
def test_downloaded_config_matches_the_literal():
    # Rev-compat pin: the cb9d9b21 literal above vs the cached 162f0a55 checkpoint. Every
    # field this port reads must be identical, or the port's expectations are stale.
    keys = ["hidden_size", "vocab_size", "num_hidden_layers", "intermediate_size", "rms_norm_eps",
            "num_attention_heads", "num_key_value_heads", "head_dim", "block_size", "sliding_window",
            "is_causal", "layer_types", "rope_theta", "architectures", "dflash_config"]
    with open(os.path.join(DOWNLOADED_DIR, "config.json"), encoding = "utf8") as f:
        got = json.load(f)
    want = json.loads(RADIXARK_CONFIG)
    assert {k: got[k] for k in keys} == {k: want[k] for k in keys}
    assert got["architectures"] == ["DFlash2DraftModel"]


@pytest.mark.skipif(not HAS_DRAFTER, reason = "drafter checkpoint not on this host")
def test_downloaded_config_parses_and_compiles_tensor_list():
    cfg = DFlash2Config(DOWNLOADED_DIR)
    assert cfg.target_layer_ids == [19, 23, 27, 31, 35]
    tensors = DFlash2Model.get_additional_compiled_tensors(cfg)
    # Encoder norm + selector codebooks/projection + the ten conv base kernels
    assert any(k.startswith("hidden_norm") for k in tensors), sorted(tensors)[:10]
    assert any(k.startswith("candidate_selector.predecessor_codebook") for k in tensors)
    assert any(k.startswith("candidate_selector.successor_codebook") for k in tensors)
    assert any(k.startswith("candidate_selector.hidden_projection") for k in tensors)
    for layer in range(5):
        for conv in ("attention_conv", "mlp_conv"):
            assert any(k.startswith(f"layers.{layer}.{conv}.base_kernel") for k in tensors)


# --- tap wiring ----------------------------------------------------------------------------------

def _bare_model(**config_attrs):
    model = object.__new__(DFlash2Model)
    model.config = SimpleNamespace(**config_attrs)
    return model


def test_set_tap_exports():
    model = _bare_model(target_layer_ids = [19, 23, 27, 31, 35])
    model._set_tap_exports("layer_output")
    assert model.draft_verifier_params == {"export_state_layers": LAYER_OUTPUT_TAPS}
    assert model.tap_site == "layer_output"
    model._set_tap_exports("attn_input")
    assert model.draft_verifier_params == {"export_attn_input_layers": set(ATTN_INPUT_TAPS)}
    assert model.tap_site == "attn_input"


class _Target:
    """A Qwen4-shaped target stand-in: attach_to reads its config, its LM head and its tap site.
    A real class because attach_to stores weakref.ref(target) (SimpleNamespace is not weakref-able).
    Config-level overrides land on .config; the rest on the instance."""

    def __init__(self, **over):
        self.config = SimpleNamespace(vocab_size = 248320, hidden_size = 2048, num_hidden_layers = 40)
        self.logit_layer_idx = 1
        self.n_visits = None
        for k, v in over.items():
            if k in ("vocab_size", "hidden_size", "num_hidden_layers"):
                setattr(self.config, k, v)
            else:
                setattr(self, k, v)


def _attachable(**cfg_over):
    attrs = dict(vocab_size = 248320, hidden_size = 2048, mask_token_id = 248077,
                 target_layer_ids = [19, 23, 27, 31, 35], declared_tap_site = None)
    attrs.update(cfg_over)
    model = _bare_model(**attrs)
    model.input_layer = SimpleNamespace(attached_model = None)
    return model


def test_attach_to_attn_input_taps():
    # RadixArk: the checkpoint declares no site; the Qwen4 target declares attn_input
    model = _attachable()
    target = _Target(dflash2_tap_site = "attn_input")
    model.attach_to(target)
    assert model.tap_site == "attn_input"
    assert model.draft_verifier_params == {"export_attn_input_layers": set(ATTN_INPUT_TAPS)}
    assert model.attached_model() is target
    assert model.input_layer.attached_model() is target


def test_attach_to_layer_output_default():
    model = _attachable()
    target = _Target()   # no dflash2_tap_site attribute -> layer_output
    model.attach_to(target)
    assert model.tap_site == "layer_output"
    assert model.draft_verifier_params == {"export_state_layers": LAYER_OUTPUT_TAPS}


def test_attach_to_declared_site_wins():
    model = _attachable(declared_tap_site = "layer_output")
    target = _Target(dflash2_tap_site = "attn_input")
    model.attach_to(target)
    assert model.tap_site == "layer_output"


def test_attach_to_rejects_mismatches():
    for over in [
        {"vocab_size": 1000},          # vocabulary
        {"hidden_size": 64},           # hidden width
        {"logit_layer_idx": None},     # no LM head
        {"n_visits": 2},               # attn_input taps fall outside the visits
    ]:
        model = _attachable()
        with pytest.raises(ValueError):
            model.attach_to(_Target(**over))


def test_prepare_inputs():
    model = _bare_model(is_causal = True)
    orig = arch_dflash2.prepare_for_attn
    arch_dflash2.prepare_for_attn = lambda x, params: x
    try:
        ids = torch.tensor([[5]])
        params = {}
        out = model.prepare_inputs(ids, params)
        assert out is ids
        assert params["dflash2_anchor_ids"] is ids
        assert params["causal"] is True
        model.config = SimpleNamespace(is_causal = False)
        params = {}
        model.prepare_inputs(torch.tensor([[5]]), params)
        assert params["causal"] is False
        model.config = SimpleNamespace(is_causal = None)
        params = {}
        model.prepare_inputs(torch.tensor([[5]]), params)
        assert params["causal"] is False   # None is not True: only an explicit causal checkpoint sets it
        with pytest.raises(AssertionError):
            model.prepare_inputs(torch.tensor([[5, 6]]), {})
    finally:
        arch_dflash2.prepare_for_attn = orig


# --- update_kv_from_target: tap slot order + trim -------------------------------------------------

class _IdentityProj:
    def forward(self, x, params, out_dtype = None):
        return x


def test_update_kv_reorders_taps_and_trims():
    model = _bare_model(target_layer_ids = [31, 19, 27, 23, 35])   # projection slot order
    model.input_layer = SimpleNamespace(proj = _IdentityProj(), norm = _IdentityProj(), device = CPU)
    model.attn_modules = []
    D = 3
    # Target states arrive in execution (sorted) order; each carries its layer id as a constant
    hidden = [torch.full((1, 4, D), float(lid)) for lid in (19, 23, 27, 31, 35)]
    params = {}
    model.update_kv_from_target(hidden, cache = None, params = params)
    cc = params["target_hidden_cc"]
    assert cc.shape == (1, 4, 5 * D)
    slots = cc.reshape(4, 5, D)[0, :, 0]
    assert slots.tolist() == [31.0, 19.0, 27.0, 23.0, 35.0]   # slot j holds target_layer_ids[j]

    params = {}
    model.update_kv_from_target(hidden, cache = None, params = params, lengths = [1, 4])
    assert params["target_hidden_cc"].shape == (1, 4, 5 * D)   # max(lengths)
    params = {}
    model.update_kv_from_target(hidden, cache = None, params = params, lengths = [2, 2])
    assert params["target_hidden_cc"].shape == (1, 2, 5 * D)   # trimmed to the longest sequence


# --- grouped dynamic convolution vs fp64 reference --------------------------------------------------

def _ref_conv(x, dyn, base, group_size):
    """fp64 transcription of the kernel formula: out[b,t,c] = sum_k (base[k,c] + dyn[b,t,k,g]) * x[b,t-k,c]"""
    b, l, h = x.shape
    taps = base.shape[0]
    xd = x.double()
    dd = dyn.double()
    bd = base.double()
    out = torch.zeros(b, l, h, dtype = torch.float64)
    for t in range(l):
        for k in range(min(taps, t + 1)):
            w = bd[k] + dd[:, t, k].repeat_interleave(group_size, dim = -1)
            out[:, t] += w * xd[:, t - k]
    return out


def _conv_case(b, l, h, gs, taps = 2, dtype_x = torch.float32, dtype_base = torch.float16,
               strided = False, seed = 0):
    gen = torch.Generator().manual_seed(seed)
    x = (torch.randn(b, l, h, generator = gen) * 2).to(dtype_x)
    dyn = (torch.randn(b, l, taps, h // gs, generator = gen)).half()
    if strided:
        big = torch.randn(b, l, 2, taps, h // gs, generator = gen).half()
        dyn = big[..., 0, :, :]
        assert not dyn.is_contiguous()
    base = (torch.randn(taps, h, generator = gen)).to(dtype_base)
    return x, dyn, base, gs


@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("dtype_x,dtype_base", [
    (torch.float32, torch.float16), (torch.float16, torch.float16),
    (torch.float32, torch.bfloat16), (torch.float16, torch.bfloat16),
])
def test_dynconv_matches_fp64(strided, dtype_x, dtype_base):
    x, dyn, base, gs = _conv_case(2, 8, 64, 16, strided = strided, dtype_x = dtype_x, dtype_base = dtype_base)
    out = _grouped_dynamic_convolve(x, dyn, base, gs)
    assert out.dtype == dtype_x
    ref = _ref_conv(x, dyn, base, gs)
    mag = max(ref.abs().max().item(), 1.0)
    eps32 = 2.0 ** -23
    # fp32 accumulation of <= taps terms + (fp16 output: the 2^-11 rounding of the result)
    bound = (base.shape[0] + 2) * eps32 * mag + (2.0 ** -11 * ref.abs().max().item() if dtype_x == torch.float16 else 0.0) + 1e-6
    assert (out.double() - ref).abs().max().item() <= bound


def test_dynconv_accumulate_fuses_residual():
    x, dyn, base, gs = _conv_case(1, 5, 32, 8, seed = 3)
    residual = torch.randn(1, 5, 32)
    before = residual.clone()
    out = _grouped_dynamic_convolve(x, dyn, base, gs, residual = residual)
    assert out is residual
    ref = _ref_conv(x, dyn, base, gs)
    assert (residual.double() - (before.double() + ref)).abs().max().item() <= 1e-5
    # The non-residual path leaves its input untouched
    plain = _grouped_dynamic_convolve(x, dyn, base, gs)
    assert (plain.double() - ref).abs().max().item() <= 1e-5


def test_dynconv_dispatch_equals_torch_path():
    # CPU tensors take the torch path even with the stubbed ext reporting HAS_DFLASH2
    x, dyn, base, gs = _conv_case(2, 6, 32, 16, seed = 7)
    a = _grouped_dynamic_convolve(x, dyn, base, gs)
    b = _grouped_dynamic_convolve_torch(x, dyn, base, gs)
    assert torch.equal(a, b)


# --- selector walk vs fp64 reference -----------------------------------------------------------------

def _ref_walk(unary, cands, gate, pred_cb, succ_cb, anchor):
    """fp64 greedy chained walk: score[c] = unary[i,c] + <pred_cb[a]*gate[i], succ_cb[cands[i,c]]>,
    first max on ties; returns (ids [b, rows+1], winning scores [b, rows+1])"""
    b, rows, k = unary.shape
    pred = anchor.clone()
    ids = [pred]
    scores = []
    for i in range(rows):
        a = pred_cb[pred].double() * gate[:, i].double()
        s = unary[:, i].double() + (a.unsqueeze(1) * succ_cb[cands[:, i].long()].double()).sum(-1)
        score, idx = s.max(dim = -1)
        scores.append(score)
        pred = cands[:, i].gather(-1, idx[:, None])[:, 0]
        ids.append(pred)
    return torch.stack(ids, dim = 1), torch.stack(scores, dim = 1)


def _walk_case(b, rows, rank, k, vocab = 64, seed = 0):
    gen = torch.Generator().manual_seed(seed)
    unary = torch.randn(b, rows, k, generator = gen) * 3
    cands = torch.stack([torch.randperm(vocab, generator = gen)[:k] for _ in range(b * rows)]).view(b, rows, k)
    gate = torch.randn(b, rows, rank, generator = gen).half()
    pred_cb = torch.randn(vocab, rank, generator = gen).half()
    succ_cb = torch.randn(vocab, rank, generator = gen).half()
    anchor = torch.randint(0, vocab, (b,), generator = gen)
    return unary, cands, gate, pred_cb, succ_cb, anchor


def _bare_selector(pred_cb, succ_cb, top_k = 16):
    sel = object.__new__(DFlash2Selector)
    sel.top_k = top_k
    sel.pred_codebook = pred_cb
    sel.succ_codebook = succ_cb
    return sel


@pytest.mark.parametrize("top_k", [8, 16, 32])
def test_walk_torch_matches_fp64(top_k):
    unary, cands, gate, pred_cb, succ_cb, anchor = _walk_case(2, 7, 256, top_k, seed = top_k)
    sel = _bare_selector(pred_cb, succ_cb, top_k)
    out, conf = sel._walk_torch(unary, cands, gate.float(), anchor, True)
    ref_ids, ref_scores = _ref_walk(unary, cands, gate.float(), pred_cb.float(), succ_cb.float(), anchor)
    assert out.shape == (2, 8) and conf.shape == (2, 8)
    assert torch.equal(out[:, 1:], ref_ids[:, 1:])
    assert torch.equal(out[:, 0], anchor)
    assert (conf[:, 1:].double() - ref_scores).abs().max().item() <= 1e-4
    assert (conf[:, 0] == 0).all()


def test_walk_first_max_on_ties():
    # Two candidates with exactly equal scores: the first candidate column must win
    unary = torch.tensor([[[1.0, 1.0, 0.0]]])
    cands = torch.tensor([[[7, 3, 9]]])
    gate = torch.zeros(1, 1, 4)
    pred_cb = torch.zeros(10, 4)
    succ_cb = torch.zeros(10, 4)
    succ_cb[3] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    succ_cb[7] = torch.tensor([1.0, 0.0, 0.0, 0.0])   # identical scores for candidates 7 and 3
    anchor = torch.tensor([0])
    sel = _bare_selector(pred_cb, succ_cb)
    out, conf = sel._walk_torch(unary, cands, gate, anchor, True)
    assert out[0, 1].item() == 7                       # first max on ties
    assert conf[0, 1].item() == pytest.approx(1.0)


def test_walk_block_fallback_matches_fp64():
    # The CPU dispatch: padded logits + scale + softcap through torch.topk, then the torch walk
    b, rows, rank, k, vocab, vpadded = 2, 7, 256, 16, 64, 96
    _, _, gate, pred_cb, succ_cb, anchor = _walk_case(b, rows, rank, k, vocab = vocab, seed = 11)
    scale, softcap = 2.0, 30.0
    gen = torch.Generator().manual_seed(5)
    logits = (torch.randn(b, rows, vpadded, generator = gen) * 3)
    logits[:, :, vocab:] = 1e4                          # padding must be sliced off
    sel = _bare_selector(pred_cb, succ_cb, k)

    class _Proj:
        def forward(self, x, params):
            return gate

    sel.hidden_proj = _Proj()
    out, conf = sel.walk_block(torch.randn(b, rows, 16), logits, anchor, True,
                               vocab_size = vocab, scale = scale, softcap = softcap)
    # fp64 reference of the same pipeline: transform -> top-k (ties impossible on randn) -> walk
    ref_logits = torch.tanh(logits[:, :, :vocab].double() * scale / softcap) * softcap
    ref_unary, ref_cands = torch.topk(ref_logits, k, dim = -1, sorted = True)
    ref_ids, ref_scores = _ref_walk(ref_unary.float(), ref_cands, gate.double().float(),
                                    pred_cb.float(), succ_cb.float(), anchor)
    assert torch.equal(out[:, 1:], ref_ids[:, 1:])     # same set, no ties -> same chain
    assert (conf[:, 1:].double() - ref_scores).abs().max().item() <= 2e-2   # fp16 codebook/gate path


# --- sample_from_state --------------------------------------------------------------------------------

class _Head:
    def prepare_for_device(self, x, params):
        return x

    def forward(self, x, params):
        return x


class _RecordingSelector:
    device = CPU

    def __init__(self):
        self.calls = {}

    def walk_block(self, hidden, logits, anchor, return_confidence = False,
                   vocab_size = None, scale = 1.0, softcap = 0.0):
        self.calls = dict(hidden = hidden, logits = logits, anchor = anchor,
                          return_confidence = return_confidence, vocab_size = vocab_size,
                          scale = scale, softcap = softcap)
        out = torch.tensor([[42, 1, 2, 3]])
        conf = torch.tensor([[0.0, 5.0, 6.0, 7.0]])
        return out, conf


def _sample_model(**cfg_over):
    model = object.__new__(DFlash2Model)
    cfg = dict(output_multiplier = 1.0, final_logit_softcapping = 0.0)
    cfg.update(cfg_over)
    model.config = SimpleNamespace(**cfg)
    model.selector = _RecordingSelector()
    return model


def test_sample_from_state_full_head_path():
    model = _sample_model(output_multiplier = 1.5, final_logit_softcapping = 25.0)
    target = SimpleNamespace(loaded_tp = False, logit_layer_idx = 1,
                             modules = [SimpleNamespace(), _Head()],
                             config = SimpleNamespace(vocab_size = 248320))
    model.attached_model = lambda: target
    state = torch.randn(1, 8, 16)
    params = {"dflash2_anchor_ids": torch.tensor([[42]]), "export_draft_conf": True}
    out = model.sample_from_state(state, params)
    calls = model.selector.calls
    assert torch.equal(calls["anchor"], torch.tensor([42]))
    assert calls["hidden"].shape == (1, 7, 16)          # state[:, 1:]
    assert calls["logits"].shape == (1, 7, 16)          # head passthrough stub
    assert calls["vocab_size"] == 248320
    assert calls["scale"] == 1.5
    assert calls["softcap"] == 25.0
    assert calls["return_confidence"] is True
    # walk_block's block layout [anchor, path...]: the generator crops the anchor column
    assert torch.equal(out, torch.tensor([[42, 1, 2, 3]]))
    assert params["draft_conf"] is not None


def test_sample_from_state_rejects_tp_target():
    model = _sample_model()
    target = SimpleNamespace(loaded_tp = True, logit_layer_idx = 1, modules = [], config = SimpleNamespace())
    model.attached_model = lambda: target
    with pytest.raises(NotImplementedError):
        model.sample_from_state(torch.randn(1, 8, 16), {"dflash2_anchor_ids": torch.tensor([[1]])})


# --- DFlashInputLayer input_embedding_scale (additive to the v1 path) ----------------------------------

def test_input_embedding_scale():
    il = object.__new__(DFlashInputLayer)
    il.native_draft_len = 4
    il.mask_token_id = 7
    il.attached_model = lambda: SimpleNamespace(
        loaded_tp = False, modules = [SimpleNamespace(forward = lambda x, params: x.float() * 2)])
    anchor = torch.tensor([[3]])
    il.input_embedding_scale = 1.0
    assert il.forward(anchor, {}).tolist() == [[6.0, 14.0, 14.0, 14.0]]   # v1 behavior unchanged
    il.input_embedding_scale = 0.5
    assert il.forward(anchor, {}).tolist() == [[3.0, 7.0, 7.0, 7.0]]