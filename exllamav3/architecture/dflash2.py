from __future__ import annotations
from typing_extensions import override
import torch
import weakref

from ..cache import Cache
from ..model.config import no_default
from ..model.model import Model
from ..modules import RMSNorm, Attention, GatedMLP
from ..modules.arch_specific.dflash import DFlashInputLayer
from ..modules.arch_specific.dflash2 import DFlash2Block, DFlash2DynConv, DFlash2Selector
from ..modules.attn import prepare_for_attn
from .dflash import DFlashConfig
from ..util.tensor import get_for_device
from ..util.device_copy import to_device

# DFlash2 draft model: the DFlash encoder (fc + hidden_norm over the concatenated target taps)
# and GQA layers, with grouped dynamic convolutions around every attention/MLP sublayer and
# a top-k candidate selector in place of row-wise argmax.
#
# Ported from the vcruz CUDA fork (architecture/dflash2.py). Deviations from the fork, all
# consequences of this tree not carrying the fork's drafter-side extras:
#   - The draft's sliding-window layers are plain paged-cache Attention (the fork's swa_full
#     mode), not SlidingAttention window rings: this tree's generator refuses draft models
#     with recurrent_states, and the DFlash v1 drafter here already runs windowed layers
#     through the paged cache. The fork's (left, right) window bounds collapse to the plain
#     left window this tree's Attention expresses (int window_size == (left, 0)); a
#     non-causal sliding checkpoint would need the right bound and is rejected in __init__.
#   - sample_from_state carries the target's plain head path only: the fork's tensor-parallel
#     top-k head dispatch (tp_dispatch_lm_head_topk), sparse-head and Inkling-2 scored-walk
#     branches have no counterpart here and raise instead of running.
#   - is_causal / block_window live on DFlash2Config instead of the shared DFlashConfig, so
#     the v1 drafter's behavior is untouched.
#
# Conventions:
#   - Block input = [anchor, mask x (block_size-1)]; each remaining row predicts
#     its own position and the selector walks candidates starting from the anchor.
#   - Taps: target_layer_ids names the tapped layers; the tap site (TAP_SITES, read in attach_to)
#     comes from the checkpoint's dflash_config->tap_site, else from the target. "layer_output": the
#     output of layer id, exported at the end of the layer, the reference's hidden_states[id + 1]
#     (tap_shift 0). "attn_input": the attention input of layer id + 1, the collapsed attn_hc mix of
#     a hyper-connection target (RadixArk Qwen4-35B-A3B-Dflash2; qwengine captures ws.mix after
#     gr_read(attn_gr) at layer id + 1).
#   - Block attention direction: the checkpoint's "is_causal" decides whether block rows
#     see later rows (reference default: causal only on sliding-window layers); windowed
#     layers express it through their left window bound, see DFlash2Config.block_window.
#   - Draft cache ctx K/V come from the target's tap stream (fc+hidden_norm projected);
#     per-round writes at the new cache position overwrite the transient noise-block K/V,
#     reproducing the reference's crop semantics.
#   - Proposals are the greedy selector path (T-independent), verified by the
#     stock accept-while-match rule — trivially lossless at every temperature
#     (per-position output marginal equals the target distribution).


# Where a target's DFlash2 taps come from: the output of the tapped layer ("layer_output") or the attention input
# of the layer after it ("attn_input"). A checkpoint may name its site; otherwise the target declares it (attach_to)
TAP_SITES = ("layer_output", "attn_input")


class DFlash2Config(DFlashConfig):

    arch_string = "DFlash2DraftModel"

    # Reference extract uses hidden_states[id + 1] == output of layer id
    tap_shift = 0

    def __init__(
        self,
        directory: str,
        model_classes: dict | None = None,
        **kwargs,
    ):
        super().__init__(
            directory,
            model_classes or {"text": DFlash2Model},
            **kwargs
        )

        self.conv_kernel_size = self.read_cfg(
            int, ["dflash_config->conv_kernel_size", "conv_kernel_size"], 2)
        self.conv_group_size = self.read_cfg(
            int, ["dflash_config->conv_group_size", "conv_group_size"], 16)
        self.selector_rank = self.read_cfg(
            int, ["dflash_config->selector_rank", "selector_rank"], no_default)
        self.selector_top_k = self.read_cfg(
            int, ["dflash_config->selector_top_k", "selector_top_k"], no_default)
        self.input_embedding_scale = float(self.read_cfg(
            [float, int], ["dflash_config->input_embedding_scale", "input_embedding_scale"], 1.0))
        self.output_multiplier = float(self.read_cfg(
            [float, int], ["dflash_config->output_multiplier", "output_multiplier"], 1.0))
        self.final_logit_softcapping = float(self.read_cfg(
            [float, int], ["dflash_config->final_logit_softcapping", "final_logit_softcapping"], 0.0))
        # Where the selector applies the logit softcap: on the head's logits ("before_correction") or on the
        # candidate scores after the predecessor correction ("after_correction")
        self.selector_softcap_mode = self.read_cfg(
            str, ["dflash_config->selector_softcap_mode", "selector_softcap_mode"], "before_correction")
        assert self.selector_softcap_mode in ("before_correction", "after_correction"), \
            "DFlash2 selector_softcap_mode must be before_correction or after_correction"
        # A checkpoint may name its tap site (TAP_SITES); when it doesn't, the target declares it (attach_to)
        self.declared_tap_site = self.read_cfg(
            str, ["dflash_config->tap_site", "tap_site"], None)
        assert self.declared_tap_site is None or self.declared_tap_site in TAP_SITES, \
            f"DFlash2 tap_site must be one of {TAP_SITES}"
        # Block attention direction, as the reference draft reads it: "is_causal" in the checkpoint
        # config overrides the default of causal on sliding-window layers, bidirectional elsewhere
        self.is_causal = self.read_cfg(bool, ["is_causal", "dflash_config->is_causal"], None)
        assert 0 < self.conv_kernel_size <= self.block_size, \
            "DFlash2 conv_kernel_size must be positive and no larger than block_size"
        assert self.conv_group_size > 0 and self.hidden_size % self.conv_group_size == 0, \
            "DFlash2 hidden_size must be divisible by a positive conv_group_size"
        assert self.selector_rank > 0, \
            "DFlash2 selector_rank must be positive"
        assert 0 < self.selector_top_k <= self.vocab_size, \
            "DFlash2 selector_top_k must be between 1 and vocab_size"

    def block_window(self, idx: int) -> tuple[int, int]:
        """
        (sliding_window, window_right) for draft layer idx. The reference masks q - k < sw,
        i.e. self plus sw - 1 past keys; a layer that is not causal within the draft block sees
        the same span ahead of the query
        """
        if self.layer_types[idx] != "sliding_attention":
            return -1, 0
        causal = True if self.is_causal is None else self.is_causal
        return self.sliding_window - 1, 0 if causal else self.sliding_window - 1


class DFlash2Model(Model):
    config_class = DFlash2Config

    # Encoder tensor keys
    key_fc = "fc"
    key_fc_norm = "hidden_norm"

    def __init__(
        self,
        config: DFlash2Config,
        **kwargs
    ):
        super().__init__(config, **kwargs)

        self.input_layer = DFlashInputLayer(
            config = config,
            key = self.key_fc,
            key_norm = self.key_fc_norm,
            hidden_size = config.hidden_size,
            target_state_size = config.hidden_size * len(config.target_layer_ids),
            mask_token_id = config.mask_token_id,
            rms_norm_eps = config.rms_norm_eps,
            native_draft_len = config.block_size,
            qmap = "target_hidden",
            input_embedding_scale = config.input_embedding_scale,
        )
        self.modules += [self.input_layer]

        self.first_block_idx = len(self.modules)
        self.attn_modules = []

        for idx in range(config.num_hidden_layers):
            window_left, window_right = config.block_window(idx)
            if window_right:
                # This tree's Attention expresses a window as an int (left, 0); the fork's
                # SlidingAttention ring carries the (left, right) pair of non-causal blocks
                raise NotImplementedError(
                    f"DFlash2 draft layer {idx} is a non-causal sliding-attention layer "
                    f"(is_causal false); this port runs windowed draft layers on the paged "
                    f"cache with a left window only"
                )

            attn = Attention(
                config = config,
                key = f"layers.{idx}.self_attn",
                layer_idx = idx,
                hidden_size = config.hidden_size,
                head_dim = config.head_dim,
                num_q_heads = config.num_q_heads,
                num_kv_heads = config.num_kv_heads,
                rope_settings = config.rope_settings,
                key_q = "q_proj",
                key_k = "k_proj",
                key_v = "v_proj",
                key_o = "o_proj",
                qmap = "block.attn",
                sliding_window = window_left,
                q_norm = RMSNorm(
                    config = config,
                    key = f"layers.{idx}.self_attn.q_norm",
                    rms_norm_eps = config.rms_norm_eps,
                ),
                k_norm = RMSNorm(
                    config = config,
                    key = f"layers.{idx}.self_attn.k_norm",
                    rms_norm_eps = config.rms_norm_eps,
                ),
                out_dtype = torch.float,
            )
            self.attn_modules.append(attn)

            def dynconv(name: str, qmap: str):
                return DFlash2DynConv(
                    config = config,
                    key = f"layers.{idx}.{name}",
                    hidden_size = config.hidden_size,
                    kernel_size = config.conv_kernel_size,
                    group_size = config.conv_group_size,
                    qmap = qmap,
                )

            self.modules += [
                DFlash2Block(
                    config = config,
                    key = f"layers.{idx}",
                    layer_idx = idx,
                    attn_norm = RMSNorm(
                        config = config,
                        key = f"layers.{idx}.input_layernorm",
                        rms_norm_eps = config.rms_norm_eps,
                    ),
                    attn = attn,
                    mlp_norm = RMSNorm(
                        config = config,
                        key = f"layers.{idx}.post_attention_layernorm",
                        rms_norm_eps = config.rms_norm_eps,
                    ),
                    mlp = GatedMLP(
                        config = config,
                        key = f"layers.{idx}.mlp",
                        hidden_size = config.hidden_size,
                        intermediate_size = config.intermediate_size,
                        key_up = "up_proj",
                        key_gate = "gate_proj",
                        key_down = "down_proj",
                        qmap = "block.mlp",
                        interm_dtype = torch.half,
                        out_dtype = torch.float,
                    ),
                    attn_conv = dynconv("attention_conv", "block.attn"),
                    mlp_conv = dynconv("mlp_conv", "block.mlp"),
                )
            ]

        self.last_kv_module_idx = len(self.modules) - 1

        self.selector = DFlash2Selector(
            config = config,
            key = "candidate_selector",
            vocab_size = config.vocab_size,
            hidden_size = config.hidden_size,
            rank = config.selector_rank,
            top_k = config.selector_top_k,
        )

        self.modules += [
            RMSNorm(
                config = config,
                key = f"norm",
                rms_norm_eps = config.rms_norm_eps,
                out_dtype = torch.half,
            ),
            # Identity in the module walk; part of the list so loading, autosplit and compilation
            # account for its tensors. sample_from_state runs its walk after the target's head
            self.selector,
        ]

        # Logits come from the attached target's head
        self.logit_layer_idx = None
        self.caps.update({
            "uncalibrated_quantize": True,
            "supports_tp": False,
            "attach_target": True,
            "dflash_draft": True,
            "default_draft_size": config.block_size - 1,
            "autosplit_load_fwd": False,
        })
        # The draft layers run on the paged cache (see the module header): no window rings,
        # so no recurrent states for the generator to carry
        self.recurrent_state_cls = None

        self.attached_model = None

        # Layer-output taps until attach_to resolves the tap site
        self._set_tap_exports("layer_output")


    def attach_to(self, target):
        # A target with a padded head (Inkling 2) stores the padded width in the drafter's config
        target_vocab = getattr(target.config, "padded_vocab_size", None) or target.config.vocab_size
        if target_vocab != self.config.vocab_size:
            raise ValueError(
                f"DFlash2 vocabulary size {self.config.vocab_size} does not match "
                f"target vocabulary size {target.config.vocab_size}"
            )
        if target.config.hidden_size != self.config.hidden_size:
            raise ValueError(
                f"DFlash2 hidden size {self.config.hidden_size} does not match "
                f"target hidden size {target.config.hidden_size}"
            )
        if not 0 <= self.config.mask_token_id < target.config.vocab_size:
            raise ValueError("DFlash2 mask_token_id is outside the target vocabulary")
        if target.logit_layer_idx is None:
            raise ValueError("DFlash2 target has no compatible LM head")
        # A looped target (Inkling 2) numbers its taps by block visit, the last one being the normed final state
        visits = getattr(target, "n_visits", None)
        last_tap = visits if visits else target.config.num_hidden_layers - 1
        # The checkpoint's declared tap site wins, then the target's (Qwen4MoeModel.dflash2_tap_site), then
        # "layer_output". An attention-input tap of layer id reads the input of layer id + 1, so it needs that layer
        tap_site = (getattr(self.config, "declared_tap_site", None)
                    or getattr(target, "dflash2_tap_site", "layer_output"))
        if tap_site not in TAP_SITES:
            raise ValueError(f"DFlash2 target tap site {tap_site!r} is not one of {TAP_SITES}")
        shift = 1 if tap_site == "attn_input" else 0
        if any(not 0 <= layer_id + shift <= last_tap
               for layer_id in self.config.target_layer_ids):
            raise ValueError("DFlash2 target_layer_ids contains a layer outside the target model")
        self.attached_model = weakref.ref(target)
        self.input_layer.attached_model = weakref.ref(target)
        self._set_tap_exports(tap_site)


    def _set_tap_exports(self, tap_site: str):
        """The export request the generator merges into the target's params: the output of each tapped layer, or
        the attention input of layer id + 1"""
        ids = self.config.target_layer_ids
        if tap_site == "attn_input":
            self.draft_verifier_params = {"export_attn_input_layers": {i + 1 for i in ids}}
        else:
            self.draft_verifier_params = {"export_state_layers": set(ids)}
        self.tap_site = tap_site


    def update_kv_from_target(
        self,
        target_hidden: list,
        cache: Cache,
        params: dict,
        lengths: list[int] = None,
    ):
        """
        Update the draft's K/V cache with hidden states extracted from the target model.
        (The fork's shared dflash_update_kv_from_target, minus its SlidingAttention ring
        branch: this port's draft layers are plain paged-cache Attention.)

        params:
            "block_table": torch.Tensor
            "cache_seqlens": torch.Tensor
        """
        # Target states arrive in layer execution order. Reorder them only when the checkpoint's
        # projection expects a different target_layer_ids order.
        target_layer_ids = self.config.target_layer_ids
        if target_layer_ids != sorted(target_layer_ids):
            source_idx = {layer_id: idx for idx, layer_id in enumerate(sorted(target_layer_ids))}
            target_hidden = [target_hidden[source_idx[layer_id]] for layer_id in target_layer_ids]

        # May update a few redundant tokens when batching, but we'd never draft longer than the cache length
        if lengths is not None:
            max_length = max(lengths)
            target_hidden = [t[:, :max_length] for t in target_hidden]

        # Ensure all state snapshots are on the same device
        device = self.input_layer.device
        for i in range(len(target_hidden)):
            target_hidden[i] = to_device(target_hidden[i], device)

        # Projection concatenated states to hidden size, once
        target_hidden = torch.cat(target_hidden, dim = -1)
        target_hidden = self.input_layer.proj.forward(target_hidden, {}, out_dtype = torch.half)
        target_hidden = self.input_layer.norm.forward(target_hidden, {}, out_dtype = torch.half)

        bsz, target_seqlen, dim = target_hidden.shape
        params["target_hidden_cc"] = target_hidden

        # Update KV layers
        for layer in self.attn_modules:
            block_table = get_for_device(params, "block_table", layer.device)
            cache_seqlens = get_for_device(params, "cache_seqlens", layer.device)
            target_hidden = get_for_device(params, "target_hidden_cc", layer.device)

            # k/v project
            k = layer.k_proj.forward(target_hidden, params)
            v = layer.v_proj.forward(target_hidden, params)
            k = k.view(bsz, target_seqlen, layer.num_kv_heads, layer.head_dim)
            v = v.view(bsz, target_seqlen, layer.num_kv_heads, layer.head_dim)

            # Apply rope and norm to k
            k, _ = layer.rope.apply(
                k, None,
                0,
                cache_seqlens,
                None,
                True,
                layer.k_norm_tensor,
                None,
                layer.norm_eps,
                layer.norm_constant_bias,
                None,
            )

            # Write k, v rows to the paged cache; quantized caches quantize them in place rather
            # than dequantizing/requantizing full layers
            cache.update_layer_direct(layer.layer_idx, cache_seqlens, block_table, k, v, target_seqlen, 0)


    def sample_from_state(
        self,
        state: torch.Tensor,
        params: dict
    ) -> torch.Tensor:
        """Target lm_head over all block rows, then the selector walk over
        rows 1.. (rows predict their own position; row 0 is the anchor).
        Returns (bsz, block) ids [anchor, path...]; the generator crops the
        anchor. The selector is greedy; sampling remains lossless because the
        target verifier still samples normally and accepts only exact matches."""
        target = self.attached_model()
        dev = self.selector.device
        # The generator stages the block ids in pinned memory: upload without a host sync
        anchor = get_for_device(params, "dflash2_anchor_ids", dev)[:, -1]
        export_conf = params.get("export_draft_conf", False)
        if target.loaded_tp:
            # The fork merges per-rank selector top-k over the head's vocabulary shards
            # (tp_dispatch_lm_head_topk); this tree carries neither the dispatch nor the
            # candidate merge, and DFlash2 does not draft on tensor-parallel targets here
            raise NotImplementedError(
                "DFlash2 drafting on a tensor-parallel target is not supported in this tree"
            )
        lm = target.modules[target.logit_layer_idx]
        logits = lm.prepare_for_device(state.half(), params)
        logits = lm.forward(logits, params)
        # [anchor, path...] and [0, score...] straight from the selector, in the block layout
        # the generator consumes. The head's padded width, the output multiplier and the
        # softcap (Gemma-class targets) are handled inside the selector's top-k. The state
        # (draft's last block) and the logits (target's head) may sit on other devices than
        # the selector: to_device bounces pairs with a broken peer path through the host
        out, confidence = self.selector.walk_block(
            to_device(state[:, 1:], dev), to_device(logits[:, 1:], dev), anchor,
            return_confidence = export_conf,
            vocab_size = target.config.vocab_size,
            scale = self.config.output_multiplier,
            softcap = self.config.final_logit_softcapping,
        )
        if export_conf:
            params["draft_conf"] = confidence
        return out


    def default_load_shape_dtype(self, chunk_size):
        return (1, 1), torch.long


    def default_load_params(self, max_chunk_size):
        return {}


    @override
    def prepare_inputs(self, input_ids: torch.Tensor, params: dict) -> torch.Tensor:
        assert input_ids.shape[-1] == 1, \
            "DFlash2 expects one verified anchor token per draft block"
        params["dflash2_anchor_ids"] = input_ids
        # Block attention direction per the checkpoint (DFlash2Config.block_window): the kernel
        # flag is only needed when every layer is causal; windowed layers carry their own bounds
        params["causal"] = self.config.is_causal is True
        input_ids = prepare_for_attn(input_ids, params)
        return input_ids


    @override
    def default_chat_prompt(self, prompt: str, system_prompt: str = None) -> str:
        raise NotImplementedError()


    @classmethod
    @override
    def get_additional_compiled_tensors(cls, config: DFlash2Config) -> dict:
        # Encoder norm (stored in DFlashInputLayer under a key that doesn't match the fc module
        # prefix), conv base kernels and selector codebooks: raw tensors outside any Linear
        tensors = dict(config.stc.list_tensors(prefix = cls.key_fc_norm))
        tensors.update(config.stc.list_tensors(prefix = "candidate_selector"))
        for idx in range(config.num_hidden_layers):
            for conv in ("attention_conv", "mlp_conv"):
                tensors.update(config.stc.list_tensors(
                    prefix = f"layers.{idx}.{conv}.base_kernel"))
        return tensors