# PROVENANCE (reference copy, fetched 2026-12-11, hardware-free audit task):
#   Source:  vcruz305/exllamav3 (CUDA fork) @ 63dc3d4651be74e84aceb502aa50ea44a39c2899
#            (the recipe-pinned commit the SAGE packs run on),
#            path exllamav3/architecture/qwen4_moe.py,
#            file sha256 eaf9670366e1808f2c83ade04c0255bf4ffbda2d66c18da6f3730d75b8fce20f
#            (last touched by fork commit 1c5d9bbc, 2026-12-04, "Add Qwen4Moe DFlash2
#            attn_input tap support...").
#   Caveat: this is the fork's EXL3-native qwen4_moe registration -- a thin subclass of
#   Qwen4ExpConfig/Qwen4ExpModel -- NOT an HF transformers `modeling_qwen4_moe.py`.
#   No HF modeling file exists in the checked sources: neither pack repo
#   (vcruz305/Qwen4-35B-A3B-SAGE-REXL3-{3.27,4.65}bpw, file lists checked 2026-12-11) nor
#   Qwen/Qwen4-35B-A3B ships one. For teacher-forced logit parity vs HF (test-plan Phase 3
#   gate), transformers' Qwen4MoE implementation is still needed (pack config pins
#   transformers_version 5.26.0.dev0).
#   Companion references in the same fork (not copied here): doc/qwen4_moe.md (port status
#   table, GPU-verified kernel parity numbers) and tests/qwen4_moe/ (CPU config-parse test
#   against the pinned config.json, ngram codec golden tests).
#   Verbatim copy below this header.

from __future__ import annotations

from .qwen4_exp import Qwen4ExpConfig, Qwen4ExpModel

# Qwen/Qwen4-35B-A3B (HF model_type "qwen4_moe", architecture Qwen4MoeForConditionalGeneration).
#
# Same trunk code path as the qwen4_exp (Qwen3.8-Flash-Next) family: gated-residual hyper-connections,
# QSA full attention, sigmoid-gated GDN output norm, PLE / hashed n-gram layer at trunk index 1, combine-less
# mixer, and an MTP head of one full-attention block. What differs is the config:
#   - 256 routed experts, top-8, moe_intermediate_size 512, shared expert 512
#   - ple_embed_dim 2048 over 16 hash heads, so the n-gram row is 128 wide (ROW_DIM 160 is Flash-Next's)
#   - 40 layers, hidden 2048, vocab 248320, output_gate_type "sigmoid"
# Parsed config is checked by tests/qwen4_moe/test_config_parse_cpu.py against the pinned config.json.


class Qwen4MoeConfig(Qwen4ExpConfig):
    arch_string = "Qwen4MoeForConditionalGeneration"

    @classmethod
    def text_model_class(cls):
        return Qwen4MoeModel


class Qwen4MoeModel(Qwen4ExpModel):
    config_class = Qwen4MoeConfig

    # DFlash2 taps: RadixArk/Qwen4-35B-A3B-Dflash2 reads the attention input of layer id + 1 (the attn_hc mix), not
    # the output of layer id. qwen4_exp does not inherit this and keeps its layer outputs
    dflash2_tap_site = "attn_input"
