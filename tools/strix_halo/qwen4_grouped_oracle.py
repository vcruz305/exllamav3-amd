#!/usr/bin/env python
"""gfx1201 Qwen4 grouped-MoE oracle — run on a Radeon AI PRO R9700 (gfx1201), GPU free.

Mixed-K grouped kernels (ext.exl3_moe_mk / ext.exl3_moe_mk_prefill) against an fp64
Hadamard truth built from the REAL pack expert tables, plus router selection
equivalence (ext.routing_std_gfx12_bsz1 vs the fp32 torch fallback). Bar: 0.0078 abs
per output tensor (the baseline micro-oracle bar), decode rows {1, 6, 16} + prefill.

Env:  EXL3_TEST_MODEL  4.65 bpw pack (default ~/models/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw)
Exit: 0 pass, 1 fail. Design: doc/gfx1201-grouped-moe-notes.md.
"""
import math
import os
import sys

import torch

from exllamav3 import Config, Model
from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules import block_sparse_mlp as bsmlp
from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
from exllamav3.util.hadamard import get_hadamard_dt

MODEL = os.environ.get("EXL3_TEST_MODEL",
                       os.path.expanduser("~/models/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw"))
HIDDEN, INTER, EXPERTS, TOPK = 2048, 512, 256, 8
BAR = 0.0078
HAD_DIM = 128
ROWS_DECODE = tuple(int(r) for r in os.environ.get(
    "EXL3_ORACLE_DECODE_ROWS", "1,6,16").split(","))
ROWS_PREFILL = tuple(int(r) for r in os.environ.get(
    "EXL3_ORACLE_ROWS", "32,64,128,256,512,1024").split(","))
XSCALE = float(os.environ.get("EXL3_ORACLE_XSCALE", "0.1"))
UNIFORM_SEL = os.environ.get("EXL3_ORACLE_UNIFORM", "0") == "1"
TRUTH_CAP = int(os.environ.get("EXL3_ORACLE_TRUTH_CAP", "32"))
FAILURES = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)
    if not ok:
        FAILURES.append(name)


def require_gfx12():
    if not torch.version.hip:
        sys.exit("qwen4_grouped_oracle: needs a ROCm build")
    if torch.cuda.device_count() == 0:
        sys.exit("qwen4_grouped_oracle: no GPU visible")
    name = torch.cuda.get_device_name(0)
    if "gfx120" not in name.lower() and "r9700" not in name.lower() and "strixb" not in name.lower():
        print(f"  WARN  unexpected device '{name}' — gfx1201 kernels may not run")


def truth_weight(inner, k, n):
    """fp64 effective weight: reconstruct -> blockwise had_l -> *suh -> had_r -> *svh
    (the get_weight_tensor chain, in fp64; the reconstruct itself is fp16, as in the
    kernels' input)."""
    w = torch.empty((k, n), dtype=torch.float16, device=inner.trellis.device)
    ext.reconstruct(w, inner.trellis, inner.K, inner.mcg, inner.mul1)
    W = w.double()
    had = get_hadamard_dt(HAD_DIM, W.device, torch.float64, 1.0 / math.sqrt(HAD_DIM))
    W = (had @ W.view(-1, HAD_DIM, n)).view(k, n)
    W = W * inner.suh.double().unsqueeze(1)
    W = (W.view(k, -1, HAD_DIM) @ had).view(k, n)
    W = W * inner.svh.double().unsqueeze(0)
    return W


def oracle_row(x_row, selected_row, weight_row, gates, ups, downs, cache):
    """fp64 truth for one token: expert-sorted weighted sum of silu(gate)*up -> down."""
    acc = torch.zeros(HIDDEN, dtype=torch.float64, device=x_row.device)
    assignments = []
    x64 = x_row.double()
    for slot in range(TOPK):
        expert = int(selected_row[slot])
        if expert not in cache:
            if TRUTH_CAP and len(cache) >= TRUTH_CAP:
                return None
            g = truth_weight(gates[expert].inner, HIDDEN, INTER)
            u = truth_weight(ups[expert].inner, HIDDEN, INTER)
            d = truth_weight(downs[expert].inner, INTER, HIDDEN)
            cache[expert] = (g, u, d)
        g, u, d = cache[expert]
        gate = x64 @ g
        up = x64 @ u
        act = torch.nn.functional.silu(gate) * up
        assignments.append((expert, slot, (act @ d) * weight_row[slot].double()))
    assignments.sort(key=lambda item: (item[0], item[1]))
    for _, _, contribution in assignments:
        acc = acc + contribution
    return acc


def main():
    require_gfx12()
    print(f"model: {MODEL}", flush=True)
    config = Config.from_directory(MODEL)
    model = Model.from_config(config)
    print("loading...", flush=True)
    model.load(progressbar=False)
    print("loaded", flush=True)
    mlps = [m for m in model if isinstance(m, BlockSparseMLP)]  # model.modules is top-level only; iterate the full tree
    if not mlps:
        sys.exit("qwen4_grouped_oracle: no BlockSparseMLP module found")
    mlp = mlps[0]
    print(f"layer: {mlp.key}  experts={mlp.num_experts} top_k={mlp.num_experts_per_tok} "
          f"hidden={mlp.hidden_size} inter={mlp.intermediate_size_padded}", flush=True)
    gates, ups, downs = mlp.gates, mlp.ups, mlp.downs
    census = sorted({l.inner.K for l in gates + ups + downs})
    print(f"K census (gate/up/down): {census}", flush=True)
    check("K classes within mk envelope 3..8", all(3 <= k <= 8 for k in census))

    device = mlp.device
    tables = bsmlp._build_hip_mk_tables(device, gates, ups, downs)
    check("tables cover K8", 8 in tables.gate_ks + tables.up_ks + tables.down_ks
          if 8 in census else True, f"gate_ks={tables.gate_ks}")

    torch.manual_seed(1201)
    # pick top-k experts covering every K class present, then fill
    by_k = {}
    for expert in range(EXPERTS):
        for l in (gates[expert], ups[expert], downs[expert]):
            by_k.setdefault(l.inner.K, []).append(expert)
    selected = []
    for k in census:
        added = 0
        for e in by_k[k]:
            if e not in selected:
                selected.append(e)
                added += 1
            if added == 2:
                break
    rest = [e for e in range(EXPERTS) if e not in set(selected)]
    selected.extend(rest[:TOPK - len(selected)])
    selected = selected[:TOPK]
    KFILTER = int(os.environ.get("EXL3_ORACLE_KFILTER", "0"))
    kept_ids = None
    if KFILTER:
        kept_ids = [e for e in range(EXPERTS)
                    if gates[e].inner.K == ups[e].inner.K == downs[e].inner.K == KFILTER]
        if len(kept_ids) < TOPK:
            sys.exit(f"qwen4_grouped_oracle: only {len(kept_ids)} experts with K{KFILTER}")
        selected = kept_ids[:TOPK]
        print(f"K{KFILTER}-only universe: {len(kept_ids)} experts", flush=True)

    cache = {}
    for rows in ROWS_DECODE + ROWS_PREFILL:
        x = (torch.randn(rows, HIDDEN, generator=torch.Generator(device=device).manual_seed(7),
                         dtype=torch.float32, device=device) * XSCALE).half()
        if rows <= 16 or UNIFORM_SEL:
            sel = torch.tensor([selected] * rows, dtype=torch.long, device=device)
        else:
            # ragged random routing (real-model-like): independent random top-8 per row,
            # so per-expert counts vary — the uniform arm hides ragged-count bugs
            rg = torch.Generator(device=device).manual_seed(11)
            if kept_ids is not None:
                uni = torch.tensor(kept_ids, dtype=torch.long, device=device)
                sel = uni[torch.rand(rows, len(kept_ids), generator=rg, device=device)
                          .argsort(dim=1)[:, :TOPK]].contiguous()
            else:
                sel = torch.rand(rows, EXPERTS, generator=rg, device=device) \
                    .argsort(dim=1)[:, :TOPK].contiguous()
        w = (torch.rand(rows, TOPK, generator=torch.Generator(device=device).manual_seed(9),
                        dtype=torch.float32, device=device) * 0.5 + 0.5).half()
        assignments = rows * TOPK
        # zeros not empty: the buffers-finite check scans full buffers, and classic-allocator
        # (EXL3_EXPANDABLE_SEGMENTS=0 pin) padding garbage is often NaN; written-region NaN is
        # still caught. Unwritten padding is never read (accuracy checks pass), so zeros is safe.
        gu_had = torch.zeros((2 * assignments, HIDDEN), dtype=torch.float16, device=device)
        gu_out = torch.zeros((2 * assignments, INTER), dtype=torch.float16, device=device)
        down_had = torch.zeros((assignments, INTER), dtype=torch.float16, device=device)
        down_out = torch.zeros((assignments, HIDDEN), dtype=torch.float32, device=device)
        output = torch.zeros((rows, HIDDEN), dtype=torch.float32, device=device)
        table_args = (tables.gate_trellis, tables.gate_suh, tables.gate_svh,
                      tables.up_trellis, tables.up_suh, tables.up_svh,
                      tables.down_trellis, tables.down_suh, tables.down_svh,
                      tables.gate_K, tables.up_K, tables.down_K,
                      tables.gate_ks, tables.up_ks, tables.down_ks)
        if rows <= 16:
            ext.exl3_moe_mk(x, output, sel, w, *table_args,
                            gu_had, gu_out, down_had, down_out)
            mode = "decode"
        else:
            order = torch.argsort(sel.reshape(-1), stable=True)
            expert_count = torch.bincount(sel.reshape(-1), minlength=EXPERTS + 1)
            expert_offsets = torch.empty((EXPERTS + 1,), dtype=torch.long, device=device)
            inverse_order = torch.empty((assignments,), dtype=torch.long, device=device)
            expert_chunks = torch.empty((EXPERTS * (2048 // 16 * TOPK),), dtype=torch.int,
                                        device=device)
            chunk_count = torch.empty((1,), dtype=torch.int, device=device)
            ext.exl3_moe_mk_prefill(x, output, sel, w, order, expert_count, *table_args,
                                    gu_had, gu_out, down_out,
                                    expert_offsets, inverse_order, expert_chunks, chunk_count)
            mode = "prefill"
        if mode == "prefill":
            cnt = expert_count[:EXPERTS]
            print(f"  rows={rows} x{XSCALE}{' uniform' if UNIFORM_SEL else ' ragged'}: "
                  f"expert counts min/med/max {cnt.min().item()}/{int(cnt.median().item())}/"
                  f"{cnt.max().item()}, chunks={chunk_count.item()}", flush=True)
        bad = []
        for name, t in (("gu_had", gu_had), ("gu_out", gu_out), ("down_out", down_out),
                        ("output", output)):
            nan_n = int(torch.isnan(t).sum().item())
            inf_n = int(torch.isinf(t).sum().item())
            if nan_n or inf_n:
                idx = torch.nonzero(torch.isnan(t) | torch.isinf(t), as_tuple=False)[:3].tolist()
                bad.append(f"{name}({nan_n}n/{inf_n}i@{idx})")
        check(f"{mode} rows={rows} buffers finite", not bad, "; ".join(bad))
        # fp64 truth per token (first 256 tokens for very large rows; NaN scan above is full;
        # TRUTH_CAP experts only — the fp64 Hadamard per expert dominates runtime, and the
        # NaN localization above is truth-free)
        ntruth = min(rows, 256)
        worst = 0.0
        ncovered = 0
        for token in range(ntruth):
            truth = oracle_row(x[token], sel[token], w[token], gates, ups, downs, cache)
            if truth is None:
                continue
            ncovered += 1
            d = float((output[token].double() - truth).abs().max())
            # NaN/inf output must fail loudly: python max() silently swallows NaN
            worst = max(worst, d) if d == d and d != float("inf") else float("inf")
        check(f"{mode} rows={rows} vs fp64 truth ({ncovered}/{ntruth} tok, cap {TRUTH_CAP})",
              worst <= BAR, f"max abs {worst:.6f} <= {BAR}")

    # --- router equivalence (synthetic gate; the kernel vs the fp32 torch fallback) ---
    gen = torch.Generator(device=device).manual_seed(21)
    base = torch.arange(EXPERTS, device=device, dtype=torch.float32)  # arange takes no generator; deterministic anyway
    gate = (base.view(1, -1) + torch.randn(HIDDEN, EXPERTS, generator=gen, device=device)
            * 0.01).half()  # expert rows well separated -> tie-free top-8
    for rows in (1, 16):
        y = (torch.randn(rows, HIDDEN, generator=gen, device=device, dtype=torch.float32)
             * 0.5).half()
        gate_t = gate.T.contiguous()
        scores = torch.empty((rows, EXPERTS), dtype=torch.float32, device=device)
        sel_k = torch.empty((rows, TOPK), dtype=torch.long, device=device)
        w_k = torch.empty((rows, TOPK), dtype=torch.float16, device=device)
        ext.routing_std_gfx12_bsz1(y, gate_t, scores, sel_k, w_k)
        logits = y.float() @ gate.float()
        top_v, sel_t = torch.topk(logits, TOPK, dim=-1)
        w_t = torch.softmax(top_v, dim=-1).half()
        same_sel = bool((torch.sort(sel_k, dim=-1).values == torch.sort(sel_t, dim=-1).values).all())
        worst_w = float((w_k.float() - w_t.float()).abs().max())
        check(f"router rows={rows} selection == torch topk", same_sel)
        check(f"router rows={rows} weights", worst_w <= 1e-3, f"max abs {worst_w:.2e}")

    if FAILURES:
        print(f"ORACLE FAIL: {len(FAILURES)} check(s): {FAILURES}", flush=True)
        return 1
    print("ORACLE PASS", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())