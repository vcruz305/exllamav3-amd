# gfx1201 load-path memory faults — root causes, fixes, gate status

Date: 2026-12-11. Box: Radeon AI PRO R9700 (gfx1201), 32 CU, 32 GB VRAM, 123 GB RAM. Repo `~/exllamav3-amd`, prebuilt `exllamav3_ext.cpython-314-x86_64-linux-gnu.so` at repo root (shadows site-packages), venv `.venv-gfx1201` (torch 2.14.1+rocm7.2, Python 3.14).

Env on box: `cd ~/exllamav3-amd && export EXL3_VENV=$PWD/.venv-gfx1201 EXL3_REPO=$PWD && source tools/strix_halo/env.gfx1201.sh`
Pins in `env.gfx1201.sh` (all overridable): `EXL3_TRITON_NORM=0`, `EXL3_GR_TRITON=0`, `EXL3_EXPANDABLE_SEGMENTS=0`.

## Summary

1. **Expandable-segments allocator fault** (intermittent, 27B-class loads) — **FIXED**: pin `EXL3_EXPANDABLE_SEGMENTS=0` in `tools/strix_halo/env.gfx1201.sh`.
2. **27B pack ↔ kernel format mismatch** (deterministic) — `SCP_*` branch packs (converter v1.6.7) carry fractional-bit trellises (dim2 ∈ {40,56} = 2.5/3.5 bpw) the kernel can't read. **WRONG PACK, not kernel.** Pre-repush integer-bit revision `SC_4.00bpw_H5_V6` (v1.4.2) downloaded; **oracle PASSES on it**: top1=16/16, max|Δ|=0.441406, gemv=6813 (exact Strix reference count). The 0.488281 max|Δ| reference is pinned to vcruz's Strix-side revision (not reproduced — weights/revision differ).
3. **Flash-Next (Qwen4 slice)** — 80 GB pack cannot load GPU-only on 32 GB (expand ON → error 700; NOSEG → OOM). Runs with **`EXL3_MOE_CPU_SPLIT=384`**: PPL recorded as CPU-split baseline (4.218693 / 4.216884 — targets N/A on discrete due to expert offload). **Flash-Next logits oracle FAILS agreement**: top1=14/16, max|Δ|=1.438477 — deterministic (bit-identical under static swap), per-tensor micro-oracle CLEAN (all 157 K5 + K3 expert/down/lm_head samples: gemv vs fallback ≤0.0078) → system-level amplification, not a per-tensor kernel bug. **Mode-parity PPL also FAILS the 1e-3 rule** (fallback 4.231532 vs gemv 4.216884, Δ0.0146 default; 4.224474 vs 4.218693, Δ0.0058 VIA_F16=0) → the divergence has a quality consequence; waiver not earned. **Localization (reference-free dense probe, 2026-12-12):** seed = layer-0 GDN input-projection fp16 rounding (gemv vs reconstruct — both modes EQUIDISTANT from fp64: L0 in_proj_qkv err 0.012054 vs 0.012050 → **no canonical mode**), amplifier = GDN recurrence (abs Δ 1.4e-4 → 0.81 by L37), discontinuity = MoE top-10 routing flips from layer 2 (sel_maxdiff 73→252→420); CPU-split worker exonerated (its delta is input cascade; gpu_sum_in Δ=2.9e-5). Main's GO-condition (one mode demonstrably tracks fp64) NOT met → **NO-GO stands**; Strix cross-check now advisory (no hardware on hand).
4. Worker off-by-one fixed (`tests/hip_gemv_logits_worker.py`, `max_new_tokens=STEPS`). Oracle line 78 (`gap_mass` assert) patched assert→print on box for diagnostics; local repo copy unpatched — restore or upstream deliberately.

## Fault #1 — expandable-segments allocator (FIXED)

**Symptom.** Intermittent `torch.AcceleratorError: CUDA error: an illegal memory access was encountered` during `model.load`, surfacing at `multilinear.py:106` (`torch.tensor(trellis_ptrs, ...)`, i.e. `attn.py:502 load_local` → SlicedMultiLinear) or at `norm_input.square()`; plus hang mode (load stalls >240–600 s). Only 27B-class loads — 9B clean with expandable ON (~0/14).

**Evidence (clean box, post-reboot; `~/results/diag29.py`).**

| Config | Runs | Result |
|---|---|---|
| expandable ON (default), async | 10 | **4 fail** (3 × illegal-memory-access at load; 1 × hang) |
| expandable ON, serialize (`AMD_SERIALIZE_KERNEL=3 HIP_LAUNCH_BLOCKING=1`) | — | fails (load fault; worker gen fault at `norm_input.square()`) |
| **`EXL3_EXPANDABLE_SEGMENTS=0`, async** | 10 | **0 fail** |
| **`EXL3_EXPANDABLE_SEGMENTS=0` + serialize** | 4 | **0 fail** |
| expandable ON + `EXL3_LOAD_ARENA=0` | 6 | 1 fail — inconclusive |

**Mechanism.** Not fully pinned: all `hipMemCreate`/`hipMemMap`/`hipMemSetAccess` return `hipSuccess`; fault is asynchronous and moves to later sync points; classic allocator never faults. Allocator/VM-level interaction under large deferred-load DMA + expandable segments. `dmesg` unreadable (no sudo); `AMD_LOG_LEVEL=3` shows no VM errors.

**Fix.** `export EXL3_EXPANDABLE_SEGMENTS="${EXL3_EXPANDABLE_SEGMENTS:-0}"` in `tools/strix_halo/env.gfx1201.sh` (overridable per-run).

**Regression.** 9B oracle metrics **identical** expand ON vs NOSEG: top1=16/16, top5_exact=16/16, top5_min_overlap=5/5, max|Δ|=0.058594, worst_step_mean=0.007224, overall_mean=0.004086; routes fallback reconstruct=3397 / reconstruct_slice=128 / hgemm=816; gemv mode gemv=3413 / reconstruct=0.

**Storm/reboot context.** Pre-reboot results contaminated by machine state (box was fork-bombed, rebooted, user added to render/video). 27B fault survived reboot → real. Early-post-boot caveat: first 2 oracle runs failed, then 13+ clean.

## Fault #2 — 27B pack format mismatch (WRONG PACK on SCP_*; pre-repush revision PASSES)

**Symptom (SCP_* tip pack).** `EXL3_GEMV=0` (fallback) 27B generation dies ~3–6 s in: `RuntimeError('packed dimension 2 is incorrect size')` from `reconstruct_hgemm` (`exl3.py:274` → `TORCH_CHECK_SIZE(packed, 2, 256*K/16)`, `quant/reconstruct.hip:163,451`, `quant/pack.hip:81,163`; macro `util.h:34`, string macro-assembled). Generator reaps the exception → worker asserts "produced no token/logit results".

**Root cause.** `exl3.py:104`: `K = trellis.shape[-1] // 16`; kernel requires integer bits per 256-code block (dim2 = 16·K). The `SCP_4.00bpw` tip pack (converter v1.6.7, recipe per-tensor bits 3/4/5/6, ties) stores **61 trellises dim2 ∈ {40,56} = 2.5/3.5 bpw** (n_bytes-verified exact: `layers.0.mlp.gate_proj` (320,1088,40) = 27,852,800 B / 89,128,960 weights = 2.5 b/w; `layers.1.mlp.down_proj` (1088,320,56) = 3.5 b/w). Affected: GDN `in_proj_qkv/z`, MLP `gate/up/down` — every layer. 9B pack dim2 ∈ {64,96} only → works.

**Upstream hardening gap (filed, NOT fixed per decision — no kernel edits).** The gemv entries lack the fallback's `TORCH_CHECK_SIZE(packed, 2, 256*K/16)` validation, so unsupported fractional-bit packs produce **silent garbage instead of erroring**:

```
EXL3_TEST_MODEL=~/models/Qwen3.8-27B-exl3 (gemv mode, NOSEG):
prompt "The capital of France is" → ' a"d6000000000000'
```

Crash-free ≠ correct. Any gemv-mode 27B result on a fractional-bit pack is invalid until the format gap is closed upstream.

**Revision hunt (Hub API) + oracle.** `SCP_*` branches = post-v1.6.7 fractional re-push (SCP_4.00bpw tip 387b844, 2026-11-14; Aug-27 commit d23340a was metadata-only). Pre-repush integer-bit candidates: `4.00bpw` (v1.4.2, head_bits 6, dim2 {64,96}, 0 violations); `SC_4.00bpw_H5_V6` (v1.4.2, head_bits 5, mul1, dim2 {48:34, 64:297, 80:66, 96:4}, 0 violations) — **chosen**, downloaded to `~/models/Qwen3.8-27B-exl3-H5V6` (~16.7 GB; needed `preprocessor_config.json`/`video_preprocessor_config.json`/`chat_template.jinja` fetched separately — first worker run failed `FileNotFoundError` on the former).

**27B oracle on H5V6: PASS (rc=0)** — top1=16/16, top5_exact=16/16, top5_min_overlap=5/5, **max|Δ|=0.441406** (assert ≤0.55 ✓; Strix reference 0.488281 NOT reproduced → reference pinned to a different revision/weights), worst_step_mean=0.066457 (≤0.075 ✓), overall_mean=0.013291 (≤0.05 ✓), gap_mass 2.77e-08. Routes: fallback reconstruct=6797 / reconstruct_slice=128 / hgemm=1632; gemv mode **gemv=6813** (exact Strix reference count) / reconstruct=0. Even the 27B-only branch would pass (6813 ≥ 5000; ≥ 2.5×1632). **The integer-bit pre-repush format works end-to-end on gfx1201; the exclusion is no longer needed for gate passage — but the exact 0.488281 reference needs vcruz's Strix-side pack revision.**

## Flash-Next / Qwen4 slice — CPU-split baseline (runs) + oracle disagreement (open)

Pack: `turboderp/Qwen3.8-Flash-Next-exl3` @ `3.05bpw_h5_ng5`, 80 GB dir (model shards ~46–49 GB + `ngram_embedding.safetensors` 31 GB, NVMe-streamed via `EXL3_NGRAM_STREAM=1` default). Arch **Qwen4ExpForConditionalGeneration** (`qwen4_exp`): 48 layers, hidden 2560, 512 experts top-10, moe_intermediate 640, hybrid GDN/full-attn, vocab 248320. Converter **v1.4.4**; codebook **mul1** ✓ (split requirement); trellis scan: 75,751 keys, dim2 ∈ {48, 64, 80} — **all divisible by 16** ✓. CPU: `avx512_vnni` ✓ (worker: "avx512-vnni, 8 threads"). Layer-split mode = default non-TP `model_ls` path ✓.

**GPU-only is impossible on 32 GB**: expand ON → `stloader: device sync failed: illegal memory access / Error code 700` (both VIA_F16 modes); NOSEG → `Insufficient VRAM in split for model and cache` (`model_ls.py:274`, real OOM).

**Split config that works:** `EXL3_MOE_CPU_SPLIT=384 EXL3_MOE_CPU_THREADS=8` — TAIL [128..512) routed experts of every eligible MoE layer to the CPU worker (static registration; mutually exclusive with `moe_cpu_offload`). N=256 OOMed (head 256 experts/layer ≈ 23 GB GPU + rest > 32 GB); N=384 loads (~11.5 GB GPU experts, ~8 min). Env verified in-process (`/proc/<pid>/environ`: SPLIT=384, THREADS=8; VIA_F16 absent in the default run; PPL#1's launcher carried `env ... EXL3_HIP_F32OUT_VIA_F16=0`, same mechanism proven by its split worker lines).

**PPL (20 rows × 1024 tokens):**
- `EXL3_HIP_F32OUT_VIA_F16=0` + split384: **4.218693** (~12 min total).
- default (no VIA_F16) + split384: **4.216884**.
- Modes diverge by 0.0018 → knob applied. Neither matches Strix GPU-only refs (4.230441 / 4.218831; Δ 0.0117 / 0.0019): with 384/512 experts on CPU (VNNI worker GEMMs) expert-side numerics are CPU-dominated; additionally the fp32-router-logits change (`build_qwen4_block`) may shift the 4.230441 baseline marginally (test-plan Phase 3 caveat; vcruz re-verifies on Strix). **Recorded as CPU-split baseline; exact-match targets N/A on discrete.**
- **Mode-parity check (fallback `EXL3_GEMV=0`, same split env):** default VIA_F16 → **4.231532** (~7 min); VIA_F16=0 → **4.224474** (~7 min). vs gemv-mode baselines (4.216884 / 4.218693): Δ = 0.014648 / 0.005781 — **both > 1e-3 parity threshold → parity FAILS**; the gemv-vs-fallback logit divergence has a measurable PPL consequence. (2×2 quartet, default/VIA_F16=0: gemv 4.216884/4.218693, fallback 4.231532/4.224474.) Logs: `/tmp/ppl_fb_default.log`, `/tmp/ppl_fb_viaf16.log`, queue `/tmp/ppl_fb_queue.log`.

**Throughput baselines (label: CPU-split, NOT the ~40 tok/s Qwen4 GPU expectation):**
- `bench_mtp -mcs 384` (defaults: mtp ON, ndt=4 static, 64 tok): **decode 7.71 tok/s**, acceptance 44.6%, family=1.
- `prompt_sweep` run1 (ndt=2, dynamic, dc=0.4, greedy, 512 tok): rates 20.61/17.89/20.79/17.49/19.91/18.31 → **mean 19.17, median 19.11, mean acc 77.4%**.
- run2: rates 26.84/18.77/19.68/19.28/18.98/18.14 → **mean 20.28, median 19.13, mean acc 77.4%**. Median stable across runs (19.11/19.13); mean drift 1.1 tok/s (first-prompt cache effect). Compare Strix 46–50 tok/s GPU-only; test-plan risk "CPU expert offload likely dead if DDR4 dual-channel — measure once" → measured ~19–20 tok/s.

**Flash-Next logits oracle (split env, gemv vs fallback — kernel-vs-kernel gate): FAILS agreement. Root-cause experiments 1–3 (2026-12-11):**
- Baseline (dynamic placement): both workers load cleanly under split (48-layer CPU workers start; routes: fallback reconstruct=12045 / slice=128 / hgemm=1224; gemv mode gemv=5317 / hgemm=1224 / reconstruct=0 ✓). Logits finite, tokens shape-OK — but **top1=14/16** (assert ==16 fails), top5_exact=15/16, top5_min_overlap=4/5, **max|Δ|=1.438477** (≤0.55 fails), worst_step_mean=0.220919, overall_mean=0.094310, **gap_mass_max=1.53e-05**.
- **Experiment 1 (static placement): hypothesis REFUTED.** Rerun with `EXL3_MOE_CPU_SWAP=0`: top1=14/16, max|Δ|=1.438477, worst_step_mean=0.220919, overall_mean=0.094310, gap_mass=1.525830e-05 — **bit-identical to the dynamic run**. Divergence is deterministic and placement-independent; not cross-process migration nondeterminism. (`block_sparse_mlp_cpu.py:481`: `EXL3_MOE_CPU_SWAP` defaults "1" — all earlier FN runs were dynamic.)
- **Per-step profile** (inline worker runs; `/tmp/fn_fb.pt` + `/tmp/fn_gv.pt`): **divergence present at step 0 (prefill)** — step0 finite max|Δ|=1.438477 (= the overall max), 225,832 vocab positions |Δ|>0.01, 69,949 >0.1; step0 top-5 identical between modes; argmax flips only at **step 3** (margin 0.35) and **step 10** (margin 0.055) — borderline. Separately: fallback emits **-inf at exactly 243 padding vocab positions per step** (IDs ≥248077, padded vocab 248320), gemv finite there (the oracle's tolerated `allowed` pattern); gap_mass >1e-6 only at steps 10 (1.53e-05) and 15 (1.36e-05). No late-step accumulation — single-pass divergence propagates.
- **Experiment 2 (mixed-K micro-oracle, box `~/micro_k_oracle.py`): per-tensor CLEAN.** Census: 18,589 GPU-resident LinearEXL3 modules — K=3: 18,432 (= 128 head experts/layer × 48 layers × 3 projections), K=5: 157 (attn/GDN/dense), **K=4: none on GPU** (the 2 rare dim2=64 trellises live in the CPU tail; the CPU worker computes them via `ext.reconstruct` in BOTH modes → not a differentiator). Tested ALL 157 K5 + K3 down_proj (in=640) + K3 head experts at layers 0/mid/47 + lm_head (out≥200K), rows=1 and 6, fp16 inputs, fp32 reference via `get_weight_tensor()`: **gemv_vs_fb ≤ 0.007812 on all 352 tests**; both paths track the reference (worst eg≈ef≈0.007). One K5 module shows gemv_vs_ref=fb_vs_ref=3.210090 with eg≈ef identical to 6 decimals and gemv_vs_fb ≤0.0078 → **reference-side artifact** (`get_weight_tensor` basis assumption breaks there — likely lm_head), not a kernel bug.
- **Conclusion (per Main's tree: all clean → divergence non-MoE per-tensor):** ~1e-3 per-tensor rounding differences amplify across 48 layers — MoE top-10 expert selection flips on borderline tokens (discontinuous top-k over ~1e-3 gate-logit differences) and/or GDN recurrent accumulation — producing the broad step-0 logit divergence with top-5 agreement intact. **Decisive next test: Strix-side FN oracle (gemv vs fallback) — Strix ~14/16 → architecture amplification (pack-specific, not gfx1201); Strix 16/16 → gfx1201 rounding larger.** Routing-flip confirmation needs hidden-state/gate instrumentation (worker has no DUMP mode; profile done inline instead).
- **Split-env statement:** the 9B oracle and both 27B oracle runs used NO split env (`EXL3_TEST_MODEL` only — both fit VRAM); only Flash-Next runs used `EXL3_MOE_CPU_SPLIT=384` (PPL, bench, sweep, oracle; dynamic placement by default, static in Experiment 1).
- **Step-3/10 flip pairs (decoded from `/tmp/fn_fb.pt`, tokenizer from pack):** same top-3 candidates in both modes, order swaps only. Step 3: fb `#` (14.125) > `The` (13.516) > `248068`=`' (13.172); gv `248068` (13.773) > `#` (13.578) > `The` (13.344). Step 10: fb `1` (9.742) vs `中国` (96328, 9.734) — margin **0.008**; gv flips to `中国` (9.797) > `1` (9.766). Generated sequence (forced, identical): `' Paris.\n\n# 2026年1月1日起，一批'` — both candidates plausible continuations; flips are coin-flip margins, not semantic breakage.
- **Provenance:** repo `https://github.com/vcruz305/exllamav3-amd.git` @ `main`/`e0ec553`, ~30 uncommitted files on box (gfx1201 build fixes, qwen4_moe port, env pins, oracle diagnostic patch). Pack `turboderp/Qwen3.8-Flash-Next-exl3` @ `3.05bpw_h5_ng5`.

**Verdict framing (per Main):** "GPU-kernel numerics validated via 9B oracle (exact gate) + Flash-Next oracle agreement; Flash-Next PPL recorded as CPU-split baseline (targets N/A on discrete due to expert offload) — GPU-only PPL achievable only on a card ≥ 64 GB or unified memory." Status: 9B oracle **green**; 27B oracle **green** on H5V6; Flash-Next **oracle agreement FAILS** (14/16, maxΔ 1.44 — deterministic, per-tensor clean → system amplification); **mode-parity PPL FAILS** (fallback vs gemv Δ 0.0146/0.0058 > 1e-3) → waiver not earned; PPL baselines recorded. **Localization probe (2026-12-12): no canonical mode** — seed leaves equidistant from fp64 in both modes; GO-by-mode condition unmet.

**Qwen4 slice GO/NO-GO: NO-GO.** 9B green ✓; 27B green on H5V6 (exact-reference caveat) ✓; Flash-Next PPL recorded as CPU-split baseline ✓; **Flash-Next kernel agreement ✗** (deterministic; localized 2026-12-12: fp16-rounding seed × GDN recurrence amplification × MoE top-10 routing flips — no wrong kernel, and **no canonical mode**: both equidistant from fp64 at the seed); **mode-parity PPL ✗** (fallback vs gemv Δ 0.0146 default / 0.0058 VIA_F16=0, both > 1e-3) → per Main's decision rule the agreement leg is NOT waived, and the mode-conditioned GO (run Qwen4 gates under the fp64-tracking mode) is **unavailable** — no mode tracks fp64 better. Full packet to vcruz (advisory section below).

## Divergence localization — FN gemv-vs-fallback (gfx1201, reference-free, 2026-12-12)

**Method.** Repo modules are plain classes (no nn.Module hooks); `forward_ls`/`prefill_ls` call `module.forward(x, params)` via attribute lookup (model_ls.py:310/329) → instance-level forward patching. Two probe generations under box `~/results/`: phase 1 = flat `model.modules` + CPU-split seams (`probe_fn.py`, `compare_probe.py`; 149 capture points; dumps `/tmp/probe_gemv.pt`, `/tmp/probe_fb.pt`); phase 2 = dense recursive subtree wrap + PRE-CALL seam-argument capture (`probe_fn2.py`, `compare_probe2.py`; 82,987 objects walked → 720 (gemv) / 2073 (fb) capture points; dumps `/tmp/probe2_gemv.pt` 205 MB, `/tmp/probe2_fb.pt` 267 MB; compare log `/tmp/probe2_cmp.log`). Env both runs: `EXL3_MOE_CPU_SPLIT=384 EXL3_MOE_CPU_THREADS=8 EXL3_MOE_CPU_SWAP=0` + `env.gfx1201.sh` pins; oracle prompt, `max_new_tokens=2` (call0 = 5-token prompt pass, x=(1,5,2560)). Caveat: the fb dump recorded 1353 extra decode-pass points (decode capture asymmetry between modes — graph replay vs eager); call0 comparison covers all 720 gemv points incl. every seed/leaf/seam → verdict unaffected.

**Findings (temporal, call0/prefill).** Embedding + hc_expand bit-identical. Seed: layer-0 GDN input projections differ sub-threshold — `layers.0.linear_attn.in_proj_qkv` max|Δ|=1.4e-4 (rel 2.2e-6), `in_proj_z` 1.8e-4. Within layer 0, GDN recurrence + norm amplifies ×~14 (mlp input `y_in` Δ=1.95e-3); first point over 1e-3 rel = `layers.0.mlp.cpu_split_combine` (rel 2.4e-3) — but its GPU routed sum is nearly identical (`gpu_sum_in` Δ=2.9e-5): the flagged Δ is the CPU-partial contribution fed by the already-diverged y; the CPU worker is deterministic → **exonerated** (its delta is input cascade, not cause). Routing holds L0-1 (`sel_equal=True`; gate-logit Δ 2.4-3.7e-4); **top-10 selection flips from layer 2** (`sel_maxdiff` 73→252→420 at L2/3/4; rw Δ 4.3e-4–1.7e-3) → discontinuous expert-swap jumps (`cpu_split_combine` rel 0.11–0.13 at L3/4). Per-layer first-flag grows through the stack: L1 `linear_attn.norm` rel 4.1e-3 (abs 7.8e-3) → L2 `in_proj_qkv` rel 1.1e-3 (abs 1.5e-2) → GDN layers reach abs 0.81 @L37 (rel 5.4e-2); self-attn layers flag at `indexer.index_qk_proj` (L3/7/11/…/47). call0 divergent count: 642/720.

**fp64 truth-check** (`~/results/fp64_truth.py`; y64 = x.double() @ `get_weight_tensor()`.double() + bias, per mode's captured call0 inputs): seed leaves EQUIDISTANT from fp64 in both modes — L0 `in_proj_qkv`: gemv max|Δ|=0.012054 vs fb 0.012050 (rel 1.93e-4 both); L0 `in_proj_z`: 0.006133 vs 0.006142; L2 `in_proj_qkv`: gemv 0.001748 vs fb 0.001776 (gemv 1.6% closer — noise). The gemv-vs-fb delta ≈ each mode's own fp64 error → divergence is irreducible fp16 compute rounding (different accumulation order), **not a wrong kernel, and no canonical mode exists**. (GDN per-head norm resists generic-RMS recompute — weight (128,) per head; not a seed regardless.)

**Verdict.** Mechanism = fp16 kernel-rounding seed (both modes equally valid) × GDN recurrent amplification (48 layers) × MoE top-10 routing discontinuity (flips from L2). Main's GO condition ("one mode demonstrably tracks fp64") **NOT met** → **NO-GO stands**; parity-PPL failure (Δ0.0146/0.0058) unchanged. No `EXL3_GEMV` setting is privileged for Qwen4 gates on fp64 grounds; gates should treat gemv/fallback as two valid fp16 orderings, and any bit-level parity expectation as unachievable.

**Official gfx1201 baselines (re-pinned 2026-12-12):** 9B oracle PASS max|Δ|=0.058594, overall_mean=0.004086; 27B oracle **max|Δ|=0.441406** on `SC_4.00bpw_H5_V6` (0.488281 RETIRED as unreproducible — pinned to a Strix-side revision vcruz no longer has); FN oracle 14/16, max|Δ|=1.438477, gap_mass 1.53e-05; FN PPL quartet gemv 4.216884/4.218693, fallback 4.231532/4.224474; bench_mtp 7.71 tok/s (ndt=4 static); prompt_sweep 19.17/20.28 tok/s mean.

## Gate transcripts (clean box, post-reboot, pinned env)

| Gate | Result |
|---|---|
| 9B oracle (`~/models/Qwen3.5-9B-exl3`) | **PASS** — fallback & gemv 16/16 top1, max\|Δ\|=0.058594, overall_mean=0.004086; identical expand ON vs NOSEG |
| 27B oracle (`SCP_4.00bpw` tip pack) | **BLOCKED — wrong pack** (fallback RuntimeError; gemv silent garbage) |
| 27B oracle (`SC_4.00bpw_H5_V6` pre-repush) | **PASS** — 16/16, max\|Δ\|=0.441406, gemv=6813 (Strix ref count exact); 0.488281 ref not reproduced (revision) |
| Flash-Next PPL (`-r 20 -l 1024`, split384) | **Baseline recorded**: 4.218693 (VIA_F16=0) / 4.216884 (default); Strix refs N/A on discrete |
| Flash-Next PPL fallback mode (`EXL3_GEMV=0`, split384) | **4.231532** (default VIA_F16) / **4.224474** (VIA_F16=0); mode-parity vs gemv **FAILS** 1e-3 rule (Δ 0.0146 / 0.0058) |
| Flash-Next oracle (split env) | **FAIL agreement** — top1=14/16, max\|Δ\|=1.438477, gap_mass=1.53e-05; static-swap rerun BIT-IDENTICAL; per-step: divergence at step 0 (prefill); micro-oracle clean (≤0.0078/tensor) → system amplification; Strix comparison pending |
| FN divergence localization (dense probe, reference-free) | **seed** = L0 `linear_attn.in_proj_qkv/z` fp16 rounding (rel 2.2e-6); first >1e-3 = `layers.0.mlp.cpu_split_combine` (rel 2.4e-3; GPU-sum Δ only 2.9e-5 → CPU-partial cascade); routing flips from L2 (sel_maxdiff 73/252/420); abs Δ → 0.81 @L37; fp64: gemv 0.012054 vs fb 0.012050 → **no canonical mode** |
| bench_mtp -mcs 384 | **7.71 tok/s** decode, 44.6% acceptance (ndt=4 static, 64 tok) |
| prompt_sweep ×2 (split env) | run1 **mean 19.17 / median 19.11**; run2 **mean 20.28 / median 19.13**; acc 77.4% both |
| Worker off-by-one | **FIXED** — `max_new_tokens=STEPS` |
| Oracle gap_mass assert | patched assert→print on box (diagnostic); repo copy unpatched |

## Repro commands

```bash
cd ~/exllamav3-amd && export EXL3_VENV=$PWD/.venv-gfx1201 EXL3_REPO=$PWD && source tools/strix_halo/env.gfx1201.sh

# 9B oracle (passes):
EXL3_TEST_MODEL=~/models/Qwen3.5-9B-exl3 timeout 500 .venv-gfx1201/bin/python tests/hip_gemv_logits_oracle.py

# 27B pre-repush revision oracle (passes):
EXL3_TEST_MODEL=~/models/Qwen3.8-27B-exl3-H5V6 timeout 900 .venv-gfx1201/bin/python tests/hip_gemv_logits_oracle.py

# Flash-Next PPL with CPU expert split (N=384 works; N=256 OOMs):
EXL3_MOE_CPU_SPLIT=384 EXL3_MOE_CPU_THREADS=8 EXL3_HIP_F32OUT_VIA_F16=0 \
  timeout 7200 .venv-gfx1201/bin/python eval/ppl.py -m ~/models/Qwen3.8-Flash-Next-exl3 -r 20 -l 1024

# Flash-Next logits oracle under the same split env (fails agreement — open item):
EXL3_MOE_CPU_SPLIT=384 EXL3_MOE_CPU_THREADS=8 EXL3_TEST_MODEL=~/models/Qwen3.8-Flash-Next-exl3 \
  timeout 2400 .venv-gfx1201/bin/python tests/hip_gemv_logits_oracle.py

# Mixed-K micro-oracle (Experiment 2): per-tensor gemv vs reconstruct+hgemm vs fp32 reference:
timeout 900 .venv-gfx1201/bin/python ~/micro_k_oracle.py   # box: ~/micro_k_oracle.py; sets split env itself

# Throughput baselines (split env):
EXL3_MOE_CPU_SPLIT=384 EXL3_MOE_CPU_THREADS=8 timeout 1800 .venv-gfx1201/bin/python tools/strix_halo/bench_mtp.py -mcs 384
LABEL="gfx1201-cpusplit384-runN" EXL3_MOE_CPU_SPLIT=384 EXL3_MOE_CPU_THREADS=8 \
  timeout 5400 .venv-gfx1201/bin/python tools/strix_halo/prompt_sweep.py
```

Diagnostics (box `~/results/`): `diag29.py` (phase marks, reaped-error printing), `diag30.py` (text sanity — the garbage transcript above), `diag28.py`, `bisect_load.py` (`BISECT_SYNC=0` never checks GPU errors — weak signal only). Micro-oracle: box `~/micro_k_oracle.py` (Experiment 2; output captured in gate report). Logs: `/tmp/d29_*.log`, `/tmp/d29n_*.log`, `/tmp/ppl_mcs384.log`, `/tmp/ppl_default.log`, `/tmp/bench_mcs.log`, `/tmp/sweep1.log`, `/tmp/sweep2.log`, `/tmp/oracle_fn.log` (pre-patch), `/tmp/oracle_fn2.log` (dynamic), `/tmp/oracle_fn3.log` (static-swap), `/tmp/fn_fb.log`, `/tmp/fn_gv.log`, `/tmp/fn_fb.pt`, `/tmp/fn_gv.pt` (per-step profile inputs), `/tmp/o27h5v6.log` (preprocessor miss), `/tmp/o27h5v6b.log` (PASS), `/tmp/gate_queue*.log`.

## Strix cross-check request (advisory, no hardware on hand)

**FN gemv-vs-fallback oracle disagreement on gfx1201 — scope + advisory ask (vcruz has no Strix hardware on hand; kept for whenever it does).** Repo `vcruz305/exllamav3-amd` @ main/e0ec553 (+ uncommitted gfx1201 build/port changes), pack `turboderp/Qwen3.8-Flash-Next-exl3` @ `3.05bpw_h5_ng5` (converter v1.4.4, mul1, trellis dim2 {48,64,80} all div-16). Box: R9700 gfx1201, 32 CU, 32 GB. 80 GB pack runs only with CPU expert split: `EXL3_MOE_CPU_SPLIT=384 EXL3_MOE_CPU_THREADS=8` (tail [128..512)/512 experts/layer → CPU VNNI worker; static tail registration). Oracle command (static placement): `EXL3_MOE_CPU_SWAP=0 EXL3_MOE_CPU_SPLIT=384 EXL3_MOE_CPU_THREADS=8 EXL3_TEST_MODEL=~/models/Qwen3.8-Flash-Next-exl3 python tests/hip_gemv_logits_oracle.py` (note: line-78 gap_mass assert patched to print on box for diagnostics). Result: **top1=14/16, top5_exact=15/16, max|Δ|=1.438477, worst_step_mean=0.220919, overall_mean=0.094310, gap_mass_max=1.53e-05** — BIT-IDENTICAL under dynamic vs static swap (deterministic, placement-independent). Per-step: divergence present at step 0 (prefill): finite max|Δ|=1.438477, 225,832 vocab positions |Δ|>0.01, 69,949 >0.1; step-0 top-5 identical; argmax flips at step 3 (margin 0.35; candidates `#`/`248068`=`' ) and step 10 (margin 0.055; `1`/`中国`); fallback emits -inf at 243 padding vocab positions (IDs ≥248077, padded 248320), gemv finite there. Per-tensor micro-oracle (all 157 K5 modules + K3 expert/down/lm_head samples, 352 tests): **gemv_vs_fb ≤ 0.007812 everywhere**; K=4 has zero GPU-resident modules (2 rare trellises live in the CPU tail, computed via ext.reconstruct in both modes). Interpretation: ~1e-3 per-tensor rounding amplifies through 48 layers (MoE top-10 routing discontinuity / GDN recurrent accumulation), not a per-tensor kernel bug. **Localized (gfx1201 dense probe, 2026-12-12):** seed = layer-0 GDN input-projection fp16 rounding (both modes equidistant from fp64), amplifier = GDN recurrence (abs Δ → 0.81 @L37), discontinuity = MoE top-10 flips from layer 2; CPU-split worker exonerated — see "Divergence localization" section. **Mode-parity PPL (split384, 20×1024):** gemv default 4.216884 / gemv VIA_F16=0 4.218693 / fallback default **4.231532** / fallback VIA_F16=0 **4.224474** — fallback-vs-gemv Δ 0.0146 (default) and 0.0058 (VIA_F16=0), both above a ~1e-3 statistical-parity threshold: the disagreement has a measurable PPL consequence; NO-GO stands (localization found no canonical mode) and this packet goes in full. (Strix refs for context: default 4.218831, VIA_F16=0 4.230441 — both gemv-mode; no Strix fallback-mode pair recorded.) **Advisory ask (for whenever Strix hardware is available):** run the same oracle on Strix (no split, GPU-only) on this pack — report top1/max|Δ|/per-step profile; Strix ~14/16 → architecture amplification (pack-specific); Strix 16/16 → gfx1201 rounding larger. Separately: 27B oracle on `SC_4.00bpw_H5_V6` (v1.4.2, head_bits 5) PASSES here (top1=16/16, max|Δ|=0.441406, gemv=6813 = Strix reference count) but the recorded 0.488281 max|Δ| reference is NOT reproduced — if your repo/files hold the exact revision that scored 0.488281, please identify it. Also: your Strix `--moe_cpu_split` PPL/throughput numbers, if any, for cross-reference (none found in this repo).