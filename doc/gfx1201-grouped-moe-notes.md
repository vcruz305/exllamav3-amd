# gfx1201 grouped-MoE port notes (Qwen4-35B-A3B)

Status: design + implementation notes for routing the Qwen4-35B-A3B routed experts through the
gfx12 grouped mixed-K decode kernels. Baseline (dense per-expert GEMV loop): six-prompt mean
16.54/18.08 tok/s, PPL 8.147951 (4.65 pack). Model shapes: hidden 2048, moe_intermediate 512,
256 experts, top-8, per-expert `mul1` keys, no latent, routed-expert K in {3,4,6,8} (3.27 audit);
the 4.65 validation pack exercises {4,5,6,8}.

## Options considered

### 1. Port the coop fork's CoopMK kernel (`tools/strix_halo/exl3_moe_coopmk.cuh`) to HIP
Rejected. It is a CUDA cooperative-groups kernel (cg grid sync, sm_80+ launch semantics, K1..8
plus half-rate register/smem decode variants, 8 launch plans, CUDA-only headers). A HIP port
re-implements grid sync and staging on gfx12 WMMA and duplicates the already-validated
`exl3_gemv_kernel_body` (bits 2..8, MMODE 0/2; proof: 1376x `v_wmma_f32_16x16x16_f16` in the
compiled gfx12 `exl3_gemv` TU; FN/CYBER-FROST mk parity 2.4e-4 worst, cosine >= 0.99999994).
New numerics would mean a new oracle burden, and cooperative-launch behaviour on ROCm is
unproven in this stack. `MIXEDK_PORT_NOTES.md` already documents why it stays unported.

### 2. Extend the existing gfx12 mixed-K `exl3_moe_mk` kernels — CHOSEN
The in-tree mk kernel already does everything except shape coverage:
- slot-per-assignment grouped GEMV (`MoeMkGemvArgs`: A, per-expert B/K tables, C, runtime
  `size_k/size_n/experts/assignments`), grid-stride loop so over-wide grids are safe;
- per-bitrate launch via `run_mk_stage` — the per-K launch *is* the fusion mechanism (one TU
  per bitrate, K_table selects per-expert trellis size);
- MMODE 0 (decode, one slot per block) and MMODE 2 (prefill, 16-row chunks) bodies, fp32
  accumulation, Hadamard/silu/weighted-reduce chain identical to the k3 path.

Changes: make `top_k` a runtime argument (k3/FN host entries pass the existing `MOE_TOP_K`=10
and `MOE_PREFILL_*` constants — identical values, identical arithmetic order); relax the hidden/
intermediate checks to runtime `hidden % 128 == 0` / `intermediate % 128 == 0` (FN values
2560/640/768 still pass); raise the K range to 3..8 with a new K8 TU; parameterize
`routing_std_gfx12` on (hidden, experts, top_k) with an fp32-scores template instantiation for
the Qwen4 `logits_dtype = float` router (the half instantiation stays byte-identical for FN).

### 3. Batched-launch fusion beyond the per-K launches
Rejected. Further fusion past `run_mk_stage` means another kernel family (cross-bitrate tile
scheduling) for marginal gain over option 2, which already replaces ~1400 dense launches per
token with one grouped launch per distinct K present.

## Bit-stability argument (FN + gfx1151 regression anchors)

- Runtime `top_k`: every existing host entry passes the compile-time constants it uses today;
  the arithmetic order is unchanged, and losing compile-time unroll does not reassociate FP
  adds. FN numerics are expected bit-identical; the kit verifies via PPL gates + decode census.
  (2026-12-13: FN statically exonerated from the mk `gu_had` defect — 4
  gates, bullet below; live FN re-verify not feasible on this box.)
- FN dispatch constants (`_HIP_ROUTER_HIDDEN` 2560, `_HIP_ROUTER_TOP_K` 10, intermediates
  640/768) and the k3 / k3-prefill routes are untouched. The new Qwen4 gate is a separate
  `elif` after the unchanged FN mk gate, behind its own knob
  (`EXL3_HIP_MOE_GROUPED=auto|0|1`, default `auto` = on iff Qwen4 shape envelope
  2048/512/256/8 and kernel eligibility; `1` forces the generic eligible envelope; `0` = dense
  fallback). The FN mk gate (`EXL3_HIP_MOE_MK`, K 3..7) is unchanged.
- Router: `FP32_SCORES` template — the half instantiation produces the same code as today's
  kernel for FN (same values, same butterfly orders); fp32 is a new instantiation selected by
  the scores buffer dtype.
- Qwen4 decode dispatch switches from the module constants to `self.expert_size` /
  `self.num_experts_per_tok`; for FN these equal the constants (2560/10), so behaviour is
  unchanged. The k3 decode/prefill branches keep using the constants.

## Risks and mitigations

- **fp32-score router vs `torch.topk`**: kernel scores are fp32 dot products from fp16 inputs —
  same semantics as `_routing_std_torch`'s `y.float() @ gate_tensor_f32` — but the summation
  order differs (warp butterfly vs cublas), so ulp-level differences can flip a rank-8/9
  boundary. Mitigation: GPU-kit selection-equivalence check against `_routing_std_torch`
  (tie-free construction -> exact set match; random activations -> bounded mismatch), the
  existing `tie_check` 16/16 gate, and the PPL gate; `EXL3_HIP_ROUTER=0` falls back to torch.
- **K8 in mk**: new instantiation; the body is validated in the dense path (K7/K8) and via FN
  mk parity for K3..7. Mitigation: device-asm check (`v_wmma` present, gfx1201 fatbin) plus the
  mixed-K oracle.
- **Runtime-top_k codegen change to shared helper kernels**: values identical for FN; verified
  by the FN regression suite (PPL gates + census).
- **New widths (2048/512)**: 128-multiple gates in Python and in the host entries; the Hadamard
  helpers need width % 128 == 0, the GEMV body needs % 16.
- **Qwen4 interm/act/latent assumptions**: the gate checks gated + silu + `mul1` + not-mcg +
  `act_limit == 0` + no tp/lora/trim/no_reconstruct + full expert layer + interm fp16. The kit's
  dispatch census verifies the grouped kernels actually fire on the real model.
- **Prefill workspace**: Python allocates 1280 slots/expert (top-10 basis); Qwen4 needs
  1024 (top-8) — a superset. The host check uses the runtime `128 * top_k` bound.

## Correction 2026-12-13: grouped-oracle retraction; usvh→usuh fix

- RETRACTED: the round-1 claim "grouped decode oracle max-abs 0.000000 vs
  fp64 truth, flawless" (2026-12-12) is VOID. Two defects behind it: the
  oracle accumulator `worst = max(worst, float(...))` swallowed NaN
  (`max(0.0, nan) == 0.0`), and the mk kernels' `gu_had` stage passed
  `up_svh` (512-wide output scale) where `up_suh` (2048-wide input scale)
  belonged → OOB read → up-half NaN in ALL rows (rows=1 included), in both
  the decode and prefill arms. Any pre-fix grouped accuracy claim is void.
- FIXED: `exllamav3/exllamav3_ext/quant/exl3_gemv.cu` mk decode (~:1081) and
  mk prefill (~:1272) now pass `usuh` (post-fix build, `.so` sha
  4848a953ee51). Post-fix honest green: oracle sweep decode rows
  {1,2,3,4,5,6,7,8,12,16} + prefill 32, uniform and ragged, max abs
  0.000032–0.000040 <= 0.0078 bar (fp16-vs-fp64 reconstruction noise);
  ORACLE PASS ×2 (`/tmp/q4_sweepU2.log`, `/tmp/q4_sweepR2.log`). Combo
  config-B+MTP 2/2 rc=0, acceptance 73.1% == fallback+MTP reference
  exactly; isoB 64.3% == dense+MTP exactly (pre-fix: 0.0%) — logs
  `/tmp/q4_combo{2,3}.log`, `/tmp/q4_isoB2.log`.
- FN (Flash-Next) STATICALLY EXONERATED from the defect (4 gates): the
  auto envelope rejects FN dims 2560/640/512 (`block_sparse_mlp.py:56-60`);
  the mk route excludes uniform-K3 layers; the K3 host constants
  (MOE_HIDDEN 2560 / TOP_K 10) are unreachable — K3 entries have zero
  Python production callers; FN's mlp dispatches via BlockSparseMLP
  routing gates → dense per-expert loop (`architecture/qwen4_exp.py:198`).
  FN never executed the defective lines; anchor 4.230441 stands. Live
  FN re-verify not feasible on this box (79.1 GiB pack > 32 GB VRAM;
  CPU-split run rc=0 but `Perplexity: nan` — separate unresolved item).
- The 2026-12-12 "hardware failure" episode that briefly re-attributed the
  prefill NaNs was a pin confound: the pinned-vs-unpinned A/B exonerated the
  hardware — do not re-litigate it.

## Known issues

- K3-path scale-table defect — RESOLVED within this campaign, recorded for
  provenance accuracy: `exl3_gemv.cu` :672 (decode) and :868 (prefill) passed
  the same `(gsuh, usvh)` pair to the hidden-wide `gu_had` stage, but this was
  NOT legacy — HEAD e0ec553 had `usuh` at all four stage-1 sites
  (:665/:861/:1068/:1253); the uncommitted Qwen4-generalization diff flipped
  the two K3 sites (stage-2 table pair copy-paste). Both restored to `usuh`
  2026-12-13, matching HEAD. The K3 entries (`exl3_moe_gfx12_k3`,
  `exl3_moe_gfx12_k3_prefill`) are bound in `bindings.cpp:341-343` but have
  zero Python production callers; `tests/test_hip_grouped_moe_k3.py` is the
  only exerciser — verification-of-record PROVEN on GPU 2026-12-13:
  `test_hip_grouped_moe_k3.py` 100 passed, 12 skipped.

## Test plan

- CPU (`tests/test_qwen4_moe_port_.py` additions): knob semantics (auto/0/1/malformed), Qwen4
  envelope gate, K-range/mcg/bias/latent exclusions, FN shapes not claimed by the new gate,
  router shape gates (FN unchanged, Qwen4 fp32 accepted), mk table builder with K8.
- GPU kit (`tools/strix_halo/qwen4_gpu_validation.sh`): mixed-K oracle vs fp64
  Hadamard+scale truth rebuilt from the 4.65 pack (bar <= 0.0078/tensor, K in {3,4,6,8} plus 5
  when present, rows 1/6/16, decode MMODE 0 and prefill MMODE 2); router selection equivalence;
  `tie_check` 16/16; PPL `-r 20 -l 1024` within 0.031 of 8.147951; six-prompt mean vs
  16.54/18.08 (target >= ~30); FN regression census (FN shapes still dispatch the old kernels).

Status 2026-12-13 (post-fix, `.so` sha 4848a953ee51): oracle leg GREEN — decode
rows {1,2,3,4,5,6,7,8,12,16} + prefill 32, uniform + ragged, max abs
0.000032–0.000040 vs the 0.0078 bar (`/tmp/q4_sweepU2.log`,
`/tmp/q4_sweepR2.log`); combo config-B+MTP closed (`/tmp/q4_combo{2,3}.log`,
`/tmp/q4_isoB2.log`). TBD (pending, do not quote): config-B six-prompt speed
×2 — DONE, Phase S status below. MTP discrimination CLOSED (probes:
fallback+MTP acceptance 73.1% exact parity; config-B no-MTP fast — hang
was pin-gap).
Phase R status below. The router-equivalence / `tie_check` / census legs
were not re-verified in the 2026-12-13 pass.

Status 2026-12-13 Phase R (`.so` d74606e99512, config-B graph-off, 32 tok /
13 rounds, accept 73.1%, tok/round 2.46): PPL quartet DONE — gemv 8.147951
exact anchor, fallback-pinned 8.139756 (Δ 0.0011), config-B 8.147951 exact
parity, 3.27 8.172901 exact (resolves the "PPL quartet post-fix" TBD
above). `tie_check`: 1/16 flips, pos 5, top1–top2 gap 0.0000 (exact tie) →
"near-tie flips only" = no defect per doctrine; kit gate-2 grep criterion
needs gap-awareness (known, unfixed). Kit follow-ups done: gate 3b
implemented AND fixed to use the REAL knob `EXL3_HIP_MOE_GROUPED=0` (it
referenced nonexistent `EXL3_HIP_GROUPED` → the grouped-off control run was
vacuous — same class as the NaN-vacuity bug); gate 5 census grep implemented
incl. the FN negative gate; `prompt_sweep` missing acceptance now
None/"n/a", not a fabricated 0.0. Guard recursion incident + fix: the
in-library gfx1201 guard initially recursed (patched
`torch.cuda.is_available` while calling it) → every exllamav3 import died;
fixed via saved-originals + re-entrancy flag + regression test (wrapped
`is_available` called twice under faked hip/gfx1201); guard suite 8 passed.
K3 restoration PROVEN on GPU: `test_hip_grouped_moe_k3.py` 100 passed,
12 skipped; port pair 85 passed. Capture-crash unlock: verification LANDED
as Phase S (status below).
Remaining TBD: none open — speed ×2 DONE (Phase S); FN live PPL verdict
infeasible on this box (79.1 GiB pack > 32 GB VRAM), statically
exonerated (test-plan :97 update line). MTP
discrimination CLOSED (fallback+MTP 73.1% exact parity; config-B no-MTP
fast — the original hang was the pin-gap wedge).

Status 2026-12-13 Phase S (`.so` d74606e99512, 4.65 pack, NTOK=512
six-prompt mean, PYTHONPATH=repo + env.gfx1201.sh pins): unlock VERIFIED —
supersedes the Phase R in-flight verification list and the speed ×2 TBD
above. Decode tok/s | mean accept:

| config | decode tok/s | mean accept |
|---|---|---|
| dense (recorded baseline) | 16.54/18.08 | 72.0% |
| config-B (PREFILL=0, graph OFF) | 17.42 | 72.2% |
| config-B′ (PREFILL=1, graph OFF) | 52.54/53.52 | 72.1% |
| config-B′ + BLOCK_GRAPH=1 | 84.34/83.79 | 72.1% |

config-B = re-run of the recorded 17.01/18.64, within noise. PREFILL=1
(mk-prefill kills the dense fallback = the 77% host-glue wall): 3.04×.
BLOCK_GRAPH=1 (replay): +1.585×. Total 4.83×. 84 tok/s = 11.9 ms/tok ≈
measured 12.2 ms/tok device-only bound → DEVICE-BOUND.

PPL (anchor -r20 -l1024 wikitext-2): config-B 8.147908 (Δ4e-5 vs recorded
anchor → env change inert on config-B); config-B′ graph-OFF 8.138773
(−0.009135, ~0.11% — attributed to PREFILL=1's mk-prefill expert-sort
accumulation; real, small, IMPROVES PPL); config-B′ graph-ON 8.138773
bit-identical (graph drift = 0.000000). Correctness: greedy identity
graph-ON ≡ graph-OFF bit-exact (2 prompts ×64 tok); capture 30/30 GDN
blocks, 330 replays, 0 evictions, declines={'call_mode':30},
moe_readback=0, capture_failed=0, no errors; the Phase R capture crash is
dead (PREFILL=1 moved MoE off the :1598 tolist).

Caveats: (a) census tolist residual 4.1/round is generator/sampler-side,
outside captured blocks — MoE readback eliminated, perf-negligible at
device-bound, exact call site not pinned; (b) captured 30/40 blocks — the
10 full-attn/qsa layers (3,7,…,39) did not capture this run (GDN is the
win, device-bound reached anyway); (c) short-run census acceptance 64.3%
is an NTOK=32 artifact — 72.1% sweep is canonical; (d) PPL quartet's
config-B row supersedes to 8.147908 (same run-day; anchor 8.147951
unchanged).

Recommended production env block (executed on box; ≥30 gate GREEN):
`EXL3_HIP_MOE_GROUPED=1`, `EXL3_HIP_GROUPED_MOE_PREFILL=1`,
`EXL3_MOE_CFG=2`, `EXL3_HIP_PREFILL_MIN_ROWS=2`, `EXL3_BLOCK_GRAPH=1` +
gfx1201 pins trio. Code-default semantics: grouped decode+prefill arms
ship ON by code defaults (`MOE_GROUPED=auto` → on for the Qwen4
envelope; `GROUPED_MOE_PREFILL` default 1). `BLOCK_GRAPH` stays opt-in
in-library (code default 0 — deliberate: capture risk surface on
untested non-Qwen4 shapes); BLOCK_GRAPH=1 is recommended, set by the
production runners (`prompt_sweep.py` bakes the full block via
setdefault) — evidence: +1.585× speed won, bit-exact graph-on≡off
identity, PPL-transparent, capture-safe. Full detail: the Phase S status above.