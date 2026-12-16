#!/usr/bin/env bash
# gfx1201 Qwen4 grouped-MoE validation kit. Run on the gfx1201 box with the GPU free.
#
#   Sync the repo from your dev checkout first (this branch is not published yet):
#     rsync -a --exclude '.venv*' --exclude 'build/' --exclude 'exllamav3_ext*.so' \
#       ~/exllamav3-amd/ <user>@<gfx1201-box>:~/exllamav3-amd/
#   Build the gfx1201 wheel (tools/strix_halo/rebuild.sh FULL=1 — headers changed), then:
#     bash qwen4_gpu_validation.sh
#
# Gates (measured anchors in the notes and commit messages):
#   1 grouped-MoE oracle: mk kernels vs fp64 Hadamard truth, bar 0.0078 abs, rows {1,6,16,32};
#     run on BOTH packs so the K census covers 3..8 (4.65: K4/5/6/8, 3.27: K3 row)
#   2 tie_check: 16/16 top-1 agreement, zero flips
#   3 PPL: eval/ppl.py -r 20 -l 1024 within 0.031 of 8.147951 (4.65 gemv anchor)
#   3b grouped-off PPL (EXL3_HIP_MOE_GROUPED=0) — must reproduce the baseline dispatch anchor
#   4 six-prompt mean x2 at ndt=2 dc=0.4 dynamic (baseline 16.54/18.08) AND ndt=2 dc=0.3
#     dynamic (profiler's flagged best, 17.83/18.05); grouped decode should materially beat
#     these (expect >=~30; report honestly either way)
#   5 censuses: Qwen4 grouped kernels fire (name+count); FN dispatch regression
#   5c EXL3_BLOCK_GRAPH=1 debug re-run: the graph gate now accepts support_hip_mk, so
#      captures are ATTEMPTED for the GDN blocks; known Phase R issue: a block whose mlp
#      falls back to the torch/fused branch hits expert_count.tolist() (block_sparse_mlp.py
#      :1598) inside capture → capture_error; the debug counters are the finding
set -u
REPO="${REPO:-$HOME/exllamav3-amd}"
VENV="${VENV:-$REPO/.venv-gfx1201}"
PY="$VENV/bin/python"
MODELS="${MODELS:-$HOME/models}"
PACK465="${PACK465:-$MODELS/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw}"
PACK327="${PACK327:-$MODELS/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw}"
TS=$(date +%Y%m%d_%H%M%S)
LOG=/tmp/qwen4_kit_$TS.log
rc=0
say() { echo "== $* ==" | tee -a "$LOG"; }
step() { # step <name> <cmd...>
    local name="$1"; shift
    say "$name"
    "$@" 2>&1 | tee -a "$LOG"
    if [ "${PIPESTATUS[0]}" -eq 0 ]; then say "  OK   $name"; else say "  FAIL $name"; rc=1; fi  # pipeline status was tee's: oracle failures always read OK
}
cd "$REPO" || exit 1
say "kit log: $LOG   pack: $PACK465"

# 1. grouped-MoE oracle (fp64 truth + router equivalence), 4.65 pack
export EXL3_TEST_MODEL="$PACK465"
export MODEL="$PACK465"   # prompt_sweep / decode_census / tie_check read MODEL
step "1 oracle (4.65 pack)" "$PY" tools/strix_halo/qwen4_grouped_oracle.py
# 1b. same oracle on the 3.27 pack (K3 row — covers the 3..8 census)
if [ -d "$PACK327" ]; then
    EXL3_TEST_MODEL="$PACK327" step "1b oracle (3.27 pack)" \
        env EXL3_TEST_MODEL="$PACK327" "$PY" tools/strix_halo/qwen4_grouped_oracle.py
else
    say "  WARN 3.27 pack missing — K3 not oracle-covered"
fi

# 2. tie_check (top-1 agreement across knob variants)
say "2 tie_check"
MODEL="$PACK465" NTOK=16 "$PY" tools/strix_halo/tie_check.py EXL3_HIP_MOE_GROUPED 0 1 2>&1 | tee -a "$LOG"
grep -qE "argmax flips: 0 / 16" "$LOG" || { say "  FAIL tie_check: top-1 flips over 16 positions (see margins above)"; rc=1; }

# 3. PPL gate (within 0.031 of the 4.65 gemv anchor 8.147951)
say "3 PPL (-r 20 -l 1024)"
"$PY" eval/ppl.py -m "$PACK465" -r 20 -l 1024 2>&1 | tee -a "$LOG"
ppl=$(grep -oE "Perplexity[^0-9]*[0-9]+\.[0-9]+" "$LOG" | tail -1 | grep -oE "[0-9]+\.[0-9]+")
if [ -n "${ppl:-}" ]; then
    awk -v p="$ppl" 'BEGIN{d=p-8.147951; if(d<0)d=-d; exit !(d<=0.031)}' \
        && say "  OK   PPL $p within 0.031 of 8.147951" \
        || { say "  FAIL PPL $p outside 0.031 of 8.147951"; rc=1; }
else
    say "  FAIL could not parse PPL from log"; rc=1
fi
# 3b. grouped-off PPL: the escape hatch must reproduce the baseline dispatch exactly
say "3b PPL grouped-off (EXL3_HIP_MOE_GROUPED=0)"
EXL3_HIP_MOE_GROUPED=0 "$PY" eval/ppl.py -m "$PACK465" -r 20 -l 1024 2>&1 | tee -a "$LOG"
ppl3b=$(grep -oE "Perplexity[^0-9]*[0-9]+\.[0-9]+" "$LOG" | tail -1 | grep -oE "[0-9]+\.[0-9]+")
if [ -n "${ppl3b:-}" ]; then
    awk -v p="$ppl3b" 'BEGIN{d=p-8.147951; if(d<0)d=-d; exit !(d<=0.031)}' \
        && say "  OK   grouped-off PPL $p within 0.031 of 8.147951" \
        || { say "  FAIL grouped-off PPL $p outside 0.031 of 8.147951"; rc=1; }
else
    say "  FAIL could not parse grouped-off PPL from log"; rc=1
fi

# 4. six-prompt means x2: dc=0.4 (baseline config) then dc=0.3 (profiler's best)
for cfg in "0.4" "0.3"; do
    for run in 1 2; do
        say "4 prompt_sweep ndt=2 dc=$cfg run$run"
        NDT=2 DC="$cfg" "$PY" tools/strix_halo/prompt_sweep.py 2>&1 | tee -a "$LOG"
    done
done
say "  NOTE compare 'mean' tok/s rows: baseline dc04 16.54/18.08, dc03 17.83/18.05"

# 5. decode census: grouped kernels must fire on Qwen4; FN pack unchanged
say "5 decode census (Qwen4)"
C54="/tmp/qwen4_kit_census465_$TS.log"
MODEL="$PACK465" "$PY" tools/strix_halo/decode_census.py > "$C54" 2>&1 || true
tee -a "$LOG" < "$C54"
mk_n=$(awk '/moe_mk_decode_kernel/{s+=$1} END{print s+0}' "$C54")
if grep -qE "moe_mk_decode_kernel|routing_std_topk_gfx12|moe_had_rows" "$C54"; then
    say "  OK   grouped kernels fire on Qwen4 (moe_mk_decode calls=$mk_n)"
else
    say "  FAIL no grouped kernels in Qwen4 census — dispatch fell through"; rc=1
fi
say "5b decode census (FN pack — old kernels must still fire)"
if [ -d "$MODELS/Qwen3.8-Flash-Next-EXL3" ]; then
    C5F="/tmp/qwen4_kit_censusFN_$TS.log"
    MODEL="$MODELS/Qwen3.8-Flash-Next-EXL3" "$PY" tools/strix_halo/decode_census.py > "$C5F" 2>&1 || true
    tee -a "$LOG" < "$C5F"
    if grep -qE "exl3_gemv" "$C5F"; then
        say "  OK   FN dispatch still fires legacy gemv (dense loop)"
    else
        say "  FAIL FN census shows no exl3_gemv — dispatch regressed"; rc=1
    fi
    if grep -qE "moe_mk_decode" "$C5F"; then
        say "  FAIL FN census shows mk kernels — FN must not take the mk route"; rc=1
    fi
else
    say "  WARN FN pack not at $MODELS/Qwen3.8-Flash-Next-EXL3 — skip FN census"
fi
# 5c. block-graph re-run: gate accepts support_hip_mk; capture_error on fallback-branch
#     tolist (:1598) is the known Phase R finding — counters below are the deliverable
say "5c BLOCK_GRAPH debug run (bench_mtp -g, 64 tokens)"
EXL3_BLOCK_GRAPH=1 EXL3_BLOCK_GRAPH_DEBUG=1 "$PY" tools/strix_halo/bench_mtp.py -g -m "$PACK465" 2>&1 | tee -a "$LOG" || true
grep -iE "capture|decline|graph" "$LOG" | tail -20 | tee /tmp/qwen4_kit_graph_tail_$TS.log

# 6. 3.27 fallback row (optional)
if [ -d "$PACK327" ]; then
    say "6 PPL (3.27 fallback pack, anchor 8.172901)"
    EXL3_TEST_MODEL="$PACK327" "$PY" eval/ppl.py -m "$PACK327" -r 20 -l 1024 2>&1 | tee -a "$LOG" || true
fi

say "kit rc=$rc (log: $LOG)"
exit $rc