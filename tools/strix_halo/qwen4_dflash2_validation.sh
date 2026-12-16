#!/usr/bin/env bash
# gfx1201 DFlash2 drafter validation kit. Run on the gfx1201 box, GPU free,
# AFTER the dflash2 port is synced and the wheel rebuilt:
#
#   Sync the repo from your dev checkout first (this branch is not published yet):
#     rsync -a --exclude '.venv*' --exclude 'build/' --exclude 'exllamav3_ext*.so' \
#       ~/exllamav3-amd/ <user>@<gfx1201-box>:~/exllamav3-amd/
#   Build the gfx1201 wheel (MAX_JOBS low enough for free RAM; rebuild.sh regenerates
#   dflash2.hip). OOM traps learned on the dev box: (a) cpu/moe_mul1.cpp is the memory
#   hog (-g -O2); if cc1plus gets Killed, hand-compile just that TU with -g0 -O1
#   (perf-neutral, codebook helper) and touch its .o; (b) rebuild.sh force-deletes the
#   bindings + dflash2 objects EVERY run -- for an incremental resume use
#   `ninja -j1` directly in build/temp.linux-x86_64-cpython-314 instead.
#     hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision 162f0a55 \
#         --local-dir ~/models/Qwen4-35B-A3B-Dflash2
#     bash tools/strix_halo/qwen4_dflash2_validation.sh
#
#   Dry-run dress rehearsal (no GPU, no model loads — every python step echoes its exact
#   command instead of running, path checks still execute, missing dirs WARN not FAIL,
#   exits 0 with a checklist of all phases + the env each one exports):
#     DRYRUN=1 bash tools/strix_halo/qwen4_dflash2_validation.sh
#
# Target: Qwen4-35B-A3B SAGE-REXL3 3.27bpw (PACK327). Drafter: DFlash2 (~/models).
#
# Gates:
#   0 preflight: ext.HAS_DFLASH2 + the three dflash2 bindings present; packs on disk
#   1 identity greedy-64 (2 prompts): DFlash2-on (ndt=7, dc=0.3 dynamic) vs draft-off
#     target — token lists must be IDENTICAL (lossless speculation under greedy). Also
#     MTP-path (ndt=3, dc=0.6 dynamic) vs draft-off. On any mismatch: first divergence
#     index, surrounding tokens, and the target's top1-top2 logit margin at that step
#     (a coin-flip margin => tie/numerics; otherwise a drafter/spec bug). Hard gate.
#   2 acceptance stats: per-position drafted/accepted for the DFlash2 run
#   3 six-prompt x2 sweep, ndt=7 dc=0.3 dynamic, NTOK=512: tok/s + accept per prompt and
#     means; compare against the recorded MTP pair (17.83/18.05 tok/s @ ndt=2 dc=0.3
#     dynamic) — report honestly either way
#   4 EXL3_BLOCK_GRAPH=1: gate 1 draft-on vs draft-off re-run, still identical. (DFlash2Block
#     has no maybe_graph_forward, so the drafter is never graph-captured; target-side GDN
#     block captures are expected — the debug counter is reported, not gated.)
set -u
DRYRUN="${DRYRUN:-0}"
REPO="${REPO:-$HOME/exllamav3-amd}"
export REPO   # worker inserts $REPO on sys.path
VENV="${VENV:-$REPO/.venv-gfx1201}"
PY="$VENV/bin/python"
MODELS="${MODELS:-$HOME/models}"
PACK327="${PACK327:-$MODELS/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw}"
DRAFTER="${DRAFTER:-$MODELS/Qwen4-35B-A3B-Dflash2}"
NTOK="${NTOK:-512}"
NDT="${NDT:-7}"
DC="${DC:-0.3}"
TS=$(date +%Y%m%d_%H%M%S)
LOG=/tmp/qwen4_dflash2_$TS.log
rc=0
say() { echo "== $* ==" | tee -a "$LOG"; }
if ! cd "$REPO"; then
    [ "$DRYRUN" = "1" ] || exit 1
    say "  WARN cd $REPO failed (DRYRUN: continuing; echoed commands keep the given REPO)"
fi
say "kit log: $LOG   target: $PACK327   drafter: $DRAFTER"

export EXL3_MOE_CFG="${EXL3_MOE_CFG:-2}"
export EXL3_HIP_PREFILL_MIN_ROWS="${EXL3_HIP_PREFILL_MIN_ROWS:-2}"

# --- the worker (all GPU phases run through it) ---------------------------------------------------------------------
WORKER=$(mktemp /tmp/qwen4_dflash2_worker_XXXXXX.py)
cat > "$WORKER" <<'PYEOF'
"""DFlash2 validation worker. argv[1] = identity | stats | sweep. Env: MODEL, DRAFTER, NTOK,
NDT, DC. Prints machine-readable lines the kit shell greps; exits non-zero on internal errors."""
import json, os, sys, time
import torch
sys.path.insert(0, os.environ.get("REPO", os.path.expanduser("~/exllamav3-amd")))
from exllamav3 import Config, Model, Cache, Tokenizer, Generator, Job
from exllamav3.generator.sampler import GreedySampler

MODEL_DIR = os.path.expanduser(os.environ["MODEL"])
DRAFTER_DIR = os.path.expanduser(os.environ.get("DRAFTER", ""))
MODE = sys.argv[1]
NTOK = int(os.environ.get("NTOK", "512"))
NDT = int(os.environ.get("NDT", "7"))
DC = float(os.environ.get("DC", "0.3"))

IDENTITY_PROMPTS = [
    "Explain gradient descent in two sentences:",
    "Write a Python function that reverses a linked list, with comments:",
]
SWEEP_PROMPTS = [
    "Explain gradient descent in two sentences:",
    "Write a short technical summary of how GPUs execute matrix multiplication:",
    "List the first ten prime numbers and explain what makes a number prime:",
    "Describe the difference between a process and a thread:",
    "Write a Python function that reverses a linked list, with comments:",
    "Summarize the causes of the 1929 stock market crash:",
]

class MarginGreedy(GreedySampler):
    """Greedy + per-round top1-top2 margin capture, so a mismatch can be judged: a tiny margin
    at the diverging step is a coin-flip tie (numerics), a wide one is a real bug."""
    def __init__(self):
        super().__init__()
        self.rounds = []          # (tokens_before, [per-row gap])
        self.tokens = 0
    def forward(self, logits, sequence_ids=None, rand_u32=None, tokenizer=None,
                logit_mask=None, return_state=False):
        with torch.no_grad():
            top2 = logits.float().topk(2, dim=-1).values
            gaps = (top2[..., 0] - top2[..., 1]).reshape(top2.shape[0], -1)
            self.rounds.append((self.tokens, gaps.min(dim=-1).values.tolist()))
            self.tokens += int(logits.shape[0])
        return super().forward(logits, sequence_ids, rand_u32, tokenizer,
                               logit_mask=logit_mask, return_state=return_state)

config = Config.from_directory(MODEL_DIR)
model = Model.from_config(config)
tok = Tokenizer.from_config(config)
# Model.load() allocates cache tensors for every Cache attached at load time: build all
# main-model caches BEFORE the load, or cache.initialized stays False and iterate() asserts
cache_a = Cache(model, max_num_tokens=4096, max_history=0)           # draft-off
cache_m = Cache(model, max_num_tokens=4096, max_history=3)           # MTP path
cache_d = Cache(model, max_num_tokens=4096, max_history=max(NDT, 1)) # DFlash2 path
model.load(progressbar=False)

def run_generator(generator, prompts, n):
    ids_out, stats = [], []
    sampler = MarginGreedy()
    for p in prompts:
        ids = tok.encode(p, add_bos=True)
        job = Job(input_ids=ids, max_new_tokens=n, sampler=sampler)
        generator.enqueue(job)
        got = []
        while generator.num_remaining_jobs():
            for r in generator.iterate():
                if r.get("error"):
                    print("JOB ERROR", r["error"], file=sys.stderr); sys.exit(2)
                t = r.get("token_ids")
                if t is not None:
                    got += t.flatten().tolist()
        ids_out.append(got[:n])
        stats.append({"draft_stats": getattr(job, "draft_stats", None),
                      "rounds": list(sampler.rounds)})
        sampler = MarginGreedy()
    return ids_out, stats

def dflash2_generator(cache):
    dcfg = Config.from_directory(DRAFTER_DIR)
    draft = Model.from_config(dcfg)
    dcache = Cache(draft, max_num_tokens=4096, max_history=max(NDT, 1))
    draft.load(progressbar=False)
    return Generator(model=model, cache=cache,
                     tokenizer=tok, draft_model=draft, draft_cache=dcache,
                     num_draft_tokens=NDT, dynamic_draft_tokens=True, draft_confidence=DC,
                     record_draft_stats=True)

if MODE == "identity":
    # A: draft-off. B: MTP path (the tree's proven speculation stack). C: DFlash2-on.
    gotA, statsA = run_generator(Generator(model=model, cache=cache_a, tokenizer=tok),
                                 IDENTITY_PROMPTS, 64)
    mtp = Model.from_config(config, component="mtp")
    mcache = Cache(mtp, max_num_tokens=4096, max_history=3)
    mtp.load(progressbar=False)
    gotB, _ = run_generator(Generator(model=model, cache=cache_m,
                                      tokenizer=tok, draft_model=mtp, draft_cache=mcache,
                                      num_draft_tokens=3, dynamic_draft_tokens=True, draft_confidence=0.6),
                            IDENTITY_PROMPTS, 64)
    gotC, _ = run_generator(dflash2_generator(cache_d), IDENTITY_PROMPTS, 64)
    out = {"A": [len(x) for x in gotA], "B": [len(x) for x in gotB], "C": [len(x) for x in gotC],
           "AB": gotA == gotB, "AC": gotA == gotC}
    if not (out["AB"] and out["AC"]):
        for tag, got in (("B", gotB), ("C", gotC)):
            for pi, (a, g) in enumerate(zip(gotA, got)):
                if a != g:
                    d = next((i for i, (x, y) in enumerate(zip(a, g)) if x != y), min(len(a), len(g)))
                    # draft-off round d covers exactly token d: its margin decides tie vs bug
                    margin = next((m for (t, m) in statsA[pi]["rounds"] if t == d), None)
                    out["mismatch"] = {"path": tag, "prompt": pi, "first_div": d,
                                       "target_tokens_around": a[max(0, d-4):d+4],
                                       "draft_tokens_around": g[max(0, d-4):d+4],
                                       "draft_off_margins_at_div": margin}
    print("IDENTITY " + json.dumps(out))
elif MODE == "stats":
    got, stats = run_generator(dflash2_generator(cache_d), IDENTITY_PROMPTS, 256)
    drafted = accepted = 0
    per_pos = {}
    for s in stats:
        for rec in (s["draft_stats"] or []):
            position, window, acc = rec[0], rec[1], rec[2]
            drafted += window; accepted += acc
            p = per_pos.setdefault(position, [0, 0]); p[0] += window; p[1] += acc
    print("STATS " + json.dumps({"drafted": drafted, "accepted": accepted,
          "rate": accepted / max(drafted, 1), "per_position": per_pos,
          "tokens": [len(x) for x in got]}))
elif MODE == "sweep":
    rates, accs = [], []
    print(f"{'tok/s':>8} {'accept':>8}  prompt")
    for p in SWEEP_PROMPTS:
        t0 = time.time()
        got, stats = run_generator(dflash2_generator(cache_d), [p], NTOK)
        dt = time.time() - t0
        n = len(got[0])
        drafted = sum(r[1] for s in stats for r in (s["draft_stats"] or []))
        accepted = sum(r[2] for s in stats for r in (s["draft_stats"] or []))
        rate = n / dt if dt > 0 else 0.0
        acc = accepted / max(drafted, 1)
        rates.append(rate); accs.append(acc)
        print(f"{rate:8.2f} {acc:8.3f}  {p[:60]}")
    print(f"MEAN {sum(rates)/len(rates):.2f} tok/s   accept {sum(accs)/len(accs):.3f}")
    print("SWEEP " + json.dumps({"mean_toks": sum(rates)/len(rates),
          "mean_accept": sum(accs)/len(accs), "rates": rates, "accs": accs}))
PYEOF

# --- 0. preflight --------------------------------------------------------------------------------
say "0 preflight"
for d in "$PACK327" "$DRAFTER"; do
    if [ -d "$d" ]; then
        say "  OK   $d"
    elif [ "$DRYRUN" = "1" ]; then
        say "  WARN missing $d (DRYRUN: a real run would FAIL here)"
    else
        say "  FAIL missing $d"; rc=1
    fi
done
PROBE="from exllamav3.ext import exllamav3_ext as ext; assert ext.HAS_DFLASH2, 'HAS_DFLASH2 not set'; _ns=('dflash2_dynconv','dflash2_selector_walk','dflash2_topk'); assert all(hasattr(ext,_n) for _n in _ns), [n for n in _ns if not hasattr(ext,n)]; print('bindings ok')"
probe_cmd=("$PY" -c "$PROBE")
if [ "$DRYRUN" = "1" ]; then
    say "  DRYRUN would run: $(printf '%q ' "${probe_cmd[@]}")"
    say "    gate: 'bindings ok' (HAS_DFLASH2 + dflash2_dynconv/selector_walk/topk)"
else
    if "${probe_cmd[@]}" 2>&1 | tee -a "$LOG" | grep -q "bindings ok"; then
        say "  OK   dflash2 bindings present"
    else
        say "  FAIL dflash2 bindings missing — rebuild the wheel"; rc=1
    fi
fi

# --- 1. identity greedy-64 (hard gate) -------------------------------------------------------------------
say "1 identity greedy-64 (draft-off vs MTP vs DFlash2)"
id_cmd=(timeout 1800 env MODEL="$PACK327" DRAFTER="$DRAFTER" "$PY" "$WORKER" identity)
if [ "$DRYRUN" = "1" ]; then
    say "  DRYRUN would run: $(printf '%q ' "${id_cmd[@]}")"
    say "    gate: '\"AB\": true, \"AC\": true'; on mismatch: first-divergence + margin block, rc=1"
else
    if "${id_cmd[@]}" 2>&1 | tee -a "$LOG" | grep -q '"AB": true, "AC": true'; then
        say "  OK   identity: all three paths token-identical"
    else
        say "  FAIL identity: token lists diverge — see mismatch block above"
        grep -o '"mismatch": {[^}]*}[^}]*}' "$LOG" | tail -1 | tee -a "$LOG"
        rc=1
    fi
fi

# --- 2. acceptance stats ------------------------------------------------------------------------------
say "2 acceptance stats (ndt=$NDT dc=$DC dynamic, 2 prompts x 256 tokens)"
stats_cmd=(timeout 1800 env MODEL="$PACK327" DRAFTER="$DRAFTER" NDT="$NDT" DC="$DC" "$PY" "$WORKER" stats)
if [ "$DRYRUN" = "1" ]; then
    say "  DRYRUN would run: $(printf '%q ' "${stats_cmd[@]}")   (gate: ^STATS line)"
else
    "${stats_cmd[@]}" 2>&1 | tee -a "$LOG" | grep -E "^STATS" || { say "  FAIL stats run"; rc=1; }
fi

# --- 3. six-prompt x2 sweep ----------------------------------------------------------------------------
say "3 sweep ndt=$NDT dc=$DC dynamic NTOK=$NTOK (MTP pair on record: 17.83/18.05 @ ndt=2 dc=0.3)"
sweep_cmd=(timeout 3600 env MODEL="$PACK327" DRAFTER="$DRAFTER" NTOK="$NTOK" NDT="$NDT" DC="$DC" "$PY" "$WORKER" sweep)
for run in 1 2; do
    say "3.$run sweep run"
    if [ "$DRYRUN" = "1" ]; then
        say "  DRYRUN would run: $(printf '%q ' "${sweep_cmd[@]}")   (gate: MEAN/SWEEP lines)"
    else
        "${sweep_cmd[@]}" 2>&1 | tee -a "$LOG" | grep -E "MEAN|SWEEP" \
            || { say "  FAIL sweep run $run"; rc=1; }
    fi
done

# --- 4. BLOCK_GRAPH=1 identity re-run --------------------------------------------------------------------
say "4 EXL3_BLOCK_GRAPH=1 identity re-run (target-side captures expected; drafter not graph-eligible)"
graph_cmd=(timeout 1800 env MODEL="$PACK327" DRAFTER="$DRAFTER" EXL3_BLOCK_GRAPH=1 EXL3_BLOCK_GRAPH_DEBUG=1 "$PY" "$WORKER" identity)
if [ "$DRYRUN" = "1" ]; then
    say "  DRYRUN would run: $(printf '%q ' "${graph_cmd[@]}")"
    say "    gate: '\"AB\": true, \"AC\": true' still identical under BLOCK_GRAPH; divergence rc=1"
else
    if "${graph_cmd[@]}" 2>&1 | tee -a "$LOG" | grep -q '"AB": true, "AC": true'; then
        say "  OK   identity holds under BLOCK_GRAPH=1"
    else
        say "  FAIL identity diverges under BLOCK_GRAPH=1"; rc=1
    fi
fi
if [ "$DRYRUN" != "1" ]; then
    grep -c "capture" "$LOG" >/dev/null 2>&1 && say "  note: block-graph capture lines in log (counts above if debug printed)"
fi

rm -f "$WORKER"
if [ "$DRYRUN" = "1" ]; then
    say "DRYRUN checklist — what WOULD run on the box (GPU free, after rsync + rebuild):"
    say "  kit env:     REPO=$REPO  VENV=$VENV  PY=$PY  MODELS=$MODELS"
    say "               PACK327=$PACK327  DRAFTER=$DRAFTER  NTOK=$NTOK  NDT=$NDT  DC=$DC"
    say "  kit exports: EXL3_MOE_CFG=$EXL3_MOE_CFG  EXL3_HIP_PREFILL_MIN_ROWS=$EXL3_HIP_PREFILL_MIN_ROWS  REPO=$REPO"
    say "  not pinned (code defaults, same env as the MTP record runs): EXL3_HIP_MOE_GROUPED=auto  EXL3_GEMV=1"
    say "  phase 0 preflight  : $(printf '%q ' "${probe_cmd[@]}")"
    say "  phase 1 identity   : $(printf '%q ' "${id_cmd[@]}")   [HARD GATE: draft-off == MTP == DFlash2]"
    say "  phase 2 acceptance : $(printf '%q ' "${stats_cmd[@]}")"
    say "  phase 3 sweep x2   : $(printf '%q ' "${sweep_cmd[@]}")   (vs MTP record 17.83/18.05 tok/s)"
    say "  phase 4 BLOCK_GRAPH: $(printf '%q ' "${graph_cmd[@]}")"
    say "  per-phase env adds: 1 MODEL+DRAFTER | 2 +NDT+DC | 3 +NTOK+NDT+DC | 4 +EXL3_BLOCK_GRAPH=1+EXL3_BLOCK_GRAPH_DEBUG=1"
    say "kit rc=0 (DRYRUN: nothing executed, no model loaded, no GPU touched; log: $LOG)"
    exit 0
fi
say "kit rc=$rc (log: $LOG)"
exit $rc