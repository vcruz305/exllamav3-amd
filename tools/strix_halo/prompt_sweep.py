#!/usr/bin/env python
"""Prompt-averaged MTP throughput. Speculative decode is content-dependent:
predictable text accepts more drafts, so a single prompt can over- or
under-state the real figure. Runs a fixed set and reports the distribution.

Config via env (defaults reproduce the historical invocation):
    NDT=2     draft tokens
    DC=0.4    draft confidence (only used when DDS=1)
    DDS=1     1 = dynamic draft sizing (-dds), 0 = static draft depth
    NTOK=512  new tokens per prompt
    LABEL=    optional tag echoed in the summary line

Static vs dynamic is a real fork, not a tuning detail: a static depth always spends
NDT draft tokens, a dynamic one truncates when the drafter's confidence drops. Which
wins depends on the prompt, so it has to be judged on the distribution, never one prompt.
"""
import os, subprocess, sys, re, statistics, json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]   # the checkout this script lives in
PROMPTS = [
    "Explain gradient descent in two sentences:",
    "Write a short technical summary of how GPUs execute matrix multiplication:",
    "List the first ten prime numbers and explain what makes a number prime:",
    "Describe the difference between a process and a thread:",
    "Write a Python function that reverses a linked list, with comments:",
    "Summarize the causes of the 1929 stock market crash:",
]
N = int(os.environ.get("NTOK", "512"))
NDT = os.environ.get("NDT", "2")
DC = os.environ.get("DC", "0.4")
DDS = os.environ.get("DDS", "1") != "0"
LABEL = os.environ.get("LABEL", "")
MODEL = os.environ.get("MODEL", "")       # empty = bench_mtp.py's default pack
CACHE = os.environ.get("CACHE", "")       # empty = bench_mtp.py's default cache size

env = os.environ.copy()
env.setdefault("EXL3_MOE_CFG", "2")
env.setdefault("EXL3_HIP_PREFILL_MIN_ROWS", "2")
# Phase S production shape (device-bound decode; explicit overrides still win)
env.setdefault("EXL3_HIP_MOE_GROUPED", "1")
env.setdefault("EXL3_HIP_GROUPED_MOE_PREFILL", "1")
env.setdefault("EXL3_BLOCK_GRAPH", "1")

args = ["-n", str(N), "-ndt", NDT, "-g"]
if MODEL:
    args += ["-m", os.path.expanduser(MODEL)]
if CACHE:
    args += ["-c", CACHE]
if DDS:
    args += ["-dds", "-dc", DC]
cfg = f"ndt={NDT} " + (f"dynamic dc={DC}" if DDS else "static")

rates, accs = [], []
print(f"CONFIG {cfg}  ntok={N}  label={LABEL or '-'}  bg_graph={os.environ.get('EXL3_BLOCK_GRAPH')}"
      f"  grouped={os.environ.get('EXL3_HIP_MOE_GROUPED')}  dflash2={os.environ.get('DRAFTER', '-')}", flush=True)
print(f"{'tok/s':>8} {'accept':>8}  prompt", flush=True)
print("-" * 78, flush=True)
for p in PROMPTS:
    # The interpreter running this sweep, not a hardcoded .venv: lets one tree bench any venv
    # (e.g. the ROCm 10.1 side-by-side). The script path avoids the untracked root symlink.
    r = subprocess.run(
        [sys.executable, str(REPO / "tools/strix_halo/bench_mtp.py")] + args + ["-p", p],
        capture_output=True, text=True, env=env, timeout=1800)
    out = r.stdout + r.stderr
    m = re.search(r"decode:\s+([0-9.]+) tok/s", out)
    a = re.search(r"acceptance=([0-9.]+)%", out)
    if m:
        rates.append(float(m.group(1)))
        accs.append(float(a.group(1)) if a else None)
        acc_txt = f"{accs[-1]:>7.1f}%" if accs[-1] is not None else "    n/a"
        print(f"{rates[-1]:>8.2f} {acc_txt}  {p[:56]}", flush=True)
    else:
        print(f"{'FAIL':>8} {'':>8}  {p[:56]}", flush=True)
        err = re.search(r"(Error|Traceback|Insufficient).{0,120}", out, re.S)
        if err:
            print(f"         {err.group(0)[:120]!r}", flush=True)

if rates:
    print("-" * 78, flush=True)
    print(f"mean   {statistics.mean(rates):.2f} tok/s   "
          f"median {statistics.median(rates):.2f}   "
          f"min {min(rates):.2f}   max {max(rates):.2f}", flush=True)
    valid_acc = [x for x in accs if x is not None]
    print("mean acceptance " + (f"{statistics.mean(valid_acc):.1f}%" if valid_acc else "n/a"), flush=True)
    print("SWEEPJSON " + json.dumps({
        "label": LABEL, "cfg": cfg, "ndt": NDT, "dc": (DC if DDS else None),
        "dds": DDS, "ntok": N, "n": len(rates),
        "mean": round(statistics.mean(rates), 2),
        "median": round(statistics.median(rates), 2),
        "min": min(rates), "max": max(rates),
        "mean_acc": round(statistics.mean(valid_acc), 1) if valid_acc else None,
        "rates": rates, "accs": accs,
    }))
