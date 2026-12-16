# Radeon AI PRO R9700 (gfx1201) build environment — exllamav3-amd
#
#   BUILD:  source tools/strix_halo/env.gfx1201.sh build
#           EXL3_HIP_DEFINES="EXL3_HIP_STG_PAD" pip install -e . --no-build-isolation --no-deps
#   RUN:    source tools/strix_halo/env.gfx1201.sh          # DIFFERENT shell
#           python tools/strix_halo/bench_mtp.py -g
#   CHECK:  bash tools/strix_halo/env.gfx1201.sh --check
#
# Derived from tools/strix_halo/env.sh (Strix Halo / gfx1151, framework2).
# The five traps documented there are gfx1151/framework2-specific. On a
# discrete R9700 with native gfx1201 support (ROCm >= 7.2) most are expected
# NOT to apply — VERIFY EACH ON THE BOX, do not assume:
#
#   Trap 1 (torch bundled HSA segfaults, LD_PRELOAD Ubuntu libhsa):
#          gfx1151-only symptom. Default here: NO LD_PRELOAD. If first device
#          alloc segfaults in libhsa-runtime64.so, export
#          EXL3_HSA_PRELOAD=/usr/lib/x86_64-linux-gnu/libhsa-runtime64.so.1
#          and this script will preload it.
#   Trap 2 (ROCm 6.4 lacks code objects, HSA_OVERRIDE_GFX_VERSION unset):
#          Keep HSA_OVERRIDE_GFX_VERSION UNSET on gfx1201 too — it is native;
#          setting it "can only hurt". ROCm >= 7.2 (10.1+ preferred; >=10.0
#          needs HWE kernel 6.17).
#   Trap 3 (torch wheel has no hipcc -> borrow _rocm_sdk_devel):
#          Likely STILL APPLIES — pip torch wheels generally ship runtime only.
#          Keep the _rocm_sdk_devel borrow pattern below.
#   Trap 4 (device bitcode at lib/llvm/amdgcn/bitcode, ROCM_HOME=..._devel):
#          Likely STILL APPLIES if building from the pip SDK wheel. If a full
#          apt/ROCm install is used instead, unset EXL3_SDK and let setup.py
#          find /opt/rocm.
#   Trap 5 (SDK paths build-only, never at runtime): keep — same rule.
#
# Build and bench in SEPARATE shells (Trap 5). Rebuild ONLY via
# tools/strix_halo/rebuild.sh (FULL=1 after header edits) — the repo-root
# exllamav3_ext*.so shadows site-packages.
# EXL3_HIP_DEFINES must always include EXL3_HIP_STG_PAD.

export EXL3_TARGET_ARCH="${EXL3_TARGET_ARCH:-gfx1201}"

# export: child tools (e.g. tie_check.py) read these from os.environ; a bare shell
# assignment would leave them falling back to their hardcoded defaults.
export EXL3_VENV="${EXL3_VENV:-$HOME/exllamav3-amd/.venv}"
export EXL3_REPO="${EXL3_REPO:-$HOME/exllamav3-amd}"
export PATH="$EXL3_VENV/bin:$HOME/.local/bin:$PATH"

# Optional HSA preload (Trap 1 contingency):
if [ -n "${EXL3_HSA_PRELOAD:-}" ]; then
    export LD_PRELOAD="$EXL3_HSA_PRELOAD"
fi

# --- BUILD-ONLY toolchain (Trap 5: never export these for inference) ---
if [ "${1:-}" = "build" ] || [ "${EXL3_BUILD:-0}" = "1" ]; then
    # EXL3_SDK: path of a site-packages dir containing _rocm_sdk_devel
    # (pip install the AMD rocm-sdk-devel wheel matching your torch), or
    # /opt/rocm for a full ROCm install.
    _SDK="${EXL3_SDK:-$EXL3_VENV/lib/python3.*/site-packages/_rocm_sdk_devel}"
    _SDK="$(echo $_SDK)"   # expand the glob
    if [ ! -d "$_SDK" ]; then
        echo "[env.gfx1201.sh] WARNING: no SDK at $_SDK — set EXL3_SDK=/opt/rocm for apt ROCm" >&2
    fi
    export ROCM_HOME="$_SDK"
    export ROCM_PATH="$_SDK"
    export HIP_PATH="$_SDK"
    export HIPCXX="$_SDK/bin/hipcc"
    export PATH="$_SDK/bin:$_SDK/lib/llvm/bin:$PATH"
    export HIP_DEVICE_LIB_PATH="$_SDK/lib/llvm/amdgcn/bitcode"
    export HIPCC_COMPILE_FLAGS_APPEND="--rocm-device-lib-path=$HIP_DEVICE_LIB_PATH --rocm-path=$_SDK"
    export PYTORCH_ROCM_ARCH="$EXL3_TARGET_ARCH"
    export MAX_JOBS="${MAX_JOBS:-8}"   # 8 keeps RAM headroom on a 12-core box
    export PYTHONPATH="$EXL3_REPO:${PYTHONPATH:-}"
    echo "[env.gfx1201.sh] BUILD mode: ROCM_HOME=$(basename "$_SDK") arch=$PYTORCH_ROCM_ARCH jobs=$MAX_JOBS"
fi

# --- gfx1201 runtime pins (validated 2026-12-11 on a Radeon AI PRO R9700) ---
# All 7 Triton RMS-norm variants hang/fault on gfx1201 + triton 3.9.0 (minimal triton
# kernels work; the norm kernels' hsaco compiles). Code default for EXL3_TRITON_NORM is
# 1, so it MUST be pinned off here or every first-forward stalls:
export EXL3_TRITON_NORM="${EXL3_TRITON_NORM:-0}"
export EXL3_GR_TRITON="${EXL3_GR_TRITON:-0}"
# Expandable-segments VA mapping faults on gfx1201 under large (27B-class) loads:
# async hipErrorIllegalAddress surfacing at the first SlicedMultiLinear ptrs H2D
# (multilinear.py:106) in ~40% of load+generate runs; 0/14 runs with the classic
# allocator (async 0/10, serialized 0/4). See doc/gfx1201-loadfault.md.
export EXL3_EXPANDABLE_SEGMENTS="${EXL3_EXPANDABLE_SEGMENTS:-0}"

if [ "${1:-}" = "--check" ]; then
    "$EXL3_VENV/bin/python" - <<'PY'
import torch
p = torch.cuda.get_device_properties(0)
print(f"torch {torch.__version__}  hip {torch.version.hip}")
print(f"{p.name} / {p.gcnArchName} / warp={p.warp_size} / {p.total_memory/2**30:.1f} GiB / {p.multi_processor_count} CUs")
if "gfx1201" not in p.gcnArchName:
    raise SystemExit(f"env.gfx1201.sh is gfx1201-only; this device reports {p.gcnArchName}")
a = torch.randn(512, 512, dtype=torch.float16, device="cuda")
(a @ a).sum().item()
torch.cuda.synchronize()
print("GPU compute: OK")
from exllamav3 import ext
assert ext.exllamav3_ext.exl3_gemv_supported(0), \
    "exl3_gemv_supported False on gfx1201 => WMMA path not compiled in — check hip_mma.cuh tripwire fired"
print("exl3_gemv_supported(0): True  (gfx12 family 1)")
import exllamav3
try:
    from importlib.metadata import version
    print("exllamav3:", version("exllamav3"))
except Exception:
    print("exllamav3: (no dist metadata; module at", exllamav3.__file__, ")")
PY
fi
