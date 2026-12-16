#!/usr/bin/env bash
# Radeon AI PRO R9700 (gfx1201) preflight — Phase 0 + setup + build + gates.
#
#   Sync the repo from your dev checkout FIRST (this branch is not published yet):
#     rsync -a --exclude '.venv*' --exclude 'build/' --exclude 'exllamav3_ext*.so' \
#       ~/exllamav3-amd/ <user>@<gfx1201-box>:~/exllamav3-amd/
#   Then on the gfx1201 box:
#     bash preflight_gfx1201.sh check    # read-only host audit
#     bash preflight_gfx1201.sh setup    # uv venv + torch(rocm) + SDK wheels (no apt needed)
#     bash preflight_gfx1201.sh build    # gfx1201 wheel build via env.gfx1201.sh recipe
#     bash preflight_gfx1201.sh gate     # exl3_gemv_supported + logits oracles (need EXL3_TEST_MODEL)
#
# Design decisions (2026-12-11, from doc/gfx1201-build-report.md):
#   - NO system ROCm/apt install: pip/uv wheels provide everything (torch bundles the HSA
#     runtime; rocm_sdk_devel provides hipcc + device bitcode). The in-tree amdgpu driver
#     already exposes /dev/kfd on this box (kernel 7.0.0-48). If a gate fails with a KFD/ABI
#     error, ONLY then consider the amdgpu-dkms + rocm apt route (needs sudo — user's call).
#   - HSA_OVERRIDE_GFX_VERSION must stay UNSET (gfx1201 is native).
#   - Stale torch-extension JIT caches built with an empty --offload-arch silently contain
#     gfx906 objects: build only via this script (pip editable) or wipe ~/.cache/torch_extensions.
set -u
export PATH="$HOME/.local/bin:$PATH"
REPO="${REPO:-$HOME/exllamav3-amd}"
VENV="${VENV:-$REPO/.venv-gfx1201}"
PY="${PY:-3.12}"
MODELS="${MODELS:-$HOME/models}"
PACK465="$MODELS/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw"
PACK327="$MODELS/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw"
rc=0
ok()  { echo "  OK   $*"; }
bad() { echo "  FAIL $*"; rc=1; }
warn(){ echo "  WARN $*"; }

case "${1:-check}" in
check)
    echo "== host =="
    [ -e /dev/kfd ] && ok "/dev/kfd present" || bad "no /dev/kfd (amdgpu/KFD missing)"
    lspci -d 1002: 2>/dev/null | grep -qi "R9700\|Navi 48" && ok "R9700 on bus" || bad "R9700 not seen"
    rocm-smi --showproductname >/dev/null 2>&1 && ok "rocm-smi responds" || warn "rocm-smi unhappy"
    echo "  kernel: $(uname -r)   disk: $(df -BG --output=avail / | tail -1 | tr -d ' ')   ram: $(free -g | awk '/Mem/{print $7}') GB avail"
    [ -z "${HSA_OVERRIDE_GFX_VERSION:-}" ] && ok "HSA_OVERRIDE_GFX_VERSION unset" || bad "HSA_OVERRIDE_GFX_VERSION=$HSA_OVERRIDE_GFX_VERSION (must be unset)"
    echo "  RAM channels (sudo needed): sudo dmidecode -t memory | grep -i 'Configured\|Size:' | grep -v Unknown"
    echo "  ReBAR: look for ' enabled' on BAR2 in: sudo lspci -vv -s $(lspci | awk '/VGA|3D|Display/{print $1; exit}') | grep -iA1 'Region 2\|LLAA\|Access Control Services'"
    echo "== models =="
    for p in "$PACK465" "$PACK327"; do
        [ -d "$p" ] && ok "$(basename "$p"): $(du -sh "$p" 2>/dev/null | cut -f1)" || warn "$(basename "$p") missing"
    done
    ls "$PACK465"/ngram_embedding.safetensors >/dev/null 2>&1 && ok "4.65 sidecar present" || warn "4.65 sidecar (38.15 GiB) missing/stream pending"
    dllog=$MODELS/dl_all.log; [ -f "$dllog" ] && { grep -q DL_ALL_DONE "$dllog" && ok "downloads complete" || warn "dl_all.log not DONE: $(tail -1 "$dllog")"; }
    echo "== toolchain =="
    command -v uv >/dev/null && ok "uv present" || bad "uv missing (curl -LsSf https://astral.sh/uv/install.sh | sh)"
    command -v git >/dev/null && ok "git present" || bad "git missing"
    ls "$REPO"/doc/gfx1201-build-report.md >/dev/null 2>&1 && ok "repo synced" || bad "repo not synced to $REPO (see rsync line above)"
    ;;
setup)
    # Recipe = doc/gfx1201-build-report.md §1 (validated on the dev box): uv venv on system
    # python3.14 (torch publishes cp314 rocm wheels), curl-resumable wheel fetch (the
    # 6.2 GB torch wheel DOES stall; curl -C - recovers, uv/pip downloaders do not),
    # rocm_sdk_devel's _devel.tar extracted manually. NO GPU use in this stage.
    set -e
    cd "$REPO"
    [ -x "$VENV/bin/python" ] || uv venv --python "${PYVER:-3.14}" "$VENV"
    P="$VENV/bin/python"
    W=/tmp/exl3-wheels; mkdir -p "$W"
    TW="$W/torch-2.14.1+rocm7.2-cp314-cp314-manylinux_2_28_x86_64.whl"
    [ -s "$TW" ] || curl -L -C - --retry 8 --retry-delay 5 -o "$TW" \
      "https://download.pytorch.org/whl/rocm7.2/torch-2.14.1%2Brocm7.2-cp314-cp314-manylinux_2_28_x86_64.whl"
    uv pip install --python "$P" --no-deps "$TW" \
      filelock "typing-extensions>=4.10.0" "setuptools>=77.0.3" "sympy>=1.13.3" \
      "networkx>=2.5.1" jinja2 "fsspec>=0.8.5" ninja packaging wheel
    for pkg in rocm_sdk_core-7.14.1 rocm_sdk_devel-7.14.1; do
        f="$W/$pkg-py3-none-linux_x86_64.whl"
        [ -s "$f" ] || curl -L -C - --retry 8 -o "$f" "https://repo.amd.com/rocm/whl-multi-arch/$pkg-py3-none-linux_x86_64.whl"
    done
    uv pip install --python "$P" --no-deps "$W"/rocm_sdk_core-*.whl "$W"/rocm_sdk_devel-*.whl
    SP="$("$P" -c 'import site;print(site.getsitepackages()[0])')"
    if [ ! -d "$SP/_rocm_sdk_devel" ]; then
        tar -C "$SP" -xf "$SP/rocm_sdk_devel/_devel.tar"
        rm -f "$SP/rocm_sdk_devel/_devel.tar"
    fi
    uv pip install --python "$P" pytest triton "numpy>=2.1.0" "tokenizers>=0.21.1" rich \
      "safetensors>=0.3.2" pillow pyyaml marisa_trie pydantic "llguidance>=1.7.0"
    "$P" -c "import torch; print('TORCH', torch.__version__)"
    test -x "$SP/_rocm_sdk_devel/bin/hipcc" && echo "HIPCC_OK"
    echo "setup done; venv=$VENV (triton-rocm intentionally skipped; needed only for EXL3_TRITON_NORM)"
    ;;
build)
    # CPU-side compile only; no device calls. GPU gates live in the gate stage (FROZEN
    # until user go-ahead).
    set -e
    cd "$REPO"
    export EXL3_VENV="$VENV"
    export EXL3_REPO="$REPO"
    export EXL3_SDK="$VENV/lib/python3.14/site-packages/_rocm_sdk_devel"
    source tools/strix_halo/env.gfx1201.sh build
    export EXL3_HIP_DEFINES="EXL3_HIP_STG_PAD"
    uv pip install --python "$VENV/bin/python" -e . --no-build-isolation --no-deps 2>&1 | tail -20
    # proof the gfx12 WMMA path is really compiled in (see build report §3):
    strings exllamav3_ext*.so | grep -q gfx1201 && ok "gfx1201 code objects embedded" || bad "no gfx1201 strings in .so"
    "$VENV/bin/python" -c "import torch, exllamav3_ext; print('EXT_IMPORT_OK', exllamav3_ext.__file__)"
    ;;
gate)
    cd "$REPO"
    source tools/strix_halo/env.gfx1201.sh --check || { echo "runtime check failed"; exit 1; }
    [ -n "${EXL3_TEST_MODEL:-}" ] || { echo "set EXL3_TEST_MODEL=<dir> (Qwen3.8-27B-exl3 for mul1, Qwen3.5-9B-exl3 for MCG)"; exit 1; }
    "$VENV/bin/python" tests/hip_gemv_logits_oracle.py
    ;;
*) echo "usage: $0 {check|setup|build|gate}"; exit 2;;
esac
exit $rc
