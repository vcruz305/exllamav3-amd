#!/usr/bin/env bash
# Rebuild the extension after editing HIP sources. Build shell only — bench in a fresh shell.
# Supports two layouts:
#   Strix (default): ~/exllamav3-amd + env.sh build + .venv (py3.12)
#   gfx1201 box:     EXL3_TARGET=gfx1201 EXL3_REPO=... EXL3_VENV=... — env.gfx1201.sh build + .venv-gfx1201 (py3.14)
# Build ALWAYS ends by copying the just-built .so to the repo root (which shadows
# site-packages) — verified by mtime+sha change, never by path guess alone.
set -u
TARGET="${EXL3_TARGET:-strix}"
if [ "$TARGET" = "gfx1201" ]; then
    REPO="${EXL3_REPO:?set EXL3_REPO}"
    VENV="${EXL3_VENV:?set EXL3_VENV}"
    cd "$REPO"
    source tools/strix_halo/env.gfx1201.sh build > /dev/null
    PY="$VENV/bin/python"
else
    cd ~/exllamav3-amd
    source env.sh build > /dev/null
    PY=".venv/bin/python"
fi
export PYTHONPATH="$PWD"
export EXL3_HIP_DEFINES="${EXL3_HIP_DEFINES:-EXL3_HIP_STG_PAD}"
# Regenerate hipify twins of the files we edit here (the .hip is gitignored, generated from the .cu)
for f in hgemm hc_mix gdn quant/exl3_gemv dflash2; do rm -f exllamav3/exllamav3_ext/$f.hip exllamav3/exllamav3_ext/${f}_hip.cuh; find build -name "$f*.o" -delete 2>/dev/null; done
rm -f exllamav3/exllamav3_ext/bindings_hip.cpp; find build -name "bindings*.o" -delete 2>/dev/null
if [ "${FULL:-0}" = "1" ]; then
    # header change (exl3_gemv_kernel.cuh): every HIP TU that includes it must rebuild
    find exllamav3/exllamav3_ext -name '*.hip' -delete; find exllamav3/exllamav3_ext -name '*_hip.cuh' -delete; find exllamav3/exllamav3_ext -name 'hip_*.cuh' -path '*/hip/*' -prune -o -name '*_hip.*' -print -delete >/dev/null 2>&1
    rm -rf build
fi
OLD_SHA=$(sha256sum exllamav3_ext.*.so 2>/dev/null | cut -d' ' -f1)
echo "[build] start $(date +%T) target=$TARGET defines=$EXL3_HIP_DEFINES"
"$PY" -m pip install --no-build-isolation --no-deps . > /tmp/build_skinny.log 2>&1
rc=$?
echo "[build] exit=$rc $(date +%T)"
grep -n "error:" /tmp/build_skinny.log | head -20
[ $rc -ne 0 ] && exit $rc
# Refresh the repo-root copy from wherever the wheel actually landed:
SRC=$("$PY" -c 'import sysconfig,glob;print(*glob.glob(sysconfig.get_paths()["purelib"]+"/exllamav3_ext.*.so"),sep="\n")' | head -1)
[ -f "$SRC" ] || { echo "[build] FATAL: built .so not found in $($PY -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')"; exit 1; }
cp "$SRC" ./$(basename "$SRC")
NEW_SHA=$(sha256sum exllamav3_ext.*.so 2>/dev/null | cut -d' ' -f1)
if [ "$NEW_SHA" = "$OLD_SHA" ]; then echo "[build] FATAL: root .so unchanged after build ($NEW_SHA)"; exit 1; fi
echo "[build] root .so refreshed: $(basename "$SRC") sha=${NEW_SHA:0:12} (repo-root copy shadows site-packages)"
