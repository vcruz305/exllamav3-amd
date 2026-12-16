# gfx1201 cross-compile build report (GPU-less box)

Date: 2026-12-11. Host: framework2-class box, Ubuntu 26.04, 12 cores, ~11 GB free RAM,
**no GPU, no ROCm install** — compile-only proof for a Radeon AI PRO R9700 (gfx1201) box.

Goal: prove `exllamav3-amd` HIP extension cross-compiles for gfx1201 after the
`hip_mma.cuh` dead-macro fix (guard restored to `#if defined(__gfx1200__) || defined(__gfx1201__)`
+ `#error` tripwires), and that the gfx12 WMMA path emits real code.

## 1. Toolchain recipe that worked

Only Python available on this box: **3.14.4** (`/usr/bin/python3.14`). torch rocm7.2 wheels
publish cp314, so no alternate interpreter was needed.

```bash
cd ~/exllamav3-amd
python3 -m venv .venv-gfx1201-build          # Python 3.14.4

# torch (6.2 GB wheel; pip's downloader died at 5.4/6.2 GB once — curl -C - resume loop,
# then install the local wheel with --no-deps + explicit deps):
curl -L -C - --retry 5 -o /tmp/torch-2.14.1+rocm7.2-cp314-cp314-manylinux_2_28_x86_64.whl \
  "https://download.pytorch.org/whl/rocm7.2/torch-2.14.1%2Brocm7.2-cp314-cp314-manylinux_2_28_x86_64.whl"
.venv-gfx1201-build/bin/pip install --no-deps /tmp/torch-2.14.1+rocm7.2-cp314-cp314-manylinux_2_28_x86_64.whl \
  filelock "typing-extensions>=4.10.0" "setuptools>=77.0.3" "sympy>=1.13.3" "networkx>=2.5.1" \
  jinja2 "fsspec>=0.8.5" ninja packaging wheel
# torch 2.14.1+rocm7.2 wants triton-rocm~=3.8.0 (Linux, py<3.15) — NOT on PyPI; skipped
# (--no-deps). Not needed to compile the extension; only EXL3_TRITON_NORM runtime would use it.

# AMD ROCm SDK wheels (Trap 3-4 borrow pattern, no apt/sudo). Correct index URL form:
# https://repo.amd.com/rocm/whl-multi-arch/<package-dir>/ links are RELATIVE (../name.whl);
# direct fetch of the wrong path 403s (CloudFront AccessDenied). pip resolves them fine.
curl -L -o /tmp/rocm_sdk_core-7.14.1-py3-none-linux_x86_64.whl \
  "https://repo.amd.com/rocm/whl-multi-arch/rocm_sdk_core-7.14.1-py3-none-linux_x86_64.whl"   # 414 MB
curl -L -o /tmp/rocm_sdk_devel-7.14.1-py3-none-linux_x86_64.whl \
  "https://repo.amd.com/rocm/whl-multi-arch/rocm_sdk_devel-7.14.1-py3-none-linux_x86_64.whl"   # 529 MB
.venv-gfx1201-build/bin/pip install --no-deps /tmp/rocm_sdk_core-*.whl /tmp/rocm_sdk_devel-*.whl

# The 7.14.1 wheels are TheRock-style: rocm_sdk_core installs _rocm_sdk_core/ directly;
# rocm_sdk_devel ships _devel.tar (2.6 GiB) INSIDE the wheel package — no install hook
# extracts it. Extract manually into site-packages to get the _rocm_sdk_devel/ tree
# env.gfx1201.sh expects:
cd .venv-gfx1201-build/lib/python3.14/site-packages
tar -xf rocm_sdk_devel/_devel.tar && rm rocm_sdk_devel/_devel.tar
# -> _rocm_sdk_devel/{bin,include,lib,libexec,...} with bin/hipcc, lib/llvm/bin/{amdclang++,llvm-objdump},
#    lib/llvm/amdgcn/bitcode/oclc_isa_version_1201.bc  (gfx1201 device bitcode present)

# Full runtime import stack (setup.py -> exllamav3/__init__ imports the model stack;
# metadata generation fails without numpy etc.):
.venv-gfx1201-build/bin/pip install "numpy>=2.1.0" "tokenizers>=0.21.1" rich \
  "safetensors>=0.3.2" pillow pyyaml marisa_trie pydantic "llguidance>=1.7.0"
```

Versions: torch 2.14.1+rocm7.2 (hip 7.2.53211), rocm-sdk-core/devel 7.14.1
(AMD LLVM 23.0.0git — note setup.py's `-Wno-register` already covers clang>=22's
`register`-keyword hard error).

## 2. Build environment (env per tools/strix_halo/env.gfx1201.sh, unedited)

```bash
export EXL3_VENV=~/exllamav3-amd/.venv-gfx1201-build
export EXL3_REPO=~/exllamav3-amd
export EXL3_SDK=$EXL3_VENV/lib/python3.14/site-packages/_rocm_sdk_devel
export MAX_JOBS=2                       # 11 GB free RAM; env default 8 would risk OOM
source tools/strix_halo/env.gfx1201.sh build
# -> ROCM_HOME=ROCM_PATH=HIP_PATH=$_SDK, HIPCXX=$_SDK/bin/hipcc,
#    HIP_DEVICE_LIB_PATH=$_SDK/lib/llvm/amdgcn/bitcode,
#    HIPCC_COMPILE_FLAGS_APPEND="--rocm-device-lib-path=... --rocm-path=$_SDK",
#    PYTORCH_ROCM_ARCH=gfx1201
EXL3_HIP_DEFINES="EXL3_HIP_STG_PAD" .venv-gfx1201-build/bin/pip install -e . --no-build-isolation --no-deps
```

Build log: `/tmp/gfx1201-build.log`. First attempt died in metadata generation
(`ModuleNotFoundError: numpy` — `exllamav3/__init__.py:41` pulls the model stack);
fixed by installing the full requirements list above, then relaunched.

## 3. Build result

**Success.** `EXL3_HIP_DEFINES="EXL3_HIP_STG_PAD" .venv-gfx1201-build/bin/pip install -e . --no-build-isolation --no-deps`
(MAX_JOBS=2, build env from section 2) completed in 6 min 10 s (02:54:38 → 03:00:48 -05:00):
`PHASE2_EXIT=0`, `Successfully installed exllamav3-1.5.0`.

Artifact: `exllamav3_ext.cpython-314-x86_64-linux-gnu.so` at the repo root (63,071,144 bytes,
2026-12-11 03:00). The editable `.pth` puts the repo root on `sys.path`, so
`import exllamav3_ext` resolves to it. Import verified with the real build on the path
(no JIT stub):

```
PYTHONPATH=$PWD LD_LIBRARY_PATH=.venv-gfx1201-build/lib/python3.14/site-packages/torch/lib \
  .venv-gfx1201-build/bin/python -c "import torch, exllamav3_ext as e; print(e.__file__)"
# -> IMPORT_OK: ~/exllamav3-amd/exllamav3_ext.cpython-314-x86_64-linux-gnu.so
```

Notes:
- A bare `import exllamav3_ext` needs `import torch` first (or `torch/lib` on
  `LD_LIBRARY_PATH`); the extension links against `libc10.so`.
- The stale JIT cache `~/.cache/torch_extensions/py314_rocm7253211/exllamav3_ext/` (left by
  an earlier failed attempt) was generated by torch's `load()` with an **empty**
  `--offload-arch=` → gfx906 fallback. It is not gfx1201 evidence and was not used.
  The pip/BuildExtension path picked up `PYTORCH_ROCM_ARCH=gfx1201` correctly (section 4).
- Sandbox-only caveat (irrelevant on a plain box): tool calls that background a job kill
  the job's whole descendant tree at the call deadline (setsid/nohup do not survive);
  long builds must run as `timeout: 0` calls.

## 4. gfx12 WMMA codegen evidence

Toolchain-level probe (independent of the full build), `/tmp/gfx1201-probe/probe_wmma.cu`
(10-line kernel calling `mma_ab_h_hip`), compiled with the SDK hipcc:

```
hipcc --offload-arch=gfx1201 --rocm-device-lib-path=$SDK/lib/llvm/amdgcn/bitcode \
  -I<repo> -save-temps -c probe_wmma.cu -o probe_wmma.o
```

Device asm `probe_wmma-hip-amdgcn-amd-amdhsa-gfx1201.s` contains:

```
v_wmma_f32_16x16x16_f16 v[0:7], v[8:11], v[12:15], 0
```

- 1 WMMA instruction per `mma_ab_h_hip` call (probe has 1 call site).
- gfx12 operand form: A/B are 4-register vectors (8 fp16/lane, k split across half-warps),
  C is the 8-fp32 accumulator `v[0:7]` — matches the `_w32_gfx12` builtin's fragment layout.
- The gfx11.5 family compiles with the SAME mnemonic but a different operand form
  (probe compiled `--offload-arch=gfx1151`):
  `v_wmma_f32_16x16x16_f16 v[16:23], v[0:7], v[8:15], v[16:23]`
  (A/B = 8-register vectors, 16 fp16/lane full-k) — the two families are not interchangeable,
  as hip_mma.cuh documents.

Evidence from the pip-built `.so` itself (not the JIT cache):

1. **Target arch** — `.hip_fatbin` is a `__CLANG_OFFLOAD_BUNDLE__`; its 42 device entries
   each carry the GPU arch string `gfx1201` (42× `gfx1201®amdhsa.version...` metadata),
   i.e. all 42 embedded AMDGPU code objects are gfx1201.
2. **Instruction-level in-build check** — the real `quant/exl3_gemv.hip` build command
   (extracted from the cached `build.ninja` via `ninja -t commands`; the cached ninja file
   recorded an empty arch, so `--offload-arch=gfx1201` was passed explicitly, matching what
   BuildExtension used) re-run against the **real repo** with `-save-temps`: rc=0, device asm
   `exl3_gemv-hip-amdgcn-amd-amdhsa-gfx1201.s` containing **1376×
   `v_wmma_f32_16x16x16_f16`**, e.g.

   ```
   v_wmma_f32_16x16x16_f16 v[1:8], v[76:79], v[80:83], v[1:8]
   ```

   (gfx12 operand form: 4-register A/B = 8 fp16/lane, 8-fp32 accumulator `v[1:8]`).
   Attributed to `moe_prefill_grouped_gemv_k3_kernel<...>` template instances
   (8 WMMA instructions each).
3. Per-kernel metadata blobs in the bundle also contain the string `gfx1250_revision`
   (~400×, once per kernel) — an internal AMD LLVM 23 metadata field, not a compile target;
   the bundle entry arch strings are `gfx1201`.

## 5. Tripwire negative test (reverted guard must #error)

Scratch copy at `~/tmp/tripwire-test` (rsync of the repo, `.git`/venvs excluded;
real repo untouched). `hip_mma.cuh:50-52` reverted to the self-referential clobbered form
that `patch_gfx115.py` once produced:

```c
#if defined(EXL3_HIP_WMMA_GFX12)
    #define EXL3_HIP_WMMA_GFX12 1
#endif
```

Probe compile against the scratch tree, `--offload-arch=gfx1201`:

```
~/tmp/tripwire-test/exllamav3/exllamav3_ext/hip/hip_mma.cuh:63:2: error: "gfx12 target but EXL3_HIP_WMMA_GFX12 undefined: WMMA decode compiles to a silent no-op. Restore the __gfx12xx__ define guard (top of this file) or pass -DEXL3_HIP_WMMA_GFX12."
   63 | #error "gfx12 target but EXL3_HIP_WMMA_GFX12 undefined: WMMA decode compiles to a silent no-op. Restore the __gfx12xx__ define guard (top of this file) or pass -DEXL3_HIP_WMMA_GFX12."
      |  ^
1 error generated when compiling for gfx1201.
```

Representative-TU tripwire — the real `exl3_gemv` build command (as in section 4, item 2)
against the scratch tree, `-fsyntax-only --offload-arch=gfx1201`. Note the hipified `.hip`
includes the `_hip` twin (`../hip/hip_mma_hip.cuh`), not the original header, so the
scratch twin's guard was reverted the same way (the raw `.cu` cannot compile directly:
`exl3_gemv.cuh:5` includes `cuda_runtime.h` unconditionally):

```
~/tmp/tripwire-test/exllamav3/exllamav3_ext/quant/../hip/hip_mma_hip.cuh:65:2: error: "gfx12 target but EXL3_HIP_WMMA_GFX12 undefined: WMMA decode compiles to a silent no-op. Restore the __gfx12xx__ define guard (top of this file) or pass -DEXL3_HIP_WMMA_GFX12."
1 warning and 1 error generated when compiling for gfx1201.
```

(The original header's copy fires at `hip_mma.cuh:63` — section 5's probe; the twin is two
lines longer from hipify's header injection.)

Positive control: the same command against the **real (fixed) repo** compiles clean
(rc=0, no diagnostics) and produces the 1376-WMMA gfx1201 device asm above — proving the
command line is valid and gfx1201 was really targeted.

## 6. gfx1151 family guard still passes (syntax-only)

```
hipcc --offload-arch=gfx1151 --rocm-device-lib-path=$SDK/lib/llvm/amdgcn/bitcode \
  -I<repo> -fsyntax-only probe_wmma.cu
```

Result: rc=0 (only `argument unused during compilation: '-Llib'/'--hip-link'` warnings).
No `#error` — `EXL3_HIP_WMMA_GFX115` is defined via the intact `__gfx115x__` guard, and the
gfx1151 device path emits `v_wmma_f32_16x16x16_f16` (see section 4).

## 7. What the gfx1201 box's env.gfx1201.sh must adjust

- `EXL3_VENV` / `EXL3_SDK` defaults pointed at a host-named venv; they are
  `$HOME/exllamav3-amd/.venv` now. Override via env vars if your venv lives elsewhere.
- `MAX_JOBS` default is 8 ("core count unknown at authoring time") — set explicitly for the RAM
  you have; this box used 2.
- The script's `_SDK` glob assumes `lib/python3.*` — fine for any 3.x venv.
- Wheel-index notes for the target box (see section 1): the devel wheel needs manual
  `_devel.tar` extraction (no install hook in 7.14.1); torch rocm7.2 cp314 exists;
  `triton-rocm` is not on PyPI (AMD index has `triton/`) and is only needed for the
  Triton-norm runtime path.
- Trap 5 rule held: SDK paths exported in the build shell only; nothing here ran on a GPU.