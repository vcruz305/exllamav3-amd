try:
    import torch
except ImportError as e:
    raise RuntimeError(
        "PyTorch is required but not installed. exllamav3 deliberately does not install "
        "a default torch because it must match your CUDA setup; install a matching build "
        "first (for example `uv pip install torch --torch-backend=auto`, or select a CUDA "
        "flavor extra such as `uv sync --extra cu130`). "
        "See the README (\"Building from source\") for all install variants. "
        "https://github.com/turboderp-org/exllamav3"
    ) from e

import os
import sys

# gfx1201 (Radeon AI PRO R9700) safety pins, applied at the first CUDA device use rather than
# import time so CPU-only imports (and CPU-only test hosts) never touch the allocator.
#
# All three knobs are documented in doc/gfx1201-loadfault.md:
#   EXL3_EXPANDABLE_SEGMENTS=0  expandable-segments VA mapping faults under large (27B-class)
#                               async loads: ~40% of unpinned runs; 0/14 with the classic
#                               allocator (doc/gfx1201-loadfault.md, Fault #1).
#   EXL3_TRITON_NORM=0          the Triton RMS-norm kernels hang/fault on gfx1201 + triton
#                               3.9.0; without the pin every first-forward stalls
#                               (doc/gfx1201-loadfault.md; tools/strix_halo/env.gfx1201.sh:73-83).
#   EXL3_GR_TRITON=0            same Triton family: the GatedResidual mix kernels share the
#                               fault; pinned together with the norm kernels.
#
# A setting set in the environment BEFORE the import is an explicit choice: it is respected,
# with a loud warning when it turns a documented-fault path on.

_GFX1201_PIN_DOC = "doc/gfx1201-loadfault.md"

def _gfx1201_guard(arch: str, environ: dict):
    """Pin the three gfx1201 fault paths off unless ``environ`` set them explicitly.

    ``arch`` is the device's gcnArchName prefix (``gfx1201:smem...`` suffix already stripped).
    Applies to gfx1201 only: every recorded fault is pinned to the R9700, and no document
    covers other gfx12 parts. Returns (forced, warned) env var -> value pairs applied.
    """
    if not arch.startswith("gfx1201"):
        return {}, []

    forced, warned = {}, []
    for key in ("EXL3_EXPANDABLE_SEGMENTS", "EXL3_TRITON_NORM", "EXL3_GR_TRITON"):
        value = environ.get(key)
        if value == "1":
            warned.append(key)
            print(f"exllamav3 WARNING: {key}=1 set explicitly on {arch}, but the path it "
                  f"enables faults or stalls on this arch ({_GFX1201_PIN_DOC}); respected, "
                  "but a real workload may crash or hang.", flush = True)
        else:
            # None (unset) or any other value: the library default is the fault mode.
            forced[key] = "0"
    return forced, warned


def _apply_gfx1201_pins(arch: str, environ: dict = None):
    """Force the gfx1201 pins off (unless set explicitly) and re-pin the allocator."""
    forced, warned = _gfx1201_guard(arch, environ if environ is not None else os.environ)
    for key, value in forced.items():
        os.environ[key] = value
    if forced:
        # The allocator was already switched on at import time; undo it now.
        _set_expandable_segments(False)
        _default_allocator_settings()
    return forced, warned


def _device_arch():
    """gcnArchName of the current CUDA device, with the ISA suffix stripped."""
    props = _orig_props(torch.cuda.current_device())
    return getattr(props, "gcnArchName", "").split(":", 1)[0]


def _maybe_apply_gfx1201_pins():
    # gcnArchName is ROCm-only; on CUDA torch it is absent, and the pins do not apply.
    # Calls the ORIGINAL torch.cuda entries (saved below, before patching) and stays
    # re-entrancy guarded: routing through the wrapped entries from inside the guard
    # recursed (_maybe_apply -> is_available -> _guarded_avail -> _maybe_apply -> ...).
    global _guard_active
    if _guard_active or not torch.version.hip:
        return
    _guard_active = True
    try:
        if _orig_avail():
            _apply_gfx1201_pins(_device_arch())
    except Exception:
        # A failed arch probe must never break the first real CUDA use.
        pass
    finally:
        _guard_active = False


def _set_expandable_segments(enable: bool):
    try:
        # torch >= 2.13 exposes the setter on the accelerator API and deprecates the cuda one
        setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None) \
            or torch.cuda.memory._set_allocator_settings
        setter("expandable_segments:True" if enable else "expandable_segments:False")
    except Exception:
        pass


def _default_allocator_settings():
    """
    Expandable segments for the CUDA caching allocator, unless the user configured the
    allocator themselves.

    The runtime setter works before CUDA is initialized and also applies to every segment
    created after it, so hosts that already touched CUDA before importing the library still
    get it for the model.

    Skipped on Windows (virtual-memory API support is uneven there) and on torch builds that
    reject the option.
    """
    if "PYTORCH_CUDA_ALLOC_CONF" in os.environ or sys.platform == "win32":
        return
    if os.environ.get("EXL3_EXPANDABLE_SEGMENTS", "1") == "0":
        return
    _set_expandable_segments(True)

# Applied at import time (upstream behavior). On a gfx1201 device the first CUDA use
# re-pins this off before any real allocation — see _apply_gfx1201_pins.
_default_allocator_settings()


# First CUDA device use runs the guard (above). Patched here, before the submodules load, so
# every later cuda:0 allocation, tensor pin or device-property call goes through it.
_orig_init = torch.cuda._lazy_init
_orig_avail = torch.cuda.is_available
_orig_props = torch.cuda.get_device_properties
_guard_active = False


def _guarded_init(*args, **kwargs):
    _maybe_apply_gfx1201_pins()
    return _orig_init(*args, **kwargs)


def _guarded_avail(*args, **kwargs):
    _maybe_apply_gfx1201_pins()
    return _orig_avail(*args, **kwargs)


def _guarded_props(device=None, *args, **kwargs):
    _maybe_apply_gfx1201_pins()
    return _orig_props(device, *args, **kwargs)


torch.cuda._lazy_init = _guarded_init
torch.cuda.is_available = _guarded_avail
torch.cuda.get_device_properties = _guarded_props

from .model.config import Config
from .model.model import Model
from .tokenizer import Tokenizer, MMEmbedding
from .cache import Cache, CacheLayer_fp16, CacheLayer_quant
from .generator import Generator, Job, AsyncGenerator, AsyncJob, Filter, FormatronFilter, LLGuidanceFilter
from .generator.sampler import *