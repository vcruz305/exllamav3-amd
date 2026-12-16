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
    # Other pins must not override an explicit allocator choice.
    if "EXL3_EXPANDABLE_SEGMENTS" in forced and not _allocator_configured():
        _set_expandable_segments(False)
    return forced, warned


def _allocator_configured():
    return any(k in os.environ for k in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF",
                                         "PYTORCH_HIP_ALLOC_CONF"))


def _apply_visible_gfx1201_pins():
    # The allocator and both environment switches are process-wide. A mixed host
    # needs the safe defaults even when the R9700 is not the current device.
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        arch = getattr(props, "gcnArchName", "").split(":", 1)[0]
        if arch == "gfx1201":
            _apply_gfx1201_pins(arch)
            break


def _install_gfx1201_guard():
    if not torch.version.hip:
        return
    # PyTorch drains this queue once during initialization, or runs the
    # callback now if already initialized. Never replace torch.cuda functions
    # or turn a mere availability check into a device initialization.
    enqueue = getattr(torch.cuda, "_lazy_call", None)
    if enqueue is not None:
        enqueue(_apply_visible_gfx1201_pins)
    elif torch.cuda.is_available():
        _apply_visible_gfx1201_pins()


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
    if _allocator_configured() or sys.platform == "win32":
        return
    if os.environ.get("EXL3_EXPANDABLE_SEGMENTS", "1") == "0":
        return
    _set_expandable_segments(True)

_default_allocator_settings()
_install_gfx1201_guard()

from .model.config import Config
from .model.model import Model
from .tokenizer import Tokenizer, MMEmbedding
from .cache import Cache, CacheLayer_fp16, CacheLayer_quant
from .generator import Generator, Job, AsyncGenerator, AsyncJob, Filter, FormatronFilter, LLGuidanceFilter
from .generator.sampler import *
