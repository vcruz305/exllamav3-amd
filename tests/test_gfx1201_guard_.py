"""gfx1201 first-CUDA-use guard: the three documented fault paths must be off by default.

doc/gfx1201-loadfault.md: expandable-segments VA mapping faults (~40% of unpinned 27B-class
loads) and the Triton RMS-norm kernels stall every first-forward on gfx1201 + triton 3.9.0.
A forgotten ``source tools/strix_halo/env.gfx1201.sh`` used to re-enable all of them; the
library now pins them at the first CUDA device use. The seam below is pure Python
(arch string + environ dict), so it runs on a CPU-only host with no GPU and no CUDA.
"""

import pytest

import importlib.util
import os
import sys
import types


class _Sink:
    """Attribute and call sink: module-level references resolve; calls return another sink."""
    def __call__(self, *args, **kwargs):
        return _Sink()
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Sink()
    def __iter__(self):
        return iter(())


def _stub_module(name, attrs = None):
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.util.spec_from_loader(name, loader = None)
    if attrs:
        mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod

# CPU-only host shim, same pattern as tests/test_dflash2_port_.py: stub exllamav3.ext so the
# package import completes without the compiled extension (which needs libamdhip64). The
# guard seam itself is pure Python and never calls into the extension.
if "exllamav3.ext" not in sys.modules:
    _stub_module("exllamav3.ext", {"exllamav3_ext": _Sink()})

import exllamav3  # noqa: E402

_gfx1201_guard = exllamav3._gfx1201_guard
_apply_gfx1201_pins = exllamav3._apply_gfx1201_pins
_default_allocator_settings = exllamav3._default_allocator_settings


PINS = ("EXL3_EXPANDABLE_SEGMENTS", "EXL3_TRITON_NORM", "EXL3_GR_TRITON")
pytestmark = pytest.mark.nogpu


def test_unset_pins_all_forced_off():
    forced, warned = _gfx1201_guard("gfx1201", {})
    assert forced == dict.fromkeys(PINS, "0")
    assert warned == []


def test_explicit_one_is_respected_with_warning():
    environ = {"EXL3_TRITON_NORM": "1"}
    forced, warned = _gfx1201_guard("gfx1201", environ)
    assert "EXL3_TRITON_NORM" not in forced
    assert set(forced) == set(PINS) - {"EXL3_TRITON_NORM"}
    assert len(warned) == 1 and warned[0] == "EXL3_TRITON_NORM"


def test_explicit_zero_is_silent():
    environ = {key: "0" for key in PINS}
    forced, warned = _gfx1201_guard("gfx1201", environ)
    assert forced == dict.fromkeys(PINS, "0")
    assert warned == []


def test_other_arches_untouched():
    for arch in ("gfx1200", "gfx1151", "gfx1100", "sm_90"):
        forced, warned = _gfx1201_guard(arch, {})
        assert forced == {} and warned == []



def test_apply_writes_env_and_restores_allocator(monkeypatch):
    seen = []
    monkeypatch.setattr(exllamav3, "_set_expandable_segments", lambda enable: seen.append(enable))
    for key in PINS:
        monkeypatch.delenv(key, raising = False)
    forced, warned = _apply_gfx1201_pins("gfx1201", environ = {})
    assert os.environ["EXL3_EXPANDABLE_SEGMENTS"] == "0"
    assert os.environ["EXL3_TRITON_NORM"] == "0"
    assert os.environ["EXL3_GR_TRITON"] == "0"
    assert seen == [False]  # undo the import-time enable; the re-pin is a no-op with the pin set


def test_default_allocator_off_when_pinned(monkeypatch):
    monkeypatch.setattr(exllamav3, "_set_expandable_segments", lambda enable: None)
    monkeypatch.setenv("EXL3_EXPANDABLE_SEGMENTS", "0")
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising = False)
    _default_allocator_settings()  # pin == 0 short-circuits before the setter


def test_non_gfx1201_leaves_env_alone(monkeypatch):
    import os
    for key in PINS:
        monkeypatch.delenv(key, raising = False)
    _apply_gfx1201_pins("gfx1200", environ = {})
    assert all(key not in os.environ for key in PINS)


def test_wrapped_is_available_no_recursion_and_forces_trio(monkeypatch):
    # Regression: the guard must call the ORIGINAL torch.cuda entries (saved before
    # patching) and stay re-entrancy guarded — calling the wrapped entries from inside
    # recursed (_maybe_apply -> is_available -> _guarded_avail -> _maybe_apply -> ...)
    # until RecursionError, killing every import-exllamav3 CUDA path on gfx1201.
    import os
    import torch

    for key in PINS:
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setattr(torch.version, "hip", "fake-hip", raising = False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(exllamav3, "_orig_avail", lambda *a, **k: True)
    monkeypatch.setattr(exllamav3, "_orig_props",
                        lambda dev = None: types.SimpleNamespace(gcnArchName = "gfx1201:smem"))
    monkeypatch.setattr(exllamav3, "_set_expandable_segments", lambda enable: None)

    wrapped = torch.cuda.is_available  # patched by exllamav3 at import

    assert wrapped() is True  # (a) no RecursionError through the wrapped entry
    # (b) the trio was forced off in os.environ
    assert all(os.environ.get(key) == "0" for key in PINS)

    assert wrapped() is True  # (c) second call is a no-op
    assert all(os.environ.get(key) == "0" for key in PINS)
    assert exllamav3._guard_active is False