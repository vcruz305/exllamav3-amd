"""gfx1201 first-CUDA-use guard: the three documented fault paths must be off by default.

doc/gfx1201-loadfault.md: expandable-segments VA mapping faults (~40% of unpinned 27B-class
loads) and the Triton RMS-norm kernels stall every first-forward on gfx1201 + triton 3.9.0.
A forgotten ``source tools/strix_halo/env.gfx1201.sh`` used to re-enable all of them; the
library now pins them at the first CUDA device use. The seam below is pure Python
(arch string + environ dict), so it runs on a CPU-only host with no GPU and no CUDA.
"""

import pytest

import os
import types
import torch

from _amd_port_stubs import install_stubs

install_stubs()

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
    for key in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF"):
        monkeypatch.delenv(key, raising=False)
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


def test_lazy_guard_on_mixed_host(monkeypatch):
    # Even with Strix Halo first, all process-wide pins have to be in place.
    queued, setters = [], []
    for key in PINS + ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(torch.version, "hip", "mock", raising=False)
    monkeypatch.setattr(torch.cuda, "_lazy_call", queued.append)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: types.SimpleNamespace(
        gcnArchName=("gfx1151", "gfx1201:smem")[i]))
    monkeypatch.setattr(exllamav3, "_set_expandable_segments", setters.append)
    avail = torch.cuda.is_available
    exllamav3._install_gfx1201_guard()
    assert torch.cuda.is_available is avail
    assert len(queued) == 1 and not setters
    queued[0]()
    assert setters == [False]
    assert all(os.environ[k] == "0" for k in PINS)


def test_non_hip_skips_registration(monkeypatch):
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "_lazy_call", lambda f: pytest.fail("CPU/CUDA guard"))
    exllamav3._install_gfx1201_guard()


@pytest.mark.parametrize("setting", ["PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF",
                                      "PYTORCH_HIP_ALLOC_CONF", "EXL3_EXPANDABLE_SEGMENTS"])
def test_explicit_allocator_choice(monkeypatch, setting):
    setters = []
    for key in PINS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(setting, "1" if setting in PINS else "expandable_segments:True")
    monkeypatch.setattr(exllamav3, "_set_expandable_segments", setters.append)
    exllamav3._apply_gfx1201_pins("gfx1201")
    assert not setters
    assert os.environ["EXL3_TRITON_NORM"] == "0"
    assert os.environ["EXL3_GR_TRITON"] == "0"
