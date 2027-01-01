"""Where a solver goes: what was asked, what there is, what it can."""
import pytest
from m00nny_utils.util import devices
from m00nny_utils.util.devices import On

GPU, WEAK, CPU = ("a card", "", True, True), ("a card without 64 bits", "", True, False), ("a processor", "", False, True)
NONE = ("", "there is no driver", False, False)


@pytest.fixture(autouse=True)
def nothing_said(monkeypatch):
    for _name in ("M00NNY_DEVICE", "M00NNY_PRECISION"):
        monkeypatch.delenv(_name, raising=False)
    monkeypatch.setattr(devices, "_told", {})
    yield
    devices.want()
    devices.listener = None


def there(monkeypatch, cuda=NONE, opencl=NONE):
    monkeypatch.setattr(devices, "found", lambda: {"opencl": opencl, "cuda": cuda})


def test_nothing_said(monkeypatch):
    there(monkeypatch, GPU, GPU)                # a card is for who chooses it
    assert devices.choose("it") == On("cpu", False)


def test_chosen(monkeypatch):
    there(monkeypatch, GPU, WEAK)
    assert devices.choose("it", device="cuda") == On("cuda", False, "a card")
    assert devices.choose("it", device="cuda", usual="single") == On("cuda", True, "a card")
    assert devices.choose("it", device="opencl") == On("opencl", True, "a card without 64 bits")
    there(monkeypatch)
    with pytest.raises(ValueError, match="no driver"):
        devices.choose("it", device="cuda")


def test_what_a_solver_cannot(monkeypatch):
    there(monkeypatch, opencl=WEAK)
    assert devices.choose("it", able=(), device="opencl") == On("cpu", False)
    assert devices.choose("it", able=("double",), device="opencl") == On("cpu", False)
    assert devices.choose("it", single_is_right=False, device="opencl") == On("cpu", False)
    with pytest.raises(ValueError, match="64"):
        devices.choose("it", device="opencl", precision="double")


def test_who_says_it(monkeypatch):
    there(monkeypatch, GPU, GPU)
    monkeypatch.setenv("M00NNY_DEVICE", "opencl")
    assert devices.choose("it").device == "opencl"
    devices.want("cuda", "single")
    assert devices.choose("it") == On("cuda", True, "a card")
    assert devices.choose("it", device="cpu").device == "cpu"
    with pytest.raises(ValueError):
        devices.want("abacus")


def test_what_is_told(monkeypatch):
    there(monkeypatch, GPU)
    _lines = []
    devices.listener = _lines.append
    devices.choose("it")
    assert not _lines                           # where it always was
    devices.want("cuda")
    devices.choose("it"), devices.choose("it")
    assert len(_lines) == 1 and "CUDA a card" in _lines[0]
    devices.choose("other", able=())
    assert len(_lines) == 2 and "other: cpu" in _lines[1]
