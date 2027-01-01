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


def test_alone(monkeypatch):
    there(monkeypatch, GPU, GPU)
    assert devices.choose("it", 100, least=1000) == On("cpu", False)
    assert devices.choose("it", 2000, least=1000) == On("cuda", False, "a card")
    assert devices.choose("it", 2000, least=1000, usual="single") == On("cuda", True, "a card")
    assert devices.choose("it", 2000, least=1000, able=()) == On("cpu", False)
    there(monkeypatch, opencl=CPU)              # a processor by another way is no card
    assert devices.choose("it", 2000) == On("cpu", False)


def test_digits(monkeypatch):
    there(monkeypatch, opencl=WEAK)
    assert devices.choose("it", 1) == On("opencl", True, "a card without 64 bits")
    assert devices.choose("it", 1, single_is_right=False) == On("cpu", False)
    assert devices.choose("it", 1, precision="double") == On("cpu", False)
    with pytest.raises(ValueError, match="64"):
        devices.choose("it", 1, device="opencl", precision="double")
    with pytest.raises(ValueError, match="no driver"):
        devices.choose("it", 1, device="cuda")


def test_who_says_it(monkeypatch):
    there(monkeypatch, GPU, GPU)
    monkeypatch.setenv("M00NNY_DEVICE", "opencl")
    assert devices.choose("it", 1, least=9).device == "opencl"
    devices.want("cuda", "single")
    assert devices.choose("it", 1, least=9) == On("cuda", True, "a card")
    assert devices.choose("it", 1, device="cpu").device == "cpu"
    with pytest.raises(ValueError):
        devices.want("abacus")


def test_what_is_told(monkeypatch):
    there(monkeypatch, GPU)
    _lines = []
    devices.listener = _lines.append
    devices.choose("it", 1, least=9)
    assert not _lines                           # where it always was
    devices.choose("it", 10, least=9)
    devices.choose("it", 10, least=9)
    assert len(_lines) == 1 and "CUDA a card" in _lines[0]
    devices.choose("light", 1, least=9, able=("single",), usual="single", cpu=("single",), precision="double")
    assert len(_lines) == 2                     # it has not the digits that were asked for


def test_no_room(monkeypatch):
    there(monkeypatch, GPU)

    def work(on):
        if on.device != "cpu":
            raise RuntimeError("CUDA: MemAlloc failed (2, OUT_OF_MEMORY)")
        return "done"
    assert devices.run("it", devices.choose("it", 1), work) == "done"
    with pytest.raises(RuntimeError):           # who asked for the card is told
        devices.run("it", devices.choose("it", 1, device="cuda"), work, asked="cuda")
