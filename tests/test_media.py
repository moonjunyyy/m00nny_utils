"""The media files against the program ffmpeg: the same pictures and samples, at any start."""
import shutil
import subprocess

import numpy as np
import pytest

pytest.importorskip("m00nny_utils.media.native", reason="no FFmpeg libraries to build on", exc_type=ImportError)
from m00nny_utils.util.arrayfile import ArrayImage  # noqa: E402
from m00nny_utils.util.audiofile import Audio  # noqa: E402
from m00nny_utils.util.augmentation import AddWhiteNoise, Compose, RandomHFlip, Resample, Resize, TrimVideo  # noqa: E402
from m00nny_utils.util.imagefile import Image  # noqa: E402
from m00nny_utils.util.mediafile import MediaFileDataType as Type  # noqa: E402
from m00nny_utils.util.videofile import Video  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="the program ffmpeg makes the files")
WIDTH, HEIGHT = 64, 48


def _program(*args):
    return subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *map(str, args)], check=True, capture_output=True).stdout


def _pictures(path, *before, filters="null", shape=(HEIGHT, WIDTH, 3)):
    _raw = _program(*before, "-i", path, "-vf", filters, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:")
    return np.frombuffer(_raw, np.uint8).reshape(-1, *shape)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    _at = tmp_path_factory.mktemp("media")
    _source = ("-f", "lavfi", "-i", f"testsrc2=s={WIDTH}x{HEIGHT}:r=30:d=3")
    _program(*_source, "-frames:v", 1, _at / "a.png")
    _program(*_source, "-c:v", "mpeg4", _at / "steady.mp4")
    _program(*_source, "-vf", "select='not(mod(n,3))+lt(mod(n,17),5)'", "-fps_mode", "vfr", "-c:v", "mpeg4", _at / "uneven.mp4")
    _program("-f", "lavfi", "-i", "aevalsrc='.3*sin(2765*t)|.3*sin(900*t*t)':s=44100:d=2", _at / "a.wav")
    return _at


def test_picture(files):
    assert (Image(files / "a.png")[None] == _pictures(files / "a.png")[0]).all()
    _got = Image(files / "a.png")[Compose([RandomHFlip(1.), Resize(20, 30)])]
    assert (_got == _pictures(files / "a.png", filters="hflip,scale=20:30", shape=(30, 20, 3))[0]).all()


@pytest.mark.parametrize("name", ["steady.mp4", "uneven.mp4"])
@pytest.mark.parametrize("start", [0, .4, .4137, .4411, .4685, .7, 1.05])
def test_video_from_any_start(files, name, start):
    _got = Video(files / name, data_type=Type.UInt8)[start:start + .6]
    _want = _pictures(files / name, "-ss", start, "-t", .6)
    assert _got.shape == _want.shape and (_got == _want).all()


def test_video_through_a_filter(files):
    assert len(Video(files / "steady.mp4")[0:2, TrimVideo(.5, 1.)]) == 15


def test_sound(files):
    _whole = Audio(files / "a.wav", data_type=Type.Int16)
    _want = np.frombuffer(_program("-i", files / "a.wav", "-f", "s16le", "pipe:"), np.int16).reshape(-1, 2).T
    assert (_whole[None] == _want).all() and (_whole[.5:1] == _want[:, 22050:44100]).all()
    assert _whole[0:1, Resample(8000)].shape == (2, 8000)
    _noise = _whole[0:1, AddWhiteNoise(.05, seed=1)].astype(int) - _want[:, :44100]
    assert 0 < np.abs(_noise).max() <= .05 * 32768 + 1      # the sound keeps its channels and its level


@pytest.mark.parametrize("kind", list(Type))
def test_numbers(files, kind):
    _plain = _pictures(files / "a.png")[0]
    _got = Image(files / "a.png", data_type=kind)[None]
    assert _got.dtype == kind.value and (_got == _plain.astype(kind.value)).all() and _got.flags.writeable
    if "float" in kind.value:
        _mean, _std = (120., 110., 100.), (60., 50., 40.)
        assert (Image(files / "a.png", data_type=kind, normalize=(_mean, _std))[None]
                == ((_plain.astype(np.float64) - _mean) / _std).astype(kind.value)).all()


def test_picture_of_an_array(tmp_path):
    _all = np.random.default_rng(0).integers(0, 256, (3, 9, 11), np.uint8)
    (tmp_path / "a.idx").write_bytes(bytes([0, 0, 8, 3]) + np.array(_all.shape, ">u4").tobytes() + _all.tobytes())
    _got = ArrayImage(tmp_path / "a.idx", 1)
    assert (_got[None] == _all[1][..., None]).all() and (_got[RandomHFlip(1.)] == _all[1][:, ::-1, None]).all()


def test_refuses(files):
    with pytest.raises(FileNotFoundError):
        Image(files / "none.png")[None]
    with pytest.raises(IndexError):
        Image(files / "a.wav")[None]
    with pytest.raises(IndexError):
        Video(files / "steady.mp4")[2:9]
