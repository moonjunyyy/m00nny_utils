"""Media files: pictures, video, sound and arrays that decode themselves, with an augmentation put on while they do. The
decoding is C++ on the FFmpeg libraries (media/csrc); here is what is asked for and how it is given."""
import os
import numpy as np
from enum import Enum
from ..system.task_pool import Lock
from dataclasses import dataclass
from typing import Optional, Union, Tuple, Iterable
from ..media.native import native
from .augmentation import Augmentation, Stream

PathLike = Union[str, bytes, os.PathLike]


class MediaFileReturnType(Enum):
    NumPy = "ndarray"
    PyTorch = "torch"
    RawBytes = "bytes"


class MediaFileDataType(Enum):
    UInt8 = "uint8"
    Int8 = "int8"
    Int16 = "int16"
    Int32 = "int32"
    Float16 = "float16"
    Float32 = "float32"
    Float64 = "float64"


@dataclass
class MediaStreamRef:
    index: int
    kind: str


@dataclass
class MediaDecodeRequest:
    stream: MediaStreamRef
    time_slice: Union[int, slice]
    return_type: MediaFileReturnType
    data_type: MediaFileDataType
    normalize: Optional[Tuple[float, float]] = None
    aug_policy: Optional[Augmentation] = None


# The numbers as C++ writes them (codes of the struct module). It has no float16: that is rounded once, from float64.
_CODES = {
    MediaFileDataType.UInt8: "B",
    MediaFileDataType.Int8: "b",
    MediaFileDataType.Int16: "h",
    MediaFileDataType.Int32: "i",
    MediaFileDataType.Float16: "d",
    MediaFileDataType.Float32: "f",
    MediaFileDataType.Float64: "d",
}


def _torch():
    """torch, for what is asked for as a tensor: the media themselves need NumPy and ffmpeg alone."""
    try:
        import torch
    except ModuleNotFoundError as e:
        raise ImportError("m00nny_utils: tensors and torch files need torch, which is not installed: install "
                          "m00nny-utils[ml]") from e
    return torch


class _MediaFile:
    """A file and what it says of its streams, read when it is first asked for: a dataset may hold a million of these."""
    # What a stream of this file is called in a MediaStreamRef ("video", "audio"); set by the subclass.
    _kind = None
    # A still picture: its size may be known from the picture alone, so it is decoded when the file is opened.
    _still = False
    _native = native

    def __init__(self, filename: PathLike):
        self.filename = filename

    def __getattr__(self, name):
        # Asked for before the file was opened: what _describe sets (streams, widths, sample_rate ...).
        if name.startswith("_") or "streams" in self.__dict__:
            raise AttributeError(f"{type(self).__name__} has no {name}")
        self._open()
        return getattr(self, name)

    def _open(self):
        """The file, open for one decoding, in C++."""
        _source, _streams = native.open(self.filename, self._kind, self._still)
        if "streams" not in self.__dict__:
            self._describe(_streams)
            self.streams = _streams     # last: with it the rest is there, whichever thread looks
        return _source

    def _describe(self, streams):
        """Sets what the file is known by, a list over its streams for each."""

    def _stream(self, request):
        """The index of the stream asked for."""
        _index = request.stream.index if request.stream else 0
        if _index < 0 or _index >= len(self.streams):
            raise IndexError(f"{self.filename}: {self._kind} stream index out of range")
        return _index

    def _part(self, request, duration):
        """(start, length) in seconds of the time slice; a length below 0: to the end. duration below 0: not known."""
        _slice = slice(None) if request.time_slice is None else request.time_slice
        if not isinstance(_slice, slice):
            raise ValueError(f"{self._kind} time_slice must be a slice object")
        _start, _stop = _slice.start or 0, _slice.stop
        if _start < 0 or (_stop is not None and _start >= _stop) or (duration >= 0 and max(_start, _stop or 0) > duration):
            raise IndexError("Time slice out of range")
        return _start, (-1 if _stop is None else _stop - _start)

    def decode(self, request: MediaDecodeRequest) -> Union[bytes, "np.ndarray", "torch.Tensor"]:
        raise NotImplementedError("_MediaFile is an abstract base class: use Image, Video, Audio or ArrayImage")

    def get_streams(self) -> Iterable[MediaStreamRef]:
        for idx, _ in enumerate(self.streams):
            yield MediaStreamRef(kind=self._kind, index=idx)

    @staticmethod
    def _augmented(request, meta):
        """(the graph of filters, the metadata after it) of the augmentation asked for."""
        if not request.aug_policy:
            return "", meta
        _stream, meta = request.aug_policy.apply(Stream(), meta)
        return _stream.graph(), meta

    @staticmethod
    def _numbers(request, raw):
        """(type, mean, std) for C++; raw: the type the decoder gives."""
        if request.return_type == MediaFileReturnType.RawBytes:
            return raw, (), ()
        if request.normalize is None:
            return _CODES[request.data_type], (), ()
        _mean, _std = np.broadcast_arrays(*(np.ravel(_n).astype(np.float64) for _n in request.normalize))
        return _CODES[request.data_type], _mean.tolist(), _std.tolist()

    @staticmethod
    def _given(request, data, shape, code):
        """What C++ made, as what was asked for: an array over the same memory, or a tensor over it."""
        if request.return_type == MediaFileReturnType.RawBytes:
            return bytes(data)
        _array = np.frombuffer(data, code).reshape(shape)
        if request.data_type == MediaFileDataType.Float16:
            _array = _array.astype(np.float16)
        return _array if request.return_type == MediaFileReturnType.NumPy else _torch().from_numpy(_array)


class _MediaFileManager:
    _managed_class = None

    def __new__(cls):
        # One manager per manager class (image, video, audio): looked up on the class itself, not inherited.
        if "_instance" not in cls.__dict__:
            cls._instance = super().__new__(cls)
            cls._instance._files = {}
            cls._instance._ref_count = {}
            cls._instance._lock = Lock()
        return cls._instance

    def get_file(self, filename, *args):
        # args: what the file object takes besides its name; a file opened with other args is another object.
        key = (filename, *args) if args else filename
        with self._lock:
            if key not in self._files:
                self._files[key] = self.__class__._managed_class(filename, *args)
                self._ref_count[key] = 0
            self._ref_count[key] += 1
            return self._files[key]

    def release_file(self, filename, *args):
        key = (filename, *args) if args else filename
        with self._lock:
            if key not in self._files:
                return
            self._ref_count[key] -= 1
            if self._ref_count[key] <= 0:
                del self._files[key]
                del self._ref_count[key]


class _Media:
    _manager_class = _MediaFileManager

    def __init__(
        self,
        filename: PathLike,
        return_type: MediaFileReturnType = MediaFileReturnType.NumPy,
        data_type: MediaFileDataType = MediaFileDataType.Float32,
        normalize: Optional[Tuple[float, float]] = None,
        file_args: tuple = (),
    ):
        """return_type: a NumPy array, a PyTorch tensor (needs torch), or the decoder's own bytes; data_type: of its
        numbers; normalize: (mean, std), a number each or one for each channel, giving (x - mean) / std."""
        self.filename = filename
        self._file_args = tuple(file_args)
        self._manager = self.__class__._manager_class()
        self._file = self._manager.get_file(self.filename, *self._file_args)
        self.return_type = return_type
        self.data_type = data_type
        self.normalize = normalize

    def __del__(self):
        manager = getattr(self, "_manager", None)
        if manager is not None:
            manager.release_file(self.filename, *getattr(self, "_file_args", ()))

    def get_stream(self) -> Iterable[MediaStreamRef]:
        return self._file.get_streams()

    def __getitem__(
        self,
        key: Union[None, int, slice, Augmentation, MediaStreamRef, tuple] = None,
    ):
        """
        Decode the media. The key says what to decode and how, by the type of each part, alone or
        several in a tuple (any order):
            int or slice     the time slice (seconds); none: the whole stream
            Augmentation     the augmentation policy applied while decoding
            MediaStreamRef   the stream; none: the first
        image[augment], video[0:3], video[0:3, augment], audio[1:2, augment, stream], image[None]
        """
        idx, aug_policy, stream = None, None, None
        for part in key if isinstance(key, tuple) else (key,):
            if part is None:
                continue
            if isinstance(part, Augmentation):
                aug_policy = part
            elif isinstance(part, MediaStreamRef):
                stream = part
            elif isinstance(part, (int, slice)):
                idx = part
            else:
                raise TypeError(
                    f"{self.__class__.__name__}[...]: a time slice, an Augmentation or a MediaStreamRef "
                    f"is expected, not {type(part).__name__}"
                )
        request = MediaDecodeRequest(
            stream=stream,
            time_slice=idx,
            return_type=self.return_type,
            data_type=self.data_type,
            normalize=self.normalize,
            aug_policy=aug_policy,
        )
        return self._file.decode(request)
