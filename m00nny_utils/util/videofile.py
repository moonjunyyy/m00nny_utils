from fractions import Fraction
from .mediafile import _Media, _MediaFile, _MediaFileManager


class _VideoFile(_MediaFile):
    _kind = "video"

    def _describe(self, streams):
        self.widths = [_s["width"] for _s in streams]
        self.heights = [_s["height"] for _s in streams]
        self.frame_rates = [_s["frame_rate"] for _s in streams]
        self.duration = [_s["duration"] for _s in streams]
        # Containers that do not store the frame count: duration x frame rate.
        self.nb_frames = [_s["frames"] or int(round(max(_s["duration"], 0) * float(Fraction(_s["frame_rate"])))) for _s in streams]
        self.tags = [_s["tags"] for _s in streams]

    def decode(self, request):
        _source = self._open()
        _index = self._stream(request)
        _duration = self.duration[_index]
        _start, _length = self._part(request, _duration)
        _rate = float(Fraction(self.frame_rates[_index]))
        # The metadata describes what is decoded: the slice, not the whole stream.
        _seconds = max(_duration - _start, 0) if _length < 0 else _length
        _graph, _ = self._augmented(request, {
            "width": self.widths[_index],
            "height": self.heights[_index],
            "duration": _seconds,
            "nb_frames": int(round(_seconds * _rate)),
            "frame_rate": _rate,
        })
        _code, _mean, _std = self._numbers(request, "B")
        _data, _shape = self._native.decode(_source, _index, _start, _length, _graph, False, 0, 0, _code, _mean, _std)
        return self._given(request, _data, _shape, _code)      # (frames, height, width, 3)


class _VideoFileManager(_MediaFileManager):
    _managed_class = _VideoFile


class Video(_Media):
    _manager_class = _VideoFileManager


# The earlier name of Video.
VideoFile = Video
