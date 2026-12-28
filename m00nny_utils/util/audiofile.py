from .mediafile import MediaFileReturnType, _Media, _MediaFile, _MediaFileManager


class _AudioFile(_MediaFile):
    _kind = "audio"

    def _describe(self, streams):
        self.formats = [_s["codec"] for _s in streams]
        self.channels = [_s["channels"] for _s in streams]
        self.sample_rate = [_s["sample_rate"] for _s in streams]
        self.duration = [_s["duration"] for _s in streams]
        # Containers that do not store the sample count (wav, flac): duration x sample rate.
        self.nb_samples = [_s["frames"] or int(max(_s["duration"], 0) * _s["sample_rate"]) for _s in streams]
        self.tags = [_s["tags"] for _s in streams]

    def decode(self, request):
        _source = self._open()
        _index = self._stream(request)
        _duration, _rate = self.duration[_index], self.sample_rate[_index]
        _start, _length = self._part(request, _duration)
        _seconds = max(_duration - _start, 0) if _length < 0 else _length
        _graph, _meta = self._augmented(request, {
            "index": _index,
            "nb_channels": self.channels[_index],
            "sample_rate": _rate,
            "duration": _seconds,
            "nb_samples": int(_rate * _seconds),
        })
        _code, _mean, _std = self._numbers(request, "h")
        # 16-bit samples, at the channel count and rate the metadata says after the augmentations.
        _data, _shape = self._native.decode(_source, _index, _start, _length, _graph, False,
                                            _meta["nb_channels"], _meta["sample_rate"], _code, _mean, _std)
        _ret = self._given(request, _data, _shape, _code)
        # The decoder interleaves the channels, (samples, channels); returned as (channels, samples).
        return _ret if request.return_type == MediaFileReturnType.RawBytes else _ret.T


class _AudioFileManager(_MediaFileManager):
    _managed_class = _AudioFile


class Audio(_Media):
    _manager_class = _AudioFileManager
