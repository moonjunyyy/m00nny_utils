from .mediafile import _Media, _MediaFile, _MediaFileManager


class _ImageFile(_MediaFile):
    _kind = "video"
    _still = True

    def _describe(self, streams):
        self.widths = [_s["width"] for _s in streams]
        self.heights = [_s["height"] for _s in streams]

    def decode(self, request):
        _source = self._open()
        _index = self._stream(request)
        _graph, _ = self._augmented(request, {"width": self.widths[_index], "height": self.heights[_index]})
        _code, _mean, _std = self._numbers(request, "B")
        _data, _shape = self._native.decode(_source, _index, 0, -1, _graph, True, 0, 0, _code, _mean, _std)
        return self._given(request, _data, _shape, _code)      # (height, width, 3)


class _ImageFileManager(_MediaFileManager):
    _managed_class = _ImageFile


class Image(_Media):
    # image[augment]: no time axis, so the key is the augmentation policy (and/or a stream); see _Media.__getitem__.
    _manager_class = _ImageFileManager
