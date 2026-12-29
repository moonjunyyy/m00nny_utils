"""What an augmentation builds on: a stream of pictures or sound with the filters put on it so far, written as FFmpeg writes a
graph of filters (the options are those of its manual, ffmpeg-filters)."""
import itertools

_names = itertools.count()


def _text(value):
    """A value as an option of a filter in a graph: quoted for the option, then for the graph."""
    _ret = str(int(value) if isinstance(value, bool) else value)
    for _marks in ("\\':", "\\'[],;"):
        for _mark in _marks:
            _ret = _ret.replace(_mark, "\\" + _mark)
    return _ret


class Stream:
    """stream.filter(name, *args, **options) gives a new stream; the old one is not to be used again."""

    def __init__(self, parts=(), label="in"):
        self._parts, self._label = tuple(parts), label

    def filter(self, name, *args, **options):
        return filter([self], name, *args, **options)

    def hflip(self):
        return self.filter("hflip")

    def vflip(self):
        return self.filter("vflip")

    def crop(self, x, y, width, height):
        return self.filter("crop", width, height, x, y)

    def trim(self, **options):
        return self.filter("trim", **options)

    def setpts(self, expression):
        return self.filter("setpts", expression)

    def graph(self):
        """The graph from [in] to [out]; empty when nothing was put on."""
        if not self._parts:
            return ""
        return ";".join(self._parts[:-1] + (self._parts[-1].removesuffix(f"[{self._label}]") + "[out]",))


def filter(streams, name, *args, **options):
    """One stream out of several, or out of none: a filter that is a source of its own (anoisesrc, color)."""
    _label = f"s{next(_names)}"
    _options = ":".join([_text(_a) for _a in args] + [f"{_k}={_text(_v)}" for _k, _v in options.items()])
    _parts = dict.fromkeys(_part for _s in streams for _part in _s._parts)      # what two of them share stands once
    _this = "".join(f"[{_s._label}]" for _s in streams) + name + (f"={_options}" if _options else "") + f"[{_label}]"
    return Stream((*_parts, _this), _label)
