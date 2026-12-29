"""Settings of a program as one dataclass, read by a command line and by a panel of controls alike.

    @dataclass
    class Settings:
        size: float = param(0.25, low=0.01, high=0.5, step=0.01, label="Size")
        wall: str = param("zero", choices=("zero", "free"), label="Wall")

add_arguments(parser, Settings) gives --size and --wall; gui.window.Window(Settings()) gives a slider and a list.
"""
import dataclasses
from dataclasses import dataclass
from typing import Any, Optional, Sequence


def param(default, *, low=None, high=None, step=None, choices: Optional[Sequence] = None, label=None, help="",
          names: Optional[Sequence] = None, lines=False, button=False, log=False,
          glyph=None, tiles=False, more=False, unit="", group=""):
    """A dataclass field that says how it may be set. Numbers: low, high, step. One of several: choices.
    names: what a panel calls the choices. lines: a text of several lines (names: of the button that takes it).
    button: something to press, not to set; it is no argument of a command line.
    log: a slider by factors. more: folded away. glyph(value): a small picture that follows the value, as strokes: points in
    0 .. 1 (y upward), or (points, width, fill, (r, g, b)). tiles: the choices as buttons, with glyph(choice) on each.
    unit: of the number. group: the step of the panel it belongs to; "bar": over the picture."""
    return dataclasses.field(default=default, metadata=dict(
        low=low, high=high, step=step, choices=choices, label=label, help=help, names=names, lines=lines, button=button,
        log=log, glyph=glyph, tiles=tiles, more=more, unit=unit, group=group))


@dataclass(frozen=True)
class ParamInfo:
    name: str
    type: type
    default: Any
    label: str
    help: str = ""
    low: Any = None
    high: Any = None
    step: Any = None
    choices: Optional[Sequence] = None
    names: Optional[Sequence] = None
    lines: bool = False
    button: bool = False
    log: bool = False
    glyph: Any = None
    tiles: bool = False
    more: bool = False
    unit: str = ""
    group: str = ""

    def check(self, value):
        """The value as the type of the setting; ValueError when it lies outside what the setting allows."""
        _value = self.type(value)
        if self.choices is not None and _value not in self.choices:
            raise ValueError(f"{self.name}: {_value!r} is not one of {list(self.choices)}")
        if (self.low is not None and _value < self.low) or (self.high is not None and _value > self.high):
            raise ValueError(f"{self.name}: {_value} is outside {self.low} .. {self.high}")
        return _value


def describe(settings):
    """The ParamInfo of every field of a dataclass (the class, or an instance: its values are then the defaults)."""
    _ret = []
    for _f in dataclasses.fields(settings):
        _default = _f.default if isinstance(settings, type) else getattr(settings, _f.name)
        _meta = {_k: _v for _k, _v in _f.metadata.items() if _k in ParamInfo.__dataclass_fields__}
        _meta["label"] = _meta.get("label") or _f.name.replace("_", " ").capitalize()
        _ret.append(ParamInfo(name=_f.name, type=type(_f.default), default=_default, **_meta))
    return _ret


def add_arguments(parser, settings):
    """A flag for each setting: --name VALUE; --name / --no-name for a bool."""
    import argparse
    for _p in describe(settings):
        if _p.button:
            continue
        _flag = "--" + _p.name.replace("_", "-")
        _help = (_p.help or _p.label).replace("%", "%%") + (f" [{_p.unit}]".replace("%", "%%") if _p.unit else "") + f" (default: {_p.default})"
        if _p.type is bool:
            parser.add_argument(_flag, dest=_p.name, action=argparse.BooleanOptionalAction, default=_p.default, help=_help)
        else:
            parser.add_argument(_flag, dest=_p.name, type=_p.type, default=_p.default, choices=_p.choices,
                                metavar=None if _p.choices else _p.name.upper(), help=_help)
    return parser


def from_namespace(settings, namespace):
    """The dataclass filled from parsed arguments, each checked against its limits."""
    return settings(**{_p.name: _p.check(getattr(namespace, _p.name)) for _p in describe(settings) if not _p.button})
