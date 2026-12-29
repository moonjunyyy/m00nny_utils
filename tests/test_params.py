"""What util.params says of a setting, and that a button is no argument."""
import argparse
import dataclasses

from m00nny_utils.util.params import add_arguments, describe, from_namespace, param


@dataclasses.dataclass
class Some:
    size: float = param(0.1, low=0.01, high=10.0, log=True, glyph=lambda v: [[[0, 0], [v, v]]])
    kind: str = param("a", choices=("a", "b"), names=("first", "second"), tiles=True)
    text: str = param("", lines=True, more=True)
    go: bool = param(False, button=True)


def test_settings():
    _all = {_p.name: _p for _p in describe(Some)}
    assert _all["size"].log and _all["kind"].tiles and _all["text"].lines and _all["text"].more and _all["go"].button
    _parser = argparse.ArgumentParser()
    add_arguments(_parser, Some)
    _got = from_namespace(Some, _parser.parse_args(["--size", "2", "--kind", "b"]))
    assert (_got.size, _got.kind, _got.go) == (2.0, "b", False)
    assert "--go" not in _parser.format_help()
