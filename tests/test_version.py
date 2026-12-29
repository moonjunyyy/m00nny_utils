"""The version is written in two places; they say the same, and the changelog knows it."""
import pathlib
import tomllib

import m00nny_utils

ROOT = pathlib.Path(__file__).parent.parent


def test_version():
    _version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    assert m00nny_utils.__version__ == _version
    assert f"## {_version}\n" in (ROOT / "changelog.md").read_text(encoding="utf-8")
