"""What the user of a program reads, in Korean where the system speaks it, else in English. M00NNY_LANG=ko or en decides otherwise."""
import locale
import os
import sys


def _korean():
    _said = os.environ.get("M00NNY_LANG") or next((os.environ[_n] for _n in ("LC_ALL", "LC_MESSAGES", "LANG") if os.environ.get(_n)), "")
    if not _said or _said in ("C", "C.UTF-8", "POSIX"):
        _said = _said or (locale.getlocale()[0] or "")
    return _said.lower().startswith(("ko", "korean"))


KOREAN = _korean()


def say(english, korean):
    return korean if KOREAN else english


def keys(text):
    """Shortcuts as the keyboard of this system has them: "Ctrl+S" is Command there on a Mac, and Ctrl+Space, which macOS keeps for itself, is Option+Esc."""
    return text.replace("Ctrl+Space", "⌥Esc").replace("Ctrl+Shift+", "⇧⌘").replace("Ctrl+", "⌘").replace("Alt+", "⌥") if sys.platform == "darwin" else text
