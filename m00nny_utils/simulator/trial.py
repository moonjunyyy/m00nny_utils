"""Trying a window that no one sees: a display of its own (Xvfb), and a thread in the user's place. For the tests of a simulator.

    with display() as number: subprocess.run([.., __file__], env=on(number))        # a window wants a process of its own
    use(Waves(), Settings(), user)                                                  # there; user(window, until) runs beside it
"""
import contextlib
import os
import shutil
import subprocess
import threading
import time


class NoDisplay(Exception):
    pass


@contextlib.contextmanager
def display(size="1280x980"):
    """The number of a display; NoDisplay says why there is none."""
    if not shutil.which("Xvfb"):
        raise NoDisplay("no Xvfb here")
    from ..gui.native import native
    if not native.HAS_WINDOWS:
        raise NoDisplay("m00nny_utils.gui was built without GTK")
    _read, _write = os.pipe()
    _keys = os.environ.get("XKB_CONFIG_ROOT")
    _server = subprocess.Popen(["Xvfb", "-displayfd", str(_write), "-screen", "0", f"{size}x24", "-nolisten", "tcp", *(["-xkbdir", _keys] if _keys else [])],
                               pass_fds=[_write], stderr=subprocess.DEVNULL)
    os.close(_write)
    _number = os.read(_read, 16).decode().strip()       # empty if it ended without a display
    os.close(_read)
    if not _number:
        raise NoDisplay("Xvfb did not start")
    try:
        yield f":{_number}"
    finally:
        _server.terminate()
        _server.wait()


def on(number):
    """The environment of a process whose windows go there."""
    return {**os.environ, "DISPLAY": number, "GDK_BACKEND": "x11", "LIBGL_ALWAYS_SOFTWARE": "1", "M00NNY_STATE": os.environ.get("M00NNY_STATE", "")}


def use(simulator, settings, user, picture=None):
    """Runs the window while user(window, until) uses it; window.fields and window.drawn_curves count what was shown. picture: a file for
    how it looks at the end. What goes wrong in the thread is raised here."""
    from .program import program

    class Watched(program()):
        fields = drawn_curves = 0

        def field(self, values):
            super().field(values)
            self.fields += 1

        def curves(self, curves):
            super().curves(curves)
            self.drawn_curves += 1

    _made = Watched(simulator, settings)
    _failed = []

    def _until(condition, what, seconds=60):
        _end = time.monotonic() + seconds
        while not condition():
            if _made.trouble:
                raise RuntimeError(_made.trouble)
            if time.monotonic() > _end:
                raise TimeoutError(f"{what}; the status reads: {_made.status_line}")
            time.sleep(0.02)

    def _user():
        try:
            user(_made, _until)
            if picture:
                if os.path.exists(picture):
                    os.remove(picture)
                for _ in range(20):             # a busy machine may not have drawn it when it is asked
                    time.sleep(0.5)
                    _made.save(picture)
                    time.sleep(0.5)
                    if os.path.exists(picture) and os.path.getsize(picture) > 20000:
                        break
                else:
                    raise TimeoutError(f"the picture of the window: {_made.trouble}")
        except BaseException as _error:
            _failed.append(_error)
        _made.quit()

    _thread = threading.Thread(target=_user)
    _thread.start()
    _made.run()
    _thread.join()
    if _failed:
        raise _failed[0]


def emptied(window):
    """Every script is closed, so that one is there that says nothing: every branch of its tree is looked at, and everything that can be put there is."""
    _desk = window.desk
    for _key in list(_desk.files):
        _desk._gone(_key)
    assert not window.settings.scene.strip() and not window.scene.text.strip()
    _nodes = [(_n.name, _n.branch.words, _n.first, _n.branch.once) for _n in window.model.nodes]
    for _name, *_ in _nodes:
        window.event("node", _name, 0)
    for _name, _words, _first, _once in _nodes:
        for _word in [f"{_words[0]}@{_first}"] if _first is not None else () if _once else _words:
            if _word in ("place", "drawing"):               # asks for a file
                continue
            window.write("\n")
            window.event("add", _word, 0)
            if not window.settings.scene.strip():       # it goes by something that has to be there first, and says so
                continue
            assert window.scene.sizes and not window._wrong, (_word, window._wrong)
    window.write("\n")
