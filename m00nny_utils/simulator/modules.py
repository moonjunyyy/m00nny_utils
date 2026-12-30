"""Scripts that use each other. `import posts` or `from posts import ring` in a script finds posts.py beside it, before any module of Python's, and
the words of a script (region, size, ..) are known there too. An imported script does what it says as if it stood there; only its size counts
no more than where the script itself says none.

What is open in an editor is read from there, saved or not: `opened` is asked first.
"""
import builtins
import importlib.machinery
import os
import types

from .parts import living

opened = {}                                     # path -> the text, of files that someone is writing


def text_of(path):
    """What a file reads now, or None where there is none."""
    _path = os.path.abspath(path)
    if _path in opened:
        return opened[_path]
    return text_of_disk(_path)


class Library:
    """The modules of one run of a script. names: what each of them knows from the beginning. used: the paths of those that were read."""

    def __init__(self, folder, names):
        self.folder, self.names, self.modules, self.used = os.path.abspath(folder), names, {}, []

    def builtins(self, folder=None):
        """What `__builtins__` is for a script in a folder: an import looks there first."""
        _folder = folder or self.folder

        def find(name, globals=None, locals=None, fromlist=(), level=0):
            _found = self.find(_folder, name) if level <= 1 else None
            if _found is None:
                return builtins.__import__(name, globals, locals, fromlist, level)
            return _found if fromlist or "." not in name else self.modules[self._path(_folder, name.split(".")[0])]
        return {**vars(builtins), "__import__": find}

    @staticmethod
    def _path(folder, name):
        return os.path.join(folder, *name.split("."))

    def find(self, folder, name):
        """The module of that name, run when it is first asked for; None: there is no such file."""
        _base = self._path(folder, name)
        _text = text_of(_base + ".py")
        if _text is None:
            return None
        _above = None
        for _i in range(1, name.count(".") + 1):             # the folders on the way are modules of what is in them
            _way = self._path(folder, ".".join(name.split(".")[:_i]))
            _one = self.modules.setdefault(_way, types.ModuleType(os.path.basename(_way)))
            if _above is not None:
                setattr(_above, os.path.basename(_way), _one)
            _above = _one
        if _base not in self.modules:
            self.modules[_base] = self.run(_base + ".py", _text, name)
        if _above is not None:
            setattr(_above, os.path.basename(_base), self.modules[_base])
        return self.modules[_base]

    def run(self, path, text, name="__script__", keep=None):
        _module = types.ModuleType(name)
        if keep:
            self.modules[keep] = _module
        self.modules[path[:-3]] = _module       # two that import each other find what there is so far
        self.used.append(path)
        vars(_module).update(self.names, __name__=name, __file__=path, __builtins__=self.builtins(os.path.dirname(path)))
        try:
            exec(compile(living(text), path, "exec"), vars(_module))
        except BaseException:
            self.modules.pop(path[:-3], None)
            raise
        return _module


def beside(folder):
    """The scripts of a folder, by their names; those that Python would not take as a module are left out."""
    try:
        _all = sorted(os.listdir(folder))
    except OSError:
        return []
    return [_n[:-3] for _n in _all if _n.endswith(tuple(importlib.machinery.SOURCE_SUFFIXES)) and _n[:-3].isidentifier()]


def text_of_disk(path):
    """What the file itself reads, or None."""
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except (OSError, UnicodeDecodeError):
        return None
