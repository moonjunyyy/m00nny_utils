"""The parts of a script. "# %% posts" begins one, "# %% [off] posts" one that is left out for now; before the first is a part without a name.

A part can become a file of its own (apart): what it takes from the rest of the script are the arguments of a function there, and what the rest
takes from it is what the function gives back.
"""
import ast
import builtins
import re
from typing import NamedTuple

HEAD = re.compile(r"^#\s?%%\s*(\[off\])?\s*(.*?)\s*$")


class Part(NamedTuple):
    title: str
    line: int                                   # of its head, from 0
    end: int                                    # the line after its last
    on: bool


def parts(text):
    """Those that have a head, in their order."""
    _lines = text.splitlines()
    _heads = [(_i, _m) for _i, _l in enumerate(_lines) if (_m := HEAD.match(_l))]
    return [Part(_m[2], _i, _heads[_k + 1][0] if _k + 1 < len(_heads) else len(_lines), not _m[1]) for _k, (_i, _m) in enumerate(_heads)]


def living(text):
    """The text without the parts that are off; every line keeps its number."""
    _off = [_p for _p in parts(text) if not _p.on]
    if not _off:
        return text
    _lines = text.splitlines()
    for _p in _off:
        _lines[_p.line + 1:_p.end] = [""] * (_p.end - _p.line - 1)
    return "\n".join(_lines) + "\n"


def switched(text, which, on):
    _lines, _p = text.split("\n"), parts(text)[which]
    _lines[_p.line] = f"# %% {'' if on else '[off] '}{_p.title}".rstrip()
    return "\n".join(_lines)


def _names(tree):
    """(what it takes that it does not make before, what it makes), at the level of the script."""
    _made, _taken = [], []

    class Look(ast.NodeVisitor):
        def __init__(self):
            self.inner = [set()]

        def visit_Name(self, node):
            if isinstance(node.ctx, ast.Load):
                if node.id not in _made and not any(node.id in _i for _i in self.inner) and node.id not in _taken:
                    _taken.append(node.id)
            elif len(self.inner) > 1:
                self.inner[-1].add(node.id)
            elif node.id not in _made:
                _made.append(node.id)

        def visit_Assign(self, node):           # what is on the right is read before the left is made
            self.visit(node.value)
            for _t in node.targets:
                self.visit(_t)

        def visit_AugAssign(self, node):
            if isinstance(node.target, ast.Name):
                self.visit_Name(ast.Name(node.target.id, ast.Load()))
            self.visit(node.value)
            self.visit(node.target)

        def visit_For(self, node):
            self.visit(node.iter)
            self.visit(node.target)
            for _n in (*node.body, *node.orelse):
                self.visit(_n)

        def _function(self, node):
            _a = node.args
            for _d in (*_a.defaults, *(_k for _k in _a.kw_defaults if _k)):
                self.visit(_d)
            self.inner.append({_x.arg for _x in (*_a.posonlyargs, *_a.args, *_a.kwonlyargs, *(_v for _v in (_a.vararg, _a.kwarg) if _v))})
            for _n in node.body if isinstance(node.body, list) else [node.body]:
                self.visit(_n)
            self.inner.pop()

        def visit_FunctionDef(self, node):
            _made.append(node.name)
            self._function(node)

        def visit_Lambda(self, node):
            self._function(node)

        def _many(self, node):
            self.inner.append(set())
            for _g in node.generators:
                self.visit(_g.iter)
                self.visit(_g.target)
                for _i in _g.ifs:
                    self.visit(_i)
            for _f in ("elt", "key", "value"):
                if hasattr(node, _f):
                    self.visit(getattr(node, _f))
            self.inner.pop()
        visit_ListComp = visit_SetComp = visit_GeneratorExp = visit_DictComp = _many

        def visit_Import(self, node):
            _made.extend((_n.asname or _n.name.split(".")[0]) for _n in node.names)
        visit_ImportFrom = visit_Import

    Look().visit(tree)
    return _taken, _made


def apart(text, which, module, known=()):
    """(what stays, what the file is) of a script whose part goes into <module>.py. known: names that every script has."""
    _lines, _p = text.splitlines(), parts(text)[which]
    _body = "\n".join(_lines[_p.line + 1:_p.end]).strip("\n")
    _taken, _made = _names(ast.parse(_body))
    _taken = [_n for _n in _taken if _n not in known and not hasattr(builtins, _n)]
    _after = [_n for _n in _names(ast.parse("\n".join(_lines[_p.end:])))[0] if _n in _made]
    _head = f"# {_p.title}\n" if _p.title else ""
    if _taken:
        _in = "\n".join("    " + _l if _l.strip() else "" for _l in _body.splitlines())
        _file = f"{_head}def {module}({', '.join(_taken)}):\n{_in}\n" + (f"    return {', '.join(_after)}\n" if _after else "")
        _call = [f"from {module} import {module}", (f"{', '.join(_after)} = " if _after else "") + f"{module}({', '.join(_taken)})"]
    else:
        _file = _head + _body + "\n"
        _call = [f"from {module} import {', '.join(_after)}" if _after else f"import {module}"]
    return "\n".join([*_lines[:_p.line + 1], *_call, *([""] if _p.end < len(_lines) else []), *_lines[_p.end:]]) + "\n", _file
