"""The sessions' KV caches: one cache a session, the ones used most recently kept on the device, the rest written
to disk (and, when the host is given room, held in host memory between the two).

A session's cache is the model's own cache object, the one its forward makes and takes back (for a transformers
model, the Cache its config describes: which layers slide, their window, their heads). Nothing here reads its
structure: what moves is every tensor the object holds (its layers' attributes, the items of its lists), and the
object stays as it is in memory, so a cache comes back exactly as the model left it.

The bytes on the device are the bytes of the storages the tensors hold there (a view keeps its whole storage: a
sliding layer's window cut from a longer prefill holds the prefill). A cache moved away and back is compacted to
what its tensors show.
"""
import itertools
import os
import threading
from typing import Optional

import torch

from ...system.log import Log

log = Log(name="kv")

DEVICE, HOST, DISK = "device", "host", "disk"


def _slots(cache):
    """(holder, key) of every tensor the cache object holds: attributes of its objects, items of its lists and
    dicts, at any depth among the objects of its own module."""
    module = type(cache).__module__
    out, seen = [], set()

    def walk(obj):
        if id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, dict):
            items = list(obj.items())
        elif isinstance(obj, list):
            items = list(enumerate(obj))
        elif hasattr(obj, "__dict__") and type(obj).__module__ == module:
            items = list(vars(obj).items())
        else:
            return
        for key, value in items:
            if isinstance(value, torch.Tensor):
                out.append((obj, key))
            elif isinstance(value, (list, dict)) or (hasattr(value, "__dict__")
                                                     and type(value).__module__ == module):
                walk(value)

    walk(cache)
    return out


def _get(holder, key):
    return holder[key] if isinstance(holder, (list, dict)) else getattr(holder, key)


def _set(holder, key, value):
    if isinstance(holder, (list, dict)):
        holder[key] = value
    else:
        setattr(holder, key, value)


def storage_bytes(tensors) -> int:
    """The bytes of the distinct storages the tensors hold."""
    storages = {}
    for t in tensors:
        s = t.untyped_storage()
        storages[(t.device, s.data_ptr())] = s.nbytes()
    return sum(storages.values())


class SessionKV:
    """One session's cache: the model's cache object (None before the first call), the tokens it holds (their KV
    is in the cache, in order), where its tensors are, and when it was last used."""

    def __init__(self, session_id):
        self.id = session_id
        self.cache = None
        self.tokens: list[int] = []
        self.where = DEVICE
        self.used = 0
        self.path: Optional[str] = None

    def tensors(self):
        return [] if self.cache is None else [_get(h, k) for h, k in _slots(self.cache)]

    def bytes(self) -> int:
        return storage_bytes(self.tensors())

    def reset(self):
        self.cache, self.tokens = None, []


class KVStore:
    """The sessions' caches. On `device` they take at most `budget` bytes, the most recently used kept; a session
    pushed out goes to host memory when `host_budget` holds it (0: never), where again the most recently used are
    kept within the budget and the rest written to a file in `directory`; a session comes back when used. The session in use is never pushed out (alone it may take more than the budget: then
    it is the only one there)."""

    def __init__(self, device, budget: int, directory: str, host_budget: int = 0):
        self.device = torch.device(device)
        self.budget = budget
        self.host_budget = host_budget
        self.directory = directory
        os.makedirs(directory, exist_ok=True)
        self.sessions: dict = {}
        self._clock = itertools.count(1)
        self._lock = threading.RLock()
        self.moves = {(DEVICE, HOST): 0, (DEVICE, DISK): 0, (HOST, DISK): 0, (HOST, DEVICE): 0, (DISK, DEVICE): 0}

    # ── use ──

    def use(self, session_id) -> SessionKV:
        """The session's cache, on the device (brought back if it was pushed out), marked as used now."""
        with self._lock:
            s = self.sessions.get(session_id)
            if s is None:
                s = self.sessions[session_id] = SessionKV(session_id)
            s.used = next(self._clock)
            if s.where != DEVICE:
                self._bring(s)
            return s

    def settle(self, active: Optional[SessionKV] = None):
        """After a step: push out the least recently used sessions until the device holds at most the budget
        (never `active`), then the host likewise."""
        with self._lock:
            while self.device_bytes() > self.budget:
                victims = sorted((s for s in self.sessions.values() if s.where == DEVICE and s is not active
                                  and s.cache is not None), key=lambda s: s.used)
                if not victims:
                    break
                self._push(victims[0])
            while self.host_bytes() > self.host_budget:
                victims = sorted((s for s in self.sessions.values() if s.where == HOST), key=lambda s: s.used)
                if not victims:
                    break
                self._to_disk(victims[0])

    def drop(self, session_id):
        """Forget a session (its file too)."""
        with self._lock:
            s = self.sessions.pop(session_id, None)
            if s is not None and s.path and os.path.exists(s.path):
                os.remove(s.path)

    # ── accounting ──

    def device_bytes(self) -> int:
        return storage_bytes([t for s in self.sessions.values() if s.where == DEVICE for t in s.tensors()])

    def host_bytes(self) -> int:
        return storage_bytes([t for s in self.sessions.values() if s.where == HOST for t in s.tensors()])

    def where(self) -> dict:
        return {sid: s.where for sid, s in self.sessions.items()}

    # ── moves ──

    def _push(self, s: SessionKV):
        # to host memory when it can hold the session at all: the host then keeps its most recently used ones
        # (settle writes its oldest to disk), as the device does
        if self.host_budget and s.bytes() <= self.host_budget:
            self._move(s, torch.device("cpu"), pin=self.device.type != "cpu")
            self.moves[(DEVICE, HOST)] += 1
            s.where = HOST
        else:
            self._to_disk(s)

    def _to_disk(self, s: SessionKV):
        from safetensors.torch import save_file
        slots = _slots(s.cache)
        path = os.path.join(self.directory, f"{_safe(s.id)}.safetensors")
        save_file({str(i): _get(h, k).detach().to("cpu", copy=True).contiguous() for i, (h, k) in enumerate(slots)},
                  path)
        for h, k in slots:
            t = _get(h, k)
            _set(h, k, torch.empty(t.shape, dtype=t.dtype, device="meta"))  # shape kept, no storage
        self.moves[(s.where, DISK)] += 1
        s.where, s.path = DISK, path

    def _bring(self, s: SessionKV):
        if s.where == HOST:
            self._move(s, self.device)
            self.moves[(HOST, DEVICE)] += 1
        elif s.where == DISK:
            from safetensors.torch import load_file
            loaded = load_file(s.path, device=str(self.device))
            for i, (h, k) in enumerate(_slots(s.cache)):
                _set(h, k, loaded[str(i)])
            os.remove(s.path)
            s.path = None
            self.moves[(DISK, DEVICE)] += 1
        s.where = DEVICE

    def _move(self, s: SessionKV, device, pin=False):
        for h, k in _slots(s.cache):
            t = _get(h, k).to(device, non_blocking=True)
            if pin:
                try:
                    t = t.pin_memory()
                except RuntimeError:
                    pass
            _set(h, k, t)


def kv_budget(device, reserve: int = 0) -> int:
    """The bytes the device has free now (its backend's report) less `reserve`."""
    from ..parallel.placement import device_memory
    return device_memory(device)[0] - reserve


def _safe(session_id) -> str:
    return "".join(c if c.isalnum() or c in "-_" else f"%{ord(c):x}" for c in str(session_id))
