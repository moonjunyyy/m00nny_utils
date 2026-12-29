"""The sessions' KV caches: one cache a session, the ones used most recently kept on the device, the rest written
to disk (and, when the host is given room, held in host memory between the two).

A session's cache is the model's own cache object, the one its forward makes and takes back (for a transformers
model, the Cache its config describes: which layers slide, their window, their heads). Nothing here reads its
structure: what moves is every tensor the object holds (its layers' attributes, the items of its lists), and the
object stays as it is in memory, so a cache comes back exactly as the model left it.

The bytes on the device are the bytes of the storages the tensors hold there (a view keeps its whole storage: a
sliding layer's window cut from a longer prefill holds the prefill). A cache moved away and back is compacted to
what its tensors show.

Writing to disk does not hold the engine: a session pushed out is copied to host memory (from the device on a
stream of its own, into pinned memory) and a writer thread waits for the copy and writes the file. The device
memory is free for reuse once the copy has read it; a session used again before its file is written comes back
from that host copy.

The files are .safetensors files, written and read by m00nny_utils' own C++ (m00nny_utils.safetensor: save, and
Safetensor's read), neither holding the GIL.
"""
import itertools
import os
import queue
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
        self.pending = None  # the write in flight: its host copy, until the file is written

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
        self.from_pending = 0  # sessions brought back from a host copy whose file was not written yet
        self.extra_bytes = 0   # device bytes held outside the sessions (the engine's batch)
        self._d2h = None if self.device.type == "cpu" else torch.Stream(device=self.device)
        self._writes = queue.Queue()
        self._writer = threading.Thread(target=self._write_loop, name="kv-writer", daemon=True)
        self._writer.start()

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

    def settle(self, active=None):
        """After a step: push out the least recently used sessions until the device holds at most the budget
        (never `active`: a session or a collection of them), then the host likewise."""
        keep = {id(a) for a in (active if isinstance(active, (set, list, tuple)) else (active,)) if a is not None}
        with self._lock:
            while self.device_bytes() > self.budget:
                victims = sorted((s for s in self.sessions.values() if s.where == DEVICE and id(s) not in keep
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
            if s is None:
                return
            if s.pending is not None:
                s.pending["cancelled"] = True
                s.pending = None
            if s.path and os.path.exists(s.path):
                os.remove(s.path)

    def flush(self):
        """Wait until every file asked for is written."""
        self._writes.join()

    def close(self):
        self.flush()
        self._writes.put(None)
        self._writer.join()

    # ── accounting ──

    def device_bytes(self) -> int:
        return storage_bytes([t for s in self.sessions.values() if s.where == DEVICE for t in s.tensors()]) \
            + self.extra_bytes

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
        slots = _slots(s.cache)
        path = os.path.join(self.directory, f"{_safe(s.id)}.safetensors")
        host, event = self._host_copy([_get(h, k) for h, k in slots], from_host=(s.where == HOST))
        for h, k in slots:
            t = _get(h, k)
            _set(h, k, torch.empty(t.shape, dtype=t.dtype, device="meta"))  # shape kept, no storage
        job = {"session": s, "path": path, "host": host, "event": event, "cancelled": False}
        self.moves[(s.where, DISK)] += 1
        s.where, s.path, s.pending = DISK, path, job
        self._writes.put(job)

    def _host_copy(self, tensors, from_host):
        """Host copies of the tensors, and the event after which they hold the values (None: they do now)."""
        if from_host or self._d2h is None:
            return [t.detach().contiguous() if from_host else t.detach().clone().contiguous() for t in tensors], None
        stream = self._d2h
        stream.wait_stream(torch.accelerator.current_stream(self.device))  # after what computed them
        out = []
        with stream:
            for t in tensors:
                try:
                    dst = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
                except RuntimeError:
                    dst = torch.empty(t.shape, dtype=t.dtype)
                dst.copy_(t, non_blocking=True)
                t.record_stream(stream)  # its memory is not reused before the copy has read it
                out.append(dst)
            event = torch.Event(device=self.device)
            event.record(stream)
        return out, event

    def _write(self, path, tensors):
        from ...safetensor import save  # the file is under its name only once whole
        save(path, {str(i): t for i, t in enumerate(tensors)})

    def _write_loop(self):
        while True:
            job = self._writes.get()
            if job is None:
                self._writes.task_done()
                return
            try:
                if not job["cancelled"]:
                    if job["event"] is not None:
                        job["event"].synchronize()
                    self._write(job["path"], job["host"])
                with self._lock:
                    if job["cancelled"]:
                        if os.path.exists(job["path"]) and job["session"].pending is not job \
                                and job["session"].where != DISK:
                            os.remove(job["path"])
                    elif job["session"].pending is job:
                        job["session"].pending = None  # the file holds it now: the host copy goes
            except BaseException as e:
                log.error(f"writing {job['path']}: {type(e).__name__}: {e}")
            finally:
                self._writes.task_done()

    def _bring(self, s: SessionKV):
        if s.where == HOST:
            self._move(s, self.device)
            self.moves[(HOST, DEVICE)] += 1
        elif s.where == DISK:
            job = s.pending
            if job is not None:
                # its file not written yet (or just written): back from the host copy; the write is dropped
                job["cancelled"] = True
                s.pending = None
                if job["event"] is not None:
                    job["event"].synchronize()
                tensors = [t.to(self.device, non_blocking=True) for t in job["host"]]
                if os.path.exists(s.path):
                    os.remove(s.path)
                self.from_pending += 1
            else:
                from ...safetensor import Safetensor
                file = Safetensor(s.path)
                tensors = [file.read(str(i), device=self.device) for i in range(len(file.keys()))]
                del file
                os.remove(s.path)
            for (h, k), t in zip(_slots(s.cache), tensors):
                _set(h, k, t)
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
