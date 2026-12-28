"""Work beside the window: only the newest request of a worker counts, an older one is dropped or its answer ignored."""
import threading

import gi
gi.require_version("Gtk", "4.0")
from gi.repository import GLib  # noqa: E402


class LatestWorker:
    """submit(work, done, failed): work(cancelled) runs in a thread, done(result) in the main loop.

    cancelled() is true once a newer request has come: long work asks it between its steps and returns early."""

    def __init__(self):
        self._condition = threading.Condition()
        self._request, self._number = None, 0
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, work, done=None, failed=None):
        with self._condition:
            self._number += 1
            self._request = (self._number, work, done, failed)
            self._condition.notify()

    def _run(self):
        while True:
            with self._condition:
                while self._request is None:
                    self._condition.wait()
                _number, _work, _done, _failed = self._request
                self._request = None
            _cancelled = lambda _n=_number: self._number != _n  # noqa: E731
            try:
                _answer, _tell = _work(_cancelled), _done
            except Exception as _error:  # the window goes on, and says what went wrong
                _answer, _tell = _error, _failed
            if _tell is not None:
                GLib.idle_add(self._deliver, _cancelled, _tell, _answer)

    @staticmethod
    def _deliver(cancelled, tell, answer):
        if not cancelled():
            tell(answer)
        return False
