"""The thread Prefetcher, now the Dataloader with backend 'thread' (dataloader.py); this name is kept for the code
that imports it."""
from .dataloader import Dataloader, _PrefetchWorker, _compose_batch, _list_composer  # noqa: F401


class Prefetcher(Dataloader):
    def __init__(self, num_workers: int, name: str = 'Prefetcher', *args, **kargs):
        kargs.setdefault("backend", "thread")
        super().__init__(num_workers, name, *args, **kargs)
