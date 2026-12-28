"""Dataloader: batches of a dataset made ahead by workers — threads or processes, chosen by `backend`.

The structure is the Prefetcher's (prefetcher_th.py): the sampler's indices are dealt to `num_workers` workers in
turn (worker n takes indices[n::num_workers]); each makes its samples (dataset[index], then transform) into a
buffer of its own; a batch takes the samples from the workers in turn, so the order is the sampler's, whichever
backend makes them; _compose_batch stacks them. With `device`, a batch is copied there one batch ahead, on a
stream of its own (torch/transfer.py), from pinned memory when pin_memory.

backend 'thread': the workers are threads of this process (they share the dataset; under a free-threaded Python
they run at once). backend 'process': each worker is a process (torch.multiprocessing; start_method None: the
platform's default); the dataset and the transform are sent to it (they are pickled under 'spawn'), and the
samples come back through a queue of `buffer_len` (tensors in shared memory).
"""
import threading
from typing import Any, Callable, Dict, List, Sequence, Tuple, TypeVar

import numpy as np
import torch
from torch import Tensor

from ..torch.sampler.sampler_base import SamplerBase as Sampler

_D = TypeVar('_D')   # Data component (List, Tuple, Dict, Any)


def _list_composer(
    batch: List[Any,]
) -> List[Tensor,]:
    sample_type = type(batch[0])
    if sample_type is Tensor:
        batch = torch.stack(batch)
    elif sample_type is np.ndarray:
        batch = torch.from_numpy(np.stack(batch))
    elif sample_type in [int, float, bool]:
        batch = torch.tensor(batch)
    return batch


def _compose_batch(
    batch: List[Any,]
) -> Tuple[Tensor,] | List[Tensor,] | Dict[Any, Tensor]:
    typename = None
    typename = type(batch[0])
    if typename is None:
        raise RuntimeError(
            f"build_batch : Error occured building batch : type is {typename}"
        )
    elif typename is list or typename is tuple:
        try:
            batch = list(zip(*batch))
            batch = [_list_composer(b) for b in batch]
        except Exception as e:
            print(f"build_batch : Error occured building batch\n{e}")
    elif typename is dict:
        try:
            keys = list(batch[0].keys())
            batch = {
                k: _list_composer([sample[k] for sample in batch])
                for k in keys
            }
        except Exception as e:
            print(f"build_batch : Error occured building batch\n{e}")
    else:
        batch = torch.stack(batch)
    return batch


class _PrefetchWorker:
    """A worker thread: its samples into a buffer of `buffer_len`; get_sample gives the next, None after its
    last."""

    def __init__(
        self,
        dataset,
        transform,
        indices,
        buffer_len=16,
        daemon: bool = True
    ):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform
        self.daemon = daemon
        self.output_buffer_lock = threading.Lock()
        self.done_flag = threading.Event()
        self.output_empty_cv = threading.Condition(self.output_buffer_lock)
        self.output_full_cv = threading.Condition(self.output_buffer_lock)
        self.output_buffer = []
        self.buffer_len = buffer_len
        self.done_flag.clear()

    def get_sample(self):
        with self.output_empty_cv:
            # waited for until a sample is there or the worker is done (a wake-up alone is not a sample)
            while len(self.output_buffer) == 0 and not self.done_flag.is_set():
                self.output_empty_cv.wait()
            sample = self.output_buffer.pop(0) if self.output_buffer else None
            self.output_full_cv.notify()
        return sample

    def run(self):
        self.th = threading.Thread(
            target=self._loop,
            daemon=self.daemon
        )
        self.th.start()

    def _loop(self):
        for index in self.indices:
            if self.done_flag.is_set():
                return
            sample = self.dataset[index]
            if self.transform is not None:
                sample = self.transform(sample)
            with self.output_full_cv:
                while len(self.output_buffer) >= self.buffer_len and not self.done_flag.is_set():
                    self.output_full_cv.wait()
                if self.done_flag.is_set():
                    return
                self.output_buffer.append(sample)
                self.output_empty_cv.notify()
        self.done_flag.set()
        with self.output_empty_cv:
            self.output_empty_cv.notify()

    def close(self):
        self.done_flag.set()
        with self.output_empty_cv:
            self.output_empty_cv.notify_all()
        with self.output_full_cv:
            self.output_full_cv.notify_all()

    def __del__(self):
        self.close()


def _produce(dataset, transform, indices, queue, taken):
    # a worker process: its samples, then None; it stays until the last is taken (a tensor sent in shared memory
    # is handed over by the process that sent it)
    for index in indices:
        sample = dataset[index]
        if transform is not None:
            sample = transform(sample)
        queue.put(sample)
    queue.put(None)
    taken.wait()


class _ProcessWorker:
    """A worker process: the same as _PrefetchWorker, its buffer a queue of `buffer_len`."""

    def __init__(self, dataset, transform, indices, buffer_len=16, daemon: bool = True, context=None):
        self.context = context if context is not None else torch.multiprocessing.get_context()
        self.queue = self.context.Queue(maxsize=buffer_len)
        self.taken = self.context.Event()
        self.process = self.context.Process(target=_produce,
                                            args=(dataset, transform, list(indices), self.queue, self.taken),
                                            daemon=daemon)
        self.done = False

    def run(self):
        self.process.start()

    def get_sample(self):
        if self.done:
            return None
        sample = self.queue.get()
        if sample is None:
            self.done = True
            self.taken.set()
        return sample

    def close(self):
        self.done = True
        self.taken.set()
        self.process.join(timeout=1)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=5)
        self.queue.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


_BACKENDS = ("thread", "process")


class Dataloader:
    def __init__(
        self,
        num_workers: int,
        name: str = 'Dataloader',
        *args,
        dataset: Sequence[Any] = None,
        transform: Callable[[Any,], Tuple[Tensor, ...]] = None,
        batchsize: int = 0,
        n_iter: int = 1,
        shuffle: bool = False,
        sampler: torch.utils.data.Sampler = None,
        generator: torch.Generator = None,
        device: torch.device = None,
        pin_memory: bool = False,
        backend: str = 'thread',
        start_method: str = None,
        **kargs

    ):
        if backend not in _BACKENDS:
            raise ValueError(f"backend {backend!r}: one of {_BACKENDS}")
        self.num_workers = num_workers
        self.n_iter = 1
        self.name = name
        self.backend = backend
        self.start_method = start_method
        self.workers = []
        self.output_buffer = []
        self.batchsize = 0
        self._worker_cursor = 0
        self._none_count = 0

        self.dataset = dataset
        self.transform = transform
        self.batchsize = batchsize
        self.shuffle = shuffle
        self.sampler = sampler
        self.generator = generator

        self.device = device
        self.pin_memory = pin_memory

        self.load(
            dataset=dataset,
            transform=transform,
            batchsize=batchsize,
            n_iter=n_iter,
            shuffle=shuffle,
            sampler=sampler,
            generator=generator,
            device=device,
            pin_memory=pin_memory,
        )

    class __DataloaderIterator:
        def __init__(self, parent):
            self.parent = parent
            self._ahead = None   # the next batch, copied to the device ahead
            self._copies = None
            if parent.device is not None:
                from ..torch.transfer import Ahead
                self._copies = Ahead(parent.device)

        def __iter__(self):
            return self

        def _batch(self):
            batch = []
            if self.parent._none_count >= len(self.parent.workers):
                for w in self.parent.workers:
                    w.close()
                self.parent.workers = []
                return None
            for b in range(self.parent.batchsize):
                sample = self.parent._get_worker().get_sample()
                if sample is None:
                    self.parent._none_count += 1
                    if self.parent._none_count == len(self.parent.workers):
                        break
                else:
                    batch.append(sample)
            if len(batch) == 0:
                return None
            batch = _compose_batch(batch)
            if self.parent.pin_memory:
                from ..torch.transfer import pin
                batch = pin(batch)
            return batch

        def __next__(self):
            if self._copies is None:
                batch = self._batch()
                if batch is None:
                    raise StopIteration
                return batch
            # on the device: the batch copied while the previous one was used; the next one started now
            if self._ahead is None:
                batch = self._batch()
                self._ahead = None if batch is None else self._copies.start(batch)
            if self._ahead is None:
                raise StopIteration
            ticket = self._ahead
            following = self._batch()
            self._ahead = None if following is None else self._copies.start(following)
            return self._copies.take(ticket)

    def load(
        self,
        dataset: Sequence[Any],
        transform: Callable[[Any,], Tuple[Tensor, ...]],
        batchsize: int,
        n_iter: int = 1,
        shuffle: bool = False,
        sampler: Sampler = None,
        generator: torch.Generator = None,
        device: torch.device = None,
        pin_memory: bool = False
    ) -> None:
        self.batchsize = batchsize
        self.dataset = dataset
        self.transform = transform
        self.device = device
        self.pin_memory = pin_memory

        if sampler is None:
            if generator is None:
                generator = torch.Generator()
            self.generator = generator
            sampler = Sampler(
                dataset=dataset,
                shuffle=shuffle,
                generator=generator
            )
        else:
            assert not shuffle, 'Cannot use a custom sampler and random = True'
        self.sampler = sampler
        self.n_iter = n_iter
        self._worker_cursor = 0
        self.indices = list(self.sampler)

    def _get_worker(self):
        _worker = self.workers[self._worker_cursor]
        self._worker_cursor += 1
        self._worker_cursor %= self.num_workers
        return _worker

    def _create_workers(self):
        self._none_count = 0
        self._worker_cursor = 0
        context = None
        if self.backend == "process":
            context = torch.multiprocessing.get_context(self.start_method)
        for n in range(self.num_workers):
            buffer_len = (self.batchsize // self.num_workers + 1) * 2
            if self.backend == "thread":
                _worker = _PrefetchWorker(self.dataset, self.transform, self.indices[n::self.num_workers],
                                          buffer_len=buffer_len)
            else:
                _worker = _ProcessWorker(self.dataset, self.transform, self.indices[n::self.num_workers],
                                         buffer_len=buffer_len, context=context)
            _worker.run()
            self.workers.append(_worker)

    def _stop_workers(self):
        for _worker in self.workers:
            _worker.close()
        self.workers = []

    def __len__(self):
        return (
            len(self.sampler) // self.batchsize +
            int(len(self.sampler) % self.batchsize != 0)
        )

    def __iter__(self):
        self._stop_workers()
        self._create_workers()
        return Dataloader.__DataloaderIterator(self)

    def __del__(self):
        for worker in getattr(self, "workers", []):  # an __init__ that raised made none
            worker.close()
