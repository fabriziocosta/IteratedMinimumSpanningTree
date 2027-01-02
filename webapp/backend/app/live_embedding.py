"""Transient, bounded snapshots of the final embedding optimization."""
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from uuid import uuid4

import numpy as np


def preview_epochs(n_epochs: int) -> tuple[int, ...]:
    """First at 20, then each 200. Shorter fits simply show their final map."""
    return ((20,) if n_epochs >= 20 else ()) + tuple(range(200, n_epochs + 1, 200))


@dataclass(frozen=True)
class Frame:
    generation: str
    epoch: int
    total: int
    coordinates: np.ndarray


class LiveEmbeddings:
    """Read-only previews; never overwrite the final artifact or stored settings.

    Retain a bounded queue of frames per active fit so a normal polling client
    can animate each checkpoint. Slow clients skip evicted frames instead of
    blocking the optimizer or growing memory without bound.
    """

    def __init__(self, max_frames=32, max_bytes=64 * 1024**2):
        self._lock = Lock()
        self._runs = {}
        self._max_frames = max_frames
        self._max_bytes = max_bytes

    def begin(self, run_id: str) -> str:
        generation = uuid4().hex
        with self._lock:
            self._runs[run_id] = (generation, OrderedDict())
        return generation

    def publish(self, run_id: str, generation: str, epoch: int, total: int, coordinates: np.ndarray):
        xy = np.asarray(coordinates, dtype=np.float32)
        with self._lock:
            existing = self._runs.get(run_id)
            if not existing or existing[0] != generation:
                return
            frames = existing[1]
            if frames and epoch <= next(reversed(frames)):
                return
            # The caller has already copied the optimizer coordinates; another
            # copy here is only needed to isolate from external publishers.
            xy = xy.copy()
            xy.setflags(write=False)
            frames[epoch] = Frame(generation, epoch, total, xy)
            while len(frames) > 1 and (len(frames) > self._max_frames or
                                        sum(f.coordinates.nbytes for f in frames.values()) > self._max_bytes):
                frames.popitem(last=False)

    def next(self, run_id: str, after: int, generation: str | None) -> Frame | None:
        with self._lock:
            existing = self._runs.get(run_id)
            if not existing:
                return None
            if existing[0] != generation:
                after = 0
            return next((frame for epoch, frame in existing[1].items() if epoch > after), None)

    def finish(self, run_id: str, generation: str):
        with self._lock:
            existing = self._runs.get(run_id)
            if existing and existing[0] == generation:
                self._runs.pop(run_id, None)
