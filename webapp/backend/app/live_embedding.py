"""Transient, bounded snapshots of the final embedding optimization."""
from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from uuid import uuid4

import numpy as np


DEFAULT_TRANSITIONS = 4
MAX_TRANSITIONS = 8


def preview_epochs(n_epochs: int, transitions: int = DEFAULT_TRANSITIONS) -> tuple[int, ...]:
    """Evenly spaced full-fit checkpoints, including the last optimizer epoch.

    Round up so each checkpoint is positive; short fits have at most one per
    epoch. Zero means only the final saved (refined) map is shown.
    """
    count = min(n_epochs, transitions)
    if count <= 0:
        return ()
    return tuple((i * n_epochs + count - 1) // count for i in range(1, count + 1))


@dataclass(frozen=True)
class Frame:
    generation: str
    epoch: int
    total: int
    coordinates: np.ndarray
    sequence: int
    stage: str
    step: int
    stage_steps: int


class LiveEmbeddings:
    """Read-only previews; never overwrite the final artifact or stored settings.

    Retain a bounded queue of frames per active fit so a normal polling client
    can animate each checkpoint. Slow clients skip evicted frames instead of
    blocking the optimizer or growing memory without bound.
    """

    def __init__(self, max_frames=24, max_bytes=64 * 1024**2, retention_seconds=180):
        self._lock = Lock()
        self._runs = {}
        self._sequence = {}
        self._max_frames = max_frames
        self._max_bytes = max_bytes
        self._retention_seconds = retention_seconds
        self._completed = OrderedDict()

    def _purge(self):
        now = monotonic()
        for run_id, expires in list(self._completed.items()):
            if expires <= now:
                self._completed.pop(run_id, None)
                self._runs.pop(run_id, None)
                self._sequence.pop(run_id, None)
        # Cap the combined memory of all completed replay queues, separately
        # from the already-bounded active fits. A very large solitary final
        # frame may exceed the cap and is discarded when the fit completes.
        def retained_bytes():
            return sum(f.coordinates.nbytes for run_id in self._completed
                       for f in self._runs[run_id][1].values())
        while self._completed and (len(self._completed) > 8 or retained_bytes() > self._max_bytes):
            run_id, _ = self._completed.popitem(last=False)
            self._runs.pop(run_id, None)
            self._sequence.pop(run_id, None)

    def begin(self, run_id: str) -> str:
        generation = uuid4().hex
        with self._lock:
            self._purge()
            self._completed.pop(run_id, None)
            self._runs[run_id] = (generation, OrderedDict())
            self._sequence[run_id] = 0
        return generation

    def publish(self, run_id: str, generation: str, epoch: int, total: int, coordinates: np.ndarray,
                *, stage: str = "optimization", step: int = 1, stage_steps: int = 1):
        xy = np.asarray(coordinates, dtype=np.float32)
        with self._lock:
            self._purge()
            existing = self._runs.get(run_id)
            if not existing or existing[0] != generation or run_id in self._completed:
                return
            frames = existing[1]
            last = next(reversed(frames.values())) if frames else None
            if last and (last.stage == stage and epoch <= last.epoch or
                         last.stage == "refinement" and stage == "optimization"):
                return
            # The caller has already copied the optimizer coordinates; another
            # copy here is only needed to isolate from external publishers.
            xy = xy.copy()
            xy.setflags(write=False)
            self._sequence[run_id] += 1
            sequence = self._sequence[run_id]
            frames[sequence] = Frame(generation, epoch, total, xy, sequence, stage, step, stage_steps)
            while len(frames) > 1 and (len(frames) > self._max_frames or
                                        sum(f.coordinates.nbytes for f in frames.values()) > self._max_bytes):
                frames.popitem(last=False)

    def next(self, run_id: str, after: int, generation: str | None, after_sequence: int | None = None) -> Frame | None:
        with self._lock:
            self._purge()
            existing = self._runs.get(run_id)
            if not existing:
                return None
            if existing[0] != generation:
                after = 0
                if after_sequence is not None:
                    after_sequence = 0
            return next((frame for frame in existing[1].values() if
                         (frame.sequence > after_sequence if after_sequence is not None else frame.epoch > after)), None)

    def finish(self, run_id: str, generation: str, retain: bool = False):
        with self._lock:
            existing = self._runs.get(run_id)
            if existing and existing[0] == generation:
                if retain and existing[1]:
                    self._completed[run_id] = monotonic() + self._retention_seconds
                else:
                    self._completed.pop(run_id, None)
                    self._runs.pop(run_id, None)
                    self._sequence.pop(run_id, None)
            self._purge()
