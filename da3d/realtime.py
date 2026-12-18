"""Realtime pipeline helpers."""

from __future__ import annotations

from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Lock, Event, Thread
from typing import Protocol

import numpy as np
import torch

from da3d.estimators import DepthPrediction


class DepthEstimator(Protocol):
    def infer_depth(self, image: np.ndarray) -> DepthPrediction:
        """Infer depth for one RGB frame."""


@dataclass(frozen=True)
class InferenceResult:
    """One completed inference paired with its source frame."""

    sequence: int
    image: np.ndarray
    prediction: DepthPrediction


@dataclass(frozen=True)
class _InferenceFailure:
    error: Exception


class LatestInferenceWorker:
    """Run inference off-thread while retaining only the newest pending frame."""

    def __init__(self, estimator: DepthEstimator) -> None:
        self._estimator = estimator
        self._input: Queue[tuple[int, np.ndarray]] = Queue(maxsize=1)
        self._output: Queue[InferenceResult | _InferenceFailure] = Queue(maxsize=1)
        self._stop = Event()
        self._sequence_lock = Lock()
        self._next_sequence = 0
        self._thread = Thread(
            target=self._run,
            name="da3d-inference",
            daemon=True,
        )
        self._thread.start()

    def submit(self, image: np.ndarray) -> int:
        """Submit a frame, replacing any older frame not yet being processed."""
        if self._stop.is_set():
            raise RuntimeError("Inference worker is closed")

        with self._sequence_lock:
            sequence = self._next_sequence
            self._next_sequence += 1

        self._put_latest(self._input, (sequence, image))
        return sequence

    def get_latest(self) -> InferenceResult | None:
        """Return the newest completed result without blocking."""
        latest: InferenceResult | _InferenceFailure | None = None
        while True:
            try:
                latest = self._output.get_nowait()
            except Empty:
                break

        if isinstance(latest, _InferenceFailure):
            raise RuntimeError("Depth inference worker failed") from latest.error
        return latest

    def close(self) -> None:
        """Stop accepting work and wait for active inference to finish."""
        if self._stop.is_set():
            return
        self._stop.set()
        self._drain(self._input)
        self._thread.join()

    def __enter__(self) -> LatestInferenceWorker:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                sequence, image = self._input.get(timeout=0.05)
            except Empty:
                continue

            try:
                with torch.inference_mode():
                    prediction = self._estimator.infer_depth(image)
            except Exception as error:
                self._put_latest(self._output, _InferenceFailure(error))
                return

            if not self._stop.is_set():
                self._put_latest(
                    self._output,
                    InferenceResult(sequence, image, prediction),
                )

    @staticmethod
    def _put_latest(queue: Queue, item: object) -> None:
        while True:
            try:
                queue.put_nowait(item)
                return
            except Full:
                try:
                    queue.get_nowait()
                except Empty:
                    pass

    @staticmethod
    def _drain(queue: Queue) -> None:
        while True:
            try:
                queue.get_nowait()
            except Empty:
                return
