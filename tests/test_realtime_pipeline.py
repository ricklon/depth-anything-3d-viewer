import time
from threading import Event

import numpy as np
import pytest

from da3d.estimators import DepthPrediction, DepthSemantics
from da3d.realtime import LatestInferenceWorker


class BlockingEstimator:
    def __init__(self) -> None:
        self.started = Event()
        self.release = Event()
        self.calls = []

    def infer_depth(self, image: np.ndarray) -> DepthPrediction:
        value = int(image[0, 0, 0])
        self.calls.append(value)
        if len(self.calls) == 1:
            self.started.set()
            assert self.release.wait(timeout=2)
        return DepthPrediction(
            depth=np.full(image.shape[:2], value, dtype=np.float32),
            semantics=DepthSemantics.RELATIVE,
        )


def wait_for_result(
    worker: LatestInferenceWorker,
    sequence: int,
    timeout: float = 2,
):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = worker.get_latest()
        if result is not None and result.sequence == sequence:
            return result
        time.sleep(0.005)
    pytest.fail(f"Timed out waiting for inference sequence {sequence}")


def test_inference_worker_drops_stale_pending_frames():
    estimator = BlockingEstimator()
    worker = LatestInferenceWorker(estimator)

    try:
        first = worker.submit(np.full((2, 3, 3), 1, dtype=np.uint8))
        assert estimator.started.wait(timeout=1)
        worker.submit(np.full((2, 3, 3), 2, dtype=np.uint8))
        latest = worker.submit(np.full((2, 3, 3), 3, dtype=np.uint8))
        estimator.release.set()

        result = wait_for_result(worker, latest)

        assert first == 0
        assert result.image[0, 0, 0] == 3
        assert result.prediction.depth[0, 0] == 3
        assert estimator.calls == [1, 3]
    finally:
        estimator.release.set()
        worker.close()


def test_inference_worker_propagates_estimator_failure():
    class FailingEstimator:
        def infer_depth(self, image: np.ndarray) -> DepthPrediction:
            raise ValueError("invalid frame")

    worker = LatestInferenceWorker(FailingEstimator())
    try:
        worker.submit(np.zeros((2, 2, 3), dtype=np.uint8))
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                worker.get_latest()
            except RuntimeError as error:
                assert isinstance(error.__cause__, ValueError)
                assert str(error.__cause__) == "invalid frame"
                break
            time.sleep(0.005)
        else:
            pytest.fail("Inference failure was not propagated")
    finally:
        worker.close()


def test_inference_worker_close_is_idempotent():
    estimator = BlockingEstimator()
    estimator.release.set()
    worker = LatestInferenceWorker(estimator)

    worker.close()
    worker.close()

    with pytest.raises(RuntimeError, match="closed"):
        worker.submit(np.zeros((2, 2, 3), dtype=np.uint8))
