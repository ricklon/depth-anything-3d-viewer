"""A stand-in depth model so web tests need no GPU, checkpoint or camera."""

import numpy as np

from da3d.estimators import DepthPrediction, DepthSemantics

INFO = {"encoder": "vits", "device": "cpu", "relative": True, "metric": True}


class FakeEstimator:
    def __init__(self, metric: bool) -> None:
        self.metric = metric
        self.input_size = None
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def infer_depth(self, image: np.ndarray) -> DepthPrediction:
        """Depth rises from 1 to 3, left to right."""
        height, width = image.shape[:2]
        depth = np.tile(np.linspace(1, 3, width, dtype=np.float32), (height, 1))
        semantics = DepthSemantics.METRIC if self.metric else DepthSemantics.INVERSE
        return DepthPrediction(depth=depth, semantics=semantics)
