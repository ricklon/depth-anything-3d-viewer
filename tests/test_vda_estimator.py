import sys
from pathlib import Path

import numpy as np

VDA_ROOT = Path(__file__).resolve().parents[1] / "vendor" / "Video-Depth-Anything"
if str(VDA_ROOT) not in sys.path:
    sys.path.insert(0, str(VDA_ROOT))

from da3d.estimators import DepthSemantics  # noqa: E402
from da3d.estimators.vda_estimator import VDAEstimator  # noqa: E402


class FakeVideoModel:
    def __init__(self) -> None:
        self.call = None

    def infer_video_depth(
        self,
        frames,
        target_fps,
        *,
        input_size,
        device,
    ):
        self.call = {
            "frames": frames,
            "target_fps": target_fps,
            "input_size": input_size,
            "device": device,
        }
        height, width = frames.shape[1:3]
        return np.ones((1, height, width), dtype=np.float32), target_fps


def test_non_streaming_vda_uses_current_video_api():
    estimator = VDAEstimator(device="cpu", streaming=False)
    estimator.model = FakeVideoModel()
    estimator.input_size = 224
    estimator.target_fps = 24
    estimator.metric = False
    image = np.zeros((3, 4, 3), dtype=np.uint8)

    prediction = estimator.infer_depth(image)

    assert estimator.model.call["frames"].shape == (1, 3, 4, 3)
    assert estimator.model.call["target_fps"] == 24
    assert estimator.model.call["input_size"] == 224
    assert estimator.model.call["device"] == "cpu"
    assert prediction.depth.shape == (3, 4)
    assert prediction.semantics is DepthSemantics.INVERSE
