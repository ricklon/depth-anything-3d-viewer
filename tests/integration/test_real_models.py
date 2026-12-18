import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from huggingface_hub.constants import HF_HUB_CACHE

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VDA_ROOT = PROJECT_ROOT / "vendor" / "Video-Depth-Anything"
if str(VDA_ROOT) not in sys.path:
    sys.path.insert(0, str(VDA_ROOT))

from da3d.estimators import DepthSemantics  # noqa: E402
from da3d.estimators.da3_estimator import DA3Estimator  # noqa: E402
from da3d.estimators.vda_estimator import VDAEstimator  # noqa: E402

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.integration,
    pytest.mark.slow,
]


@pytest.fixture(scope="module")
def cuda_device():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available to this pytest process")
    return "cuda"


@pytest.fixture(scope="module")
def test_image():
    image = cv2.imread(str(PROJECT_ROOT / "tests" / "data" / "test_image.jpg"))
    if image is None:
        pytest.skip("tests/data/test_image.jpg is unavailable")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


@pytest.fixture(scope="module")
def relative_vda(cuda_device):
    checkpoint = PROJECT_ROOT / "checkpoints" / "video_depth_anything_vits.pth"
    if not checkpoint.exists():
        pytest.skip(f"Relative VDA checkpoint is unavailable: {checkpoint}")

    estimator = VDAEstimator(device=cuda_device, streaming=True)
    estimator.load_model(
        {
            "encoder": "vits",
            "checkpoint_path": str(checkpoint),
            "metric": False,
            "input_size": 224,
        }
    )
    yield estimator
    del estimator
    torch.cuda.empty_cache()


def test_relative_vda_real_checkpoint_contract(relative_vda, test_image):
    prediction = relative_vda.infer_depth(test_image)

    assert prediction.semantics is DepthSemantics.INVERSE
    assert prediction.depth.shape == test_image.shape[:2]
    assert np.all(np.isfinite(prediction.depth))
    assert prediction.valid_mask.shape == prediction.depth.shape
    assert np.any(prediction.valid_mask)
    assert prediction.confidence is None


def test_relative_vda_gpu_budget(relative_vda, test_image):
    relative_vda.infer_depth(test_image)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    relative_vda.infer_depth(test_image)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    peak_bytes = torch.cuda.max_memory_allocated()

    print(
        f"VDA-S inference: {elapsed * 1000:.1f}ms, "
        f"peak allocated VRAM: {peak_bytes / 1024**3:.2f} GiB"
    )
    assert elapsed < 2.0, f"VDA-S inference took {elapsed:.3f}s"
    assert peak_bytes < 7.5 * 1024**3, f"VDA-S used {peak_bytes / 1024**3:.2f} GiB"


def test_relative_vda_reset_accepts_a_different_frame_size(relative_vda, test_image):
    small = cv2.resize(test_image, (320, 240))
    relative_vda.reset()
    first = relative_vda.infer_depth(small).depth
    relative_vda.infer_depth(small)

    relative_vda.reset()
    assert relative_vda.infer_depth(test_image).depth.shape == test_image.shape[:2]

    relative_vda.reset()
    np.testing.assert_allclose(relative_vda.infer_depth(small).depth, first, rtol=1e-2, atol=1e-2)


def test_metric_vda_real_checkpoint_contract(cuda_device, test_image):
    checkpoint = PROJECT_ROOT / "checkpoints" / "metric_video_depth_anything_vits.pth"
    if not checkpoint.exists():
        pytest.skip(f"Metric VDA checkpoint is unavailable: {checkpoint}")

    estimator = VDAEstimator(device=cuda_device, streaming=True)
    estimator.load_model(
        {
            "encoder": "vits",
            "checkpoint_path": str(checkpoint),
            "metric": True,
            "input_size": 224,
        }
    )
    prediction = estimator.infer_depth(test_image)

    assert prediction.semantics is DepthSemantics.METRIC
    assert prediction.depth.shape == test_image.shape[:2]
    assert np.all(prediction.depth[prediction.valid_mask] > 0)


def test_da3_small_cached_model_contract(cuda_device, test_image):
    cache_dir = Path(HF_HUB_CACHE) / "models--depth-anything--DA3-SMALL"
    if not cache_dir.exists():
        pytest.skip(
            "DA3-Small is not cached; run `hf download depth-anything/DA3-SMALL`"
        )

    estimator = DA3Estimator(device=cuda_device)
    estimator.load_model(
        {
            "encoder": "da3-small",
            "metric": False,
            "input_size": 224,
        }
    )
    prediction = estimator.infer_depth(test_image)

    assert prediction.semantics is DepthSemantics.RELATIVE
    assert prediction.depth.shape == test_image.shape[:2]
    assert prediction.confidence is not None
    assert prediction.intrinsics is not None
    assert prediction.extrinsics is not None
    assert np.any(prediction.valid_mask)
