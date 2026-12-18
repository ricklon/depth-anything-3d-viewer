from types import SimpleNamespace

import numpy as np

from da3d.estimators import da3_estimator
from da3d.estimators.prediction import DepthSemantics


class FakeDA3Model:
    loaded_repository = None

    @classmethod
    def from_pretrained(cls, repository):
        cls.loaded_repository = repository
        return cls()

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        return self

    def inference(self, images, **kwargs):
        self.images = images
        self.inference_kwargs = kwargs
        return SimpleNamespace(
            depth=np.array([[[1.0, 2.0], [4.0, 0.0]]], dtype=np.float32),
            conf=np.array([[[0.9, 0.8], [0.7, 0.0]]], dtype=np.float32),
            intrinsics=np.eye(3, dtype=np.float32)[None],
        )


def test_da3_loads_pretrained_model_and_preserves_relative_depth(monkeypatch):
    monkeypatch.setattr(da3_estimator, 'DepthAnything3', FakeDA3Model)
    estimator = da3_estimator.DA3Estimator(device='cuda')
    estimator.load_model({'encoder': 'da3-small', 'metric': False, 'input_size': 504})

    prediction = estimator.infer_depth(np.zeros((2, 2, 3), dtype=np.uint8))

    assert FakeDA3Model.loaded_repository == 'depth-anything/DA3-SMALL'
    assert prediction.semantics is DepthSemantics.RELATIVE
    np.testing.assert_allclose(prediction.depth, [[1.0, 2.0], [4.0, 0.0]])
    np.testing.assert_allclose(prediction.confidence, [[0.9, 0.8], [0.7, 0.0]])
    np.testing.assert_array_equal(prediction.valid_mask, [[True, True], [True, False]])
    np.testing.assert_allclose(prediction.intrinsics, np.eye(3))
    assert estimator.last_prediction.intrinsics.shape == (1, 3, 3)
    assert estimator.model.inference_kwargs['process_res'] == 504


def test_da3_metric_depth_remains_linear(monkeypatch):
    monkeypatch.setattr(da3_estimator, 'DepthAnything3', FakeDA3Model)
    estimator = da3_estimator.DA3Estimator(device='cuda')
    estimator.load_model({'encoder': 'da3metric-large', 'metric': True})

    prediction = estimator.infer_depth(np.zeros((2, 2, 3), dtype=np.uint8))

    assert prediction.semantics is DepthSemantics.METRIC
    np.testing.assert_allclose(prediction.depth, [[1.0, 2.0], [4.0, 0.0]])
    assert FakeDA3Model.loaded_repository == 'depth-anything/DA3METRIC-LARGE'


def test_da3_missing_dependency_has_actionable_error(monkeypatch):
    monkeypatch.setattr(da3_estimator, 'DepthAnything3', None)
    estimator = da3_estimator.DA3Estimator()

    try:
        estimator.load_model({'encoder': 'da3-small'})
    except ImportError as error:
        assert '--extra da3' in str(error)
    else:
        raise AssertionError('Expected missing DA3 dependency to raise ImportError')
