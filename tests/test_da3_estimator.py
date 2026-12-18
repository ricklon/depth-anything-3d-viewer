from types import SimpleNamespace

import numpy as np
import pytest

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


def load(monkeypatch, **config):
    monkeypatch.setattr(da3_estimator, 'DepthAnything3', FakeDA3Model)
    estimator = da3_estimator.DA3Estimator(device='cuda')
    estimator.load_model(config)
    return estimator


def test_da3_metric_scales_canonical_depth_by_focal_length(monkeypatch):
    estimator = load(
        monkeypatch, encoder='da3metric-large', focal_length_x=600, focal_length_y=600
    )

    prediction = estimator.infer_depth(np.zeros((2, 2, 3), dtype=np.uint8))

    assert prediction.semantics is DepthSemantics.METRIC
    np.testing.assert_allclose(prediction.depth, [[2.0, 4.0], [8.0, 0.0]])
    assert FakeDA3Model.loaded_repository == 'depth-anything/DA3METRIC-LARGE'


def test_da3_metric_uses_focal_length_at_network_resolution(monkeypatch):
    estimator = load(
        monkeypatch, encoder='da3metric-large', focal_length_x=600, focal_length_y=600
    )

    # The fake network output is 2x2, so a 4x4 source halves the focal length to 300.
    prediction = estimator.infer_depth(np.zeros((4, 4, 3), dtype=np.uint8))

    assert prediction.depth.shape == (4, 4)
    assert prediction.depth.max() == pytest.approx(4.0)


def test_da3_intrinsics_are_returned_at_source_resolution(monkeypatch):
    estimator = load(monkeypatch, encoder='da3-small')

    prediction = estimator.infer_depth(np.zeros((4, 8, 3), dtype=np.uint8))

    np.testing.assert_allclose(prediction.intrinsics, np.diag([4.0, 2.0, 1.0]))


def test_da3_nested_output_is_already_metric(monkeypatch):
    estimator = load(
        monkeypatch, encoder='depth-anything/DA3NESTED-GIANT-LARGE-1.1', metric=True
    )

    prediction = estimator.infer_depth(np.zeros((2, 2, 3), dtype=np.uint8))

    assert prediction.semantics is DepthSemantics.METRIC
    np.testing.assert_allclose(prediction.depth, [[1.0, 2.0], [4.0, 0.0]])


@pytest.mark.parametrize('encoder', ['da3-small', 'vitl', 'da3mono-large'])
def test_da3_rejects_metric_request_for_relative_model(monkeypatch, encoder):
    with pytest.raises(ValueError, match='relative depth'):
        load(monkeypatch, encoder=encoder, metric=True)


def test_da3_metric_requires_focal_length(monkeypatch):
    with pytest.raises(ValueError, match='focal_length_x'):
        load(monkeypatch, encoder='da3metric-large')


def test_da3_missing_dependency_has_actionable_error(monkeypatch):
    monkeypatch.setattr(da3_estimator, 'DepthAnything3', None)
    estimator = da3_estimator.DA3Estimator()

    try:
        estimator.load_model({'encoder': 'da3-small'})
    except ImportError as error:
        assert '--extra da3' in str(error)
    else:
        raise AssertionError('Expected missing DA3 dependency to raise ImportError')
