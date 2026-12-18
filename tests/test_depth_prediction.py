import numpy as np
import pytest

from da3d.estimators import DepthPrediction, DepthSemantics


def test_prediction_normalizes_metadata_and_masks_nonfinite_depth():
    prediction = DepthPrediction(
        depth=np.array([[1.0, np.nan], [2.0, 3.0]]),
        semantics="metric",
        confidence=np.ones((2, 2)),
        valid_mask=np.ones((2, 2), dtype=bool),
        intrinsics=np.eye(3),
        extrinsics=np.eye(4),
    )

    assert prediction.depth.dtype == np.float32
    assert prediction.semantics is DepthSemantics.METRIC
    assert prediction.is_metric
    np.testing.assert_array_equal(
        prediction.valid_mask,
        [[True, False], [True, True]],
    )


def test_prediction_rejects_mismatched_metadata_shape():
    with pytest.raises(ValueError, match="confidence shape"):
        DepthPrediction(
            depth=np.ones((2, 2)),
            semantics=DepthSemantics.RELATIVE,
            confidence=np.ones((3, 3)),
        )


def test_prediction_supports_legacy_tuple_unpacking():
    prediction = DepthPrediction(
        depth=np.ones((2, 2)),
        semantics=DepthSemantics.INVERSE,
        confidence=np.zeros((2, 2)),
    )

    depth, confidence = prediction

    np.testing.assert_array_equal(depth, prediction.depth)
    np.testing.assert_array_equal(confidence, prediction.confidence)
