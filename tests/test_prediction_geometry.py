import numpy as np

from da3d.estimators import DepthPrediction, DepthSemantics
from da3d.viewing.mesh import DepthMeshViewer


def test_relative_depth_prediction_preserves_near_to_far_order():
    prediction = DepthPrediction(
        depth=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        semantics=DepthSemantics.RELATIVE,
    )
    viewer = DepthMeshViewer(display_mode="pointcloud", depth_scale=1.0)

    point_cloud = viewer.create_mesh_from_depth(
        np.zeros((2, 2, 3), dtype=np.uint8),
        prediction,
        smooth_mesh=False,
        use_sor=False,
    )

    z = -np.asarray(point_cloud.points)[:, 2]
    np.testing.assert_allclose(z, [0.0, 1 / 3, 2 / 3, 1.0])


def test_prediction_confidence_percentile_filters_geometry():
    prediction = DepthPrediction(
        depth=np.ones((2, 2), dtype=np.float32),
        semantics=DepthSemantics.METRIC,
        confidence=np.array([[0.1, 0.2], [0.8, 0.9]], dtype=np.float32),
        intrinsics=np.array([[100.0, 0.0, 1.0], [0.0, 100.0, 1.0], [0.0, 0.0, 1.0]]),
    )
    viewer = DepthMeshViewer(display_mode="pointcloud")

    point_cloud = viewer.create_mesh_from_depth(
        np.zeros((2, 2, 3), dtype=np.uint8),
        prediction,
        smooth_mesh=False,
        use_sor=False,
        confidence_percentile=50,
    )

    assert len(point_cloud.points) == 2


def test_metric_intrinsics_scale_with_geometry_subsampling():
    prediction = DepthPrediction(
        depth=np.full((4, 4), 2.0, dtype=np.float32),
        semantics=DepthSemantics.METRIC,
        intrinsics=np.array([[100.0, 0.0, 2.0], [0.0, 100.0, 2.0], [0.0, 0.0, 1.0]]),
    )
    viewer = DepthMeshViewer(display_mode="pointcloud")

    point_cloud = viewer.create_mesh_from_depth(
        np.zeros((4, 4, 3), dtype=np.uint8),
        prediction,
        subsample=2,
        smooth_mesh=False,
        use_sor=False,
    )

    points = np.asarray(point_cloud.points)
    np.testing.assert_allclose(points[0], [-0.04, 0.04, -2.0])
