import numpy as np

from da3d.estimators import DepthPrediction, DepthSemantics
from da3d.viewing.mesh import DepthMeshViewer


def make_prediction(height: int, width: int) -> DepthPrediction:
    return DepthPrediction(
        depth=np.linspace(
            0,
            1,
            num=height * width,
            dtype=np.float32,
        ).reshape(height, width),
        semantics=DepthSemantics.RELATIVE,
    )


def test_grid_topology_is_reused_for_matching_resolution():
    viewer = DepthMeshViewer(display_mode="mesh")
    image = np.zeros((6, 8, 3), dtype=np.uint8)
    prediction = make_prediction(6, 8)

    first = viewer.create_mesh_from_depth(
        image,
        prediction,
        smooth_mesh=False,
    )
    cached_topology = viewer._grid_topology_cache[(8, 6)]
    second = viewer.create_mesh_from_depth(
        image,
        prediction,
        smooth_mesh=False,
    )

    assert len(viewer._grid_topology_cache) == 1
    assert viewer._grid_topology_cache[(8, 6)] is cached_topology
    np.testing.assert_array_equal(
        np.asarray(first.triangles),
        np.asarray(second.triangles),
    )


def test_grid_topology_cache_is_keyed_by_output_resolution():
    viewer = DepthMeshViewer(display_mode="mesh")

    for height, width in ((6, 8), (4, 5)):
        viewer.create_mesh_from_depth(
            np.zeros((height, width, 3), dtype=np.uint8),
            make_prediction(height, width),
            smooth_mesh=False,
        )

    assert set(viewer._grid_topology_cache) == {(8, 6), (5, 4)}
