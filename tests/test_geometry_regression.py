import numpy as np
import open3d as o3d

from da3d.estimators import DepthPrediction, DepthSemantics
from da3d.viewing.mesh import DepthMeshViewer


def metric_plane_prediction(height=3, width=4):
    return DepthPrediction(
        depth=np.full((height, width), 2.0, dtype=np.float32),
        semantics=DepthSemantics.METRIC,
        intrinsics=np.array(
            [[100.0, 0.0, 1.5], [0.0, 100.0, 1.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        ),
    )


def test_metric_plane_has_stable_vertices_and_topology():
    image = np.zeros((3, 4, 3), dtype=np.uint8)
    image[..., 0] = 255
    viewer = DepthMeshViewer(display_mode="mesh")

    mesh = viewer.create_mesh_from_depth(
        image,
        metric_plane_prediction(),
        smooth_mesh=False,
        use_sor=False,
    )

    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    colors = np.asarray(mesh.vertex_colors)

    assert vertices.shape == (12, 3)
    assert triangles.shape == (12, 3)
    np.testing.assert_allclose(vertices[0], [-0.03, 0.02, -2.0])
    np.testing.assert_allclose(vertices[-1], [0.03, -0.02, -2.0])
    np.testing.assert_allclose(colors, np.tile([1.0, 0.0, 0.0], (12, 1)))


def test_invalid_corner_removes_only_affected_quad():
    prediction = metric_plane_prediction(height=3, width=3)
    prediction.valid_mask[0, 0] = False
    viewer = DepthMeshViewer(display_mode="mesh")

    mesh = viewer.create_mesh_from_depth(
        np.zeros((3, 3, 3), dtype=np.uint8),
        prediction,
        smooth_mesh=False,
        use_sor=False,
    )

    assert len(mesh.triangles) == 6


def test_mesh_can_reject_triangles_across_depth_discontinuities():
    image = np.full((4, 4, 3), 128, dtype=np.uint8)
    depth = np.zeros((4, 4), dtype=np.float32)
    depth[:, 2:] = 1.0
    viewer = DepthMeshViewer(display_mode="mesh")

    mesh = viewer.create_mesh_from_depth(
        image,
        DepthPrediction(depth, DepthSemantics.RELATIVE),
        smooth_mesh=False,
        max_depth_jump_ratio=0.1,
    )

    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    assert len(triangles) == 12
    assert np.all(np.ptp(vertices[triangles, 2], axis=1) == 0)


def test_headless_mesh_round_trip(tmp_path):
    viewer = DepthMeshViewer(display_mode="mesh")
    mesh = viewer.create_mesh_from_depth(
        np.zeros((3, 4, 3), dtype=np.uint8),
        metric_plane_prediction(),
        smooth_mesh=False,
        use_sor=False,
    )
    output = tmp_path / "metric-plane.ply"

    assert o3d.io.write_triangle_mesh(str(output), mesh)
    loaded = o3d.io.read_triangle_mesh(str(output))

    assert len(loaded.vertices) == 12
    assert len(loaded.triangles) == 12
