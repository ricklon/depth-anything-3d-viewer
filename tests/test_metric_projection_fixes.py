
import numpy as np

from da3d.viewing.mesh import DepthMeshViewer


def test_metric_projection_coordinates_fixed():
    width, height = 3, 3
    focal_length = 100.0
    
    viewer = DepthMeshViewer(
        use_metric_depth=True,
        focal_length_x=focal_length,
        focal_length_y=focal_length,
        principal_point_x=1.0, # Center at (1,1)
        principal_point_y=1.0,
        metric_depth_scale=1.0
    )
    
    image = np.zeros((height, width, 3), dtype=np.uint8)
    # Depth input is already in meters.
    depth_input = np.full((height, width), 2.0, dtype=np.float32)
    
    mesh = viewer.create_mesh_from_depth(
        image, 
        depth_input, 
        subsample=1, 
        invert_depth=False,
        smooth_mesh=False,
        use_sor=False,
    )
    
    vertices = np.asarray(mesh.vertices)
    
    # Check Right-Middle pixel (x=2, y=1)
    # Center (cx, cy) = (1.0, 1.0)
    # dx = 2 - 1 = 1
    # dy = 1 - 1 = 0
    # Z = 2.0
    # X = dx * Z / fx = 1 * 2.0 / 100.0 = 0.02
    # Y = dy * Z / fy = 0 * 2.0 / 100.0 = 0.0
    
    # Expected vertex in Open3D (Right-Handed, Y-Up? No, Open3D usually uses:
    # Camera looks down -Z. X is right, Y is up (or down depending on convention).
    # The previous code had: [y_3d, -x_3d, -z_scaled] which was rotated.
    # We want standard pinhole: [x, -y, -z] (if y is down in image, -y is up in 3D)
    # or [x, y, -z] if we want y down.
    # Usually for 3D viewers:
    # X = Right
    # Y = Up (so image y (down) needs to be flipped)
    # Z = Back (so camera looks down -Z)
    
    # So we expect:
    # x_final = X = 0.02
    # y_final = -Y = 0.0
    # z_final = -Z = -2.0
    
    # Index for (2,1) in row-major 3x3 grid: 1*3 + 2 = 5
    np.testing.assert_allclose(vertices[5], [0.02, 0.0, -2.0])


def test_metric_invert_reverses_linear_range():
    viewer = DepthMeshViewer(
        use_metric_depth=True,
        focal_length_x=100.0,
        focal_length_y=100.0,
    )

    depth_input = np.arange(1, 10, dtype=np.float32).reshape(3, 3)
    image = np.zeros((3, 3, 3), dtype=np.uint8)

    mesh = viewer.create_mesh_from_depth(
        image,
        depth_input,
        subsample=1,
        invert_depth=True,
        smooth_mesh=False,
        use_sor=False,
    )

    vertices = np.asarray(mesh.vertices)
    np.testing.assert_allclose(-vertices[:, 2], np.arange(9, 0, -1))


def test_metric_projection_masks_invalid_depth():
    viewer = DepthMeshViewer(
        use_metric_depth=True,
        display_mode='pointcloud',
        focal_length_x=100.0,
        focal_length_y=100.0,
    )
    depth_input = np.array([[1.0, 0.0], [np.nan, 2.0]], dtype=np.float32)
    image = np.zeros((2, 2, 3), dtype=np.uint8)

    point_cloud = viewer.create_mesh_from_depth(
        image,
        depth_input,
        smooth_mesh=False,
        use_sor=False,
    )

    assert len(point_cloud.points) == 2
