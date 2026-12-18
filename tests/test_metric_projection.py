
import numpy as np

from da3d.viewing.mesh import DepthMeshViewer


def test_metric_projection_coordinates():
    width, height = 3, 3
    focal_length = 1.0
    
    viewer = DepthMeshViewer(
        use_metric_depth=True,
        focal_length_x=focal_length,
        focal_length_y=focal_length,
        principal_point_x=1.0,
        principal_point_y=1.0,
        metric_depth_scale=1.0
    )
    
    image = np.zeros((height, width, 3), dtype=np.uint8)
    depth_input = np.array([
        [1.0, 2.0, 1.0],
        [2.0, 3.0, 2.0],
        [1.0, 2.0, 1.0]
    ], dtype=np.float32)
    
    mesh = viewer.create_mesh_from_depth(
        image, 
        depth_input, 
        subsample=1, 
        invert_depth=False,
        smooth_mesh=False,
        use_sor=False,
    )

    vertices = np.asarray(mesh.vertices)

    # Pixel (2, 1) is one pixel right of center at a linear depth of 2 m.
    np.testing.assert_allclose(vertices[5], [2.0, 0.0, -2.0])

def test_relative_raw_depth():
    print("\n--- Relative Raw Depth Test ---")
    width, height = 10, 10
    
    # Create viewer with raw depth enabled
    # Set min/max percentiles to something that would clip if enabled
    viewer = DepthMeshViewer(
        use_metric_depth=False,
        use_raw_depth=True,
        depth_min_percentile=10, # Should be ignored
        depth_max_percentile=90, # Should be ignored
        depth_scale=1.0
    )
    
    image = np.zeros((height, width, 3), dtype=np.uint8)
    
    # Create depth with outliers
    depth_input = np.linspace(0, 100, 100).reshape(10, 10).astype(np.float32)
    # Min=0, Max=100.
    # If clamped (10-90%), range would be 10-90.
    
    mesh = viewer.create_mesh_from_depth(
        image, 
        depth_input, 
        subsample=1, 
        invert_depth=False,
        smooth_mesh=False,
        use_sor=False,
    )
    
    vertices = np.asarray(mesh.vertices)
    z_values = -vertices[:, 2] # Invert back to positive depth
    
    # Raw relative mode still respects configured percentile clipping.
    np.testing.assert_allclose(z_values.min(), 0.0, atol=1e-4)
    np.testing.assert_allclose(z_values.max(), 400.0, atol=1e-3)

if __name__ == "__main__":
    test_metric_projection_coordinates()
    test_relative_raw_depth()
