import statistics
import time

import numpy as np
import pytest

from da3d.estimators import DepthPrediction, DepthSemantics
from da3d.viewing.mesh import DepthMeshViewer


@pytest.mark.slow
@pytest.mark.integration
def test_geometry_update_latency_budget():
    rng = np.random.default_rng(42)
    width, height = 640, 480
    image = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    prediction = DepthPrediction(
        depth=rng.uniform(0.5, 8.0, (height, width)).astype(np.float32),
        semantics=DepthSemantics.METRIC,
        intrinsics=np.array(
            [[470.4, 0.0, width / 2], [0.0, 470.4, height / 2], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        ),
    )
    viewer = DepthMeshViewer(
        display_mode="pointcloud",
        depth_min_percentile=1,
        depth_max_percentile=99,
    )

    def measure(use_sor: bool, iterations: int) -> float:
        timings = []
        for _ in range(iterations):
            start = time.perf_counter()
            viewer.create_mesh_from_depth(
                image,
                prediction,
                subsample=2,
                smooth_mesh=False,
                use_sor=use_sor,
                estimate_point_normals=False,
            )
            timings.append(time.perf_counter() - start)
        return statistics.median(timings)

    measure(use_sor=False, iterations=1)
    without_sor = measure(use_sor=False, iterations=5)
    with_sor = measure(use_sor=True, iterations=3)

    print(
        f"median geometry latency: {without_sor * 1000:.1f}ms without SOR, "
        f"{with_sor * 1000:.1f}ms with SOR"
    )
    assert without_sor < 0.2, f"Geometry update without SOR took {without_sor:.3f}s"
    assert with_sor < 0.5, f"Geometry update with SOR took {with_sor:.3f}s"
