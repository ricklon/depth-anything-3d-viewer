from dataclasses import dataclass
from enum import Enum
from typing import Iterator

import numpy as np


class DepthSemantics(str, Enum):
    """Meaning of the values stored in a depth map."""

    INVERSE = "inverse"
    METRIC = "metric"
    RELATIVE = "relative"


@dataclass
class DepthPrediction:
    """Normalized estimator output consumed by geometry and visualization code."""

    depth: np.ndarray
    semantics: DepthSemantics
    confidence: np.ndarray | None = None
    valid_mask: np.ndarray | None = None
    intrinsics: np.ndarray | None = None
    extrinsics: np.ndarray | None = None
    normals: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.depth = np.asarray(self.depth, dtype=np.float32)
        self.semantics = DepthSemantics(self.semantics)
        if self.depth.ndim != 2:
            raise ValueError(f"Depth must be a 2D map, got shape {self.depth.shape}")

        self.confidence = self._optional_map(self.confidence, "confidence")
        self.valid_mask = self._optional_map(
            self.valid_mask,
            "valid_mask",
            dtype=bool,
        )
        self.normals = self._optional_normals(self.normals)
        self.intrinsics = self._optional_matrix(self.intrinsics, "intrinsics", {(3, 3)})
        self.extrinsics = self._optional_matrix(
            self.extrinsics,
            "extrinsics",
            {(3, 4), (4, 4)},
        )

        finite = np.isfinite(self.depth)
        self.valid_mask = finite if self.valid_mask is None else self.valid_mask & finite

    @property
    def is_metric(self) -> bool:
        return self.semantics is DepthSemantics.METRIC

    def __iter__(self) -> Iterator[np.ndarray | None]:
        """Preserve tuple unpacking for third-party callers during migration."""
        yield self.depth
        yield self.confidence

    def _optional_map(
        self,
        value: np.ndarray | None,
        name: str,
        dtype=np.float32,
    ) -> np.ndarray | None:
        if value is None:
            return None
        array = np.asarray(value, dtype=dtype)
        if array.shape != self.depth.shape:
            raise ValueError(
                f"{name} shape {array.shape} must match depth shape {self.depth.shape}"
            )
        return array

    def _optional_normals(self, value: np.ndarray | None) -> np.ndarray | None:
        if value is None:
            return None
        array = np.asarray(value, dtype=np.float32)
        expected = (*self.depth.shape, 3)
        if array.shape != expected:
            raise ValueError(f"normals shape {array.shape} must be {expected}")
        return array

    @staticmethod
    def _optional_matrix(
        value: np.ndarray | None,
        name: str,
        shapes: set[tuple[int, int]],
    ) -> np.ndarray | None:
        if value is None:
            return None
        array = np.asarray(value, dtype=np.float32)
        if array.shape not in shapes:
            expected = " or ".join(str(shape) for shape in sorted(shapes))
            raise ValueError(f"{name} shape {array.shape} must be {expected}")
        return array
