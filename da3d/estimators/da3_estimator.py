import cv2
import numpy as np

from .base_estimator import BaseEstimator
from .prediction import DepthPrediction, DepthSemantics

try:
    from depth_anything_3.api import DepthAnything3
except ImportError:
    DepthAnything3 = None


MODEL_REPOSITORIES = {
    'vits': 'depth-anything/DA3-SMALL',
    'vitb': 'depth-anything/DA3-BASE',
    'vitl': 'depth-anything/DA3-LARGE-1.1',
    'da3-small': 'depth-anything/DA3-SMALL',
    'da3-base': 'depth-anything/DA3-BASE',
    'da3-large': 'depth-anything/DA3-LARGE-1.1',
    'da3-large-1.1': 'depth-anything/DA3-LARGE-1.1',
    'da3mono-large': 'depth-anything/DA3MONO-LARGE',
    'da3metric-large': 'depth-anything/DA3METRIC-LARGE',
}


class DA3Estimator(BaseEstimator):
    """Depth Anything 3 adapter using its supported pretrained inference API."""

    def __init__(self, device: str = 'cuda'):
        super().__init__(device)
        self.model = None
        self.metric = False
        self.process_res = 504
        self.last_prediction = None

    def load_model(self, model_config: dict) -> None:
        if DepthAnything3 is None:
            raise ImportError(
                "Depth Anything 3 is not installed. "
                "Install it with: uv sync --python 3.12 --extra da3"
            )

        encoder = model_config.get('encoder', 'da3-small').lower()
        model_repository = model_config.get(
            'model_repository',
            MODEL_REPOSITORIES.get(encoder, model_config.get('encoder')),
        )
        if not model_repository:
            raise ValueError(f"Unsupported DA3 model: {encoder}")

        self.metric = bool(model_config.get('metric', False) or encoder.startswith('da3metric'))
        self.process_res = model_config.get('input_size', 504)
        self.model = DepthAnything3.from_pretrained(model_repository)
        self.model = self.model.to(self.device).eval()

    def infer_depth(self, image: np.ndarray) -> DepthPrediction:
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        height, width = image.shape[:2]
        self.last_prediction = self.model.inference(
            [image],
            process_res=self.process_res,
            export_format='mini_npz',
        )

        depth = self._first_map(self.last_prediction.depth, 'depth')
        confidence_value = getattr(self.last_prediction, 'conf', None)
        confidence = (
            self._first_map(confidence_value, 'confidence')
            if confidence_value is not None
            else None
        )

        if depth.shape != (height, width):
            depth = cv2.resize(depth, (width, height), interpolation=cv2.INTER_LINEAR)
        if confidence is not None and confidence.shape != (height, width):
            confidence = cv2.resize(
                confidence,
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )

        intrinsics = self._first_matrix(
            getattr(self.last_prediction, 'intrinsics', None),
            'intrinsics',
        )
        extrinsics = self._first_matrix(
            getattr(self.last_prediction, 'extrinsics', None),
            'extrinsics',
        )

        return DepthPrediction(
            depth=depth,
            semantics=DepthSemantics.METRIC if self.metric else DepthSemantics.RELATIVE,
            confidence=confidence,
            valid_mask=np.isfinite(depth) & (depth > 0),
            intrinsics=intrinsics,
            extrinsics=extrinsics,
        )

    @staticmethod
    def _first_map(value, name: str) -> np.ndarray:
        array = np.asarray(value)
        if array.ndim == 3:
            array = array[0]
        if array.ndim != 2:
            raise ValueError(f"DA3 {name} output must be a 2D map, got shape {array.shape}")
        return array

    @staticmethod
    def _first_matrix(value, name: str) -> np.ndarray | None:
        if value is None:
            return None
        array = np.asarray(value)
        if array.ndim == 3:
            array = array[0]
        if array.ndim != 2:
            raise ValueError(f"DA3 {name} output must be a matrix, got shape {array.shape}")
        return array
