from abc import ABC, abstractmethod
import numpy as np

from .prediction import DepthPrediction


class BaseEstimator(ABC):
    """Abstract base class for depth estimators."""

    def __init__(self, device: str = "cuda"):
        self.device = device

    @abstractmethod
    def load_model(self, model_config: dict) -> None:
        """Load the model with the given configuration."""
        pass

    @abstractmethod
    def infer_depth(self, image: np.ndarray) -> DepthPrediction:
        """
        Infer depth from an image.
        
        Args:
            image: Input image (RGB, HxWxC).
            
        Returns:
            Structured depth prediction with explicit semantics and metadata.
        """
        pass
