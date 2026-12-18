import torch
import numpy as np

from .base_estimator import BaseEstimator
from .prediction import DepthPrediction, DepthSemantics
from video_depth_anything.video_depth import VideoDepthAnything
from video_depth_anything.video_depth_stream import VideoDepthAnything as VideoDepthAnythingStream
from da3d.config import DEFAULT_TARGET_FPS, MODEL_CONFIGS

class VDAEstimator(BaseEstimator):
    """Estimator for Video-Depth-Anything."""

    def __init__(self, device: str = "cuda", streaming: bool = False):
        super().__init__(device)
        self.model = None
        self.streaming = streaming
        self.input_size = 518
        self.target_fps = DEFAULT_TARGET_FPS
        self.metric = False

    def load_model(self, model_config: dict) -> None:
        """
        Load VDA model.
        
        Args:
            model_config: Dict containing 'encoder', 'checkpoint_path', etc.
        """
        encoder = model_config.get('encoder', 'vitl')
        checkpoint_path = model_config.get('checkpoint_path')
        metric = model_config.get('metric', True)
        self.metric = metric
        self.input_size = model_config.get('input_size', 518)
        self.target_fps = model_config.get('target_fps', DEFAULT_TARGET_FPS)

        # Get model specific configuration (features, out_channels)
        vda_config = MODEL_CONFIGS.get(encoder, {}).copy() # Copy to avoid modifying global config
        
        # Remove encoder from config if we are passing it explicitly, or just use config
        if 'encoder' in vda_config:
             del vda_config['encoder']

        if self.streaming:
            self.model = VideoDepthAnythingStream(encoder=encoder, **vda_config)
        else:
            self.model = VideoDepthAnything(encoder=encoder, metric=metric, **vda_config)

        if checkpoint_path:
            state_dict = torch.load(
                checkpoint_path,
                map_location='cpu',
                weights_only=True,
            )
            self.model.load_state_dict(state_dict, strict=True)
        
        self.model = self.model.to(self.device).eval()

    def reset(self) -> None:
        """Forget earlier frames so a new video, size or camera can start cleanly."""
        if self.streaming and self.model is not None:
            self.model.transform = None
            self.model.frame_id_list = []
            self.model.frame_cache_list = []
            self.model.id = -1

    def infer_depth(self, image: np.ndarray) -> DepthPrediction:
        """
        Infer depth using VDA.
        
        Args:
            image: Input image (RGB).
            
        Returns:
            depth: Depth map.
            confidence: None (VDA doesn't output confidence).
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # VDA expects specific preprocessing handled by its infer_video_depth_one method
        # We assume image is already RGB
        
        with torch.no_grad():
            if self.streaming:
                depth = self.model.infer_video_depth_one(
                    image, 
                    input_size=self.input_size, 
                    device=self.device
                )
            else:
                # For non-streaming, we use infer_video_depth which takes a list of frames
                # Wrap single image in list
                depths, _ = self.model.infer_video_depth(
                    np.expand_dims(image, axis=0),
                    self.target_fps,
                    input_size=self.input_size,
                    device=self.device,
                )
                depth = depths[0]
                
        return DepthPrediction(
            depth=depth,
            semantics=DepthSemantics.METRIC if self.metric else DepthSemantics.INVERSE,
            valid_mask=np.isfinite(depth) & (depth > 0),
        )
