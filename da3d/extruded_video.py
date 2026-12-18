"""Offline rendering for depth-extruded videos."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import imageio
import numpy as np
import open3d as o3d

from da3d.estimators import DepthPrediction
from da3d.video import encoder_safe_size
from da3d.viewing.mesh import DepthMeshViewer


class DepthEstimator(Protocol):
    def infer_depth(self, image: np.ndarray) -> DepthPrediction:
        """Infer depth for one RGB frame."""


@dataclass(frozen=True)
class ExtrudedVideoResult:
    output_path: Path
    frames: int
    fps: float
    width: int
    height: int


def render_extruded_video(
    input_path: str | Path,
    output_path: str | Path,
    estimator: DepthEstimator,
    *,
    max_res: int = 720,
    subsample: int = 3,
    depth_scale: float = 0.65,
    orbit_degrees: float = 18.0,
    tilt_degrees: float = 4.0,
    zoom: float = 0.34,
    background_color: tuple[float, float, float] = (0.03, 0.03, 0.03),
) -> ExtrudedVideoResult:
    """Render a color video as an orbiting depth-displaced triangle mesh."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    capture = cv2.VideoCapture(str(input_path))
    if not capture.isOpened():
        raise ValueError(f"Could not open video: {input_path}")

    source_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = capture.get(cv2.CAP_PROP_FPS) or 24.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    scale = min(1.0, max_res / max(source_width, source_height))
    width, height = encoder_safe_size(
        round(source_width * scale),
        round(source_height * scale),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    mesh_builder = DepthMeshViewer(
        depth_scale=depth_scale,
        depth_min_percentile=1,
        depth_max_percentile=99,
        display_mode="mesh",
    )
    visualizer = o3d.visualization.Visualizer()
    if not visualizer.create_window(visible=False, width=width, height=height):
        capture.release()
        raise RuntimeError("Open3D could not create the extrusion render window")

    render_option = visualizer.get_render_option()
    render_option.background_color = np.asarray(background_color)
    render_option.mesh_show_back_face = True
    render_option.light_on = True

    writer = imageio.get_writer(
        str(output_path),
        fps=fps,
        codec="libx264",
        macro_block_size=1,
        ffmpeg_params=["-crf", "18", "-pix_fmt", "yuv420p"],
    )
    geometry = None
    rendered_frames = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if frame_rgb.shape[1::-1] != (width, height):
                frame_rgb = cv2.resize(
                    frame_rgb,
                    (width, height),
                    interpolation=cv2.INTER_AREA,
                )

            prediction = estimator.infer_depth(frame_rgb)
            new_geometry = mesh_builder.create_mesh_from_depth(
                frame_rgb,
                prediction,
                subsample=subsample,
                smooth_mesh=False,
                use_sor=False,
                max_depth_jump_ratio=0.04,
            )

            if geometry is None:
                geometry = new_geometry
                visualizer.add_geometry(geometry, reset_bounding_box=True)
            else:
                geometry.vertices = new_geometry.vertices
                geometry.vertex_colors = new_geometry.vertex_colors
                geometry.triangles = new_geometry.triangles
                geometry.vertex_normals = new_geometry.vertex_normals
                visualizer.update_geometry(geometry)

            phase = (
                2.0 * np.pi * rendered_frames / max(total_frames - 1, 1)
            )
            yaw = np.deg2rad(np.sin(phase) * orbit_degrees)
            pitch = np.deg2rad(np.cos(phase) * tilt_degrees)
            view_control = visualizer.get_view_control()
            view_control.set_front(
                [
                    float(np.sin(yaw)),
                    float(np.sin(pitch)),
                    float(-np.cos(yaw)),
                ]
            )
            view_control.set_lookat(geometry.get_center())
            view_control.set_up([0.0, 1.0, 0.0])
            view_control.set_zoom(zoom)

            visualizer.poll_events()
            visualizer.update_renderer()
            rendered = np.asarray(
                visualizer.capture_screen_float_buffer(do_render=True)
            )
            writer.append_data(
                np.clip(rendered * 255.0, 0, 255).astype(np.uint8)
            )
            rendered_frames += 1
            if rendered_frames % 25 == 0:
                print(f"  Rendered {rendered_frames}/{total_frames} frames")
    finally:
        capture.release()
        writer.close()
        visualizer.destroy_window()

    if rendered_frames == 0:
        raise RuntimeError(f"No frames were decoded from {input_path}")

    return ExtrudedVideoResult(
        output_path=output_path,
        frames=rendered_frames,
        fps=fps,
        width=width,
        height=height,
    )
