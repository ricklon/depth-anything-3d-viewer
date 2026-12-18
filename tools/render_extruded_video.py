#!/usr/bin/env python3
"""Render a source video as an orbiting depth-extruded mesh."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VDA_ROOT = PROJECT_ROOT / "vendor" / "Video-Depth-Anything"
for path in (PROJECT_ROOT, VDA_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from da3d.estimators.vda_estimator import VDAEstimator  # noqa: E402
from da3d.extruded_video import render_extruded_video  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--encoder", default="vits")
    parser.add_argument("--input-size", type=int, default=518)
    parser.add_argument("--max-res", type=int, default=720)
    parser.add_argument("--subsample", type=int, default=3)
    parser.add_argument("--depth-scale", type=float, default=0.65)
    parser.add_argument("--orbit-degrees", type=float, default=18.0)
    parser.add_argument("--zoom", type=float, default=0.34)
    args = parser.parse_args()

    estimator = VDAEstimator(device="cuda", streaming=True)
    estimator.load_model(
        {
            "encoder": args.encoder,
            "checkpoint_path": args.checkpoint,
            "metric": False,
            "input_size": args.input_size,
        }
    )
    result = render_extruded_video(
        args.input,
        args.output,
        estimator,
        max_res=args.max_res,
        subsample=args.subsample,
        depth_scale=args.depth_scale,
        orbit_degrees=args.orbit_degrees,
        zoom=args.zoom,
    )
    print(
        f"Rendered {result.frames} frames at {result.width}x{result.height}, "
        f"{result.fps:.2f} FPS: {result.output_path}"
    )


if __name__ == "__main__":
    main()
