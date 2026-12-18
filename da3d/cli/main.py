#!/usr/bin/env python3
"""
Main CLI entry point for Depth-Anything-3D viewer.
"""

import sys
import os


def print_help():
    """Print lightweight help without importing runtime dependencies."""
    print("""Video Depth Anything 3D - CLI

usage: da3d [-h] {bootstrap,status,screen,screen3d,video,webcam,demo,ui,view3d,webcam3d,screen3d-viewer,projector-preview,projector-calibrate} ...

Setup commands:
  bootstrap           Install local runtime dependencies and checkpoints
  status              Check installation status

Runtime commands:
  screen              Real-time depth estimation from screen capture
  screen3d            Screen capture with 2.5D parallax effect
  video               Process video file
  webcam              Real-time webcam depth estimation
  demo                Launch Gradio web demo
  ui                  Live camera controls and 3D view in your browser
  view3d              View depth map as interactive 3D mesh or point cloud
  webcam3d            Real-time 3D mesh/point cloud viewer from webcam
  screen3d-viewer     Real-time 3D mesh/point cloud viewer from screen capture
  projector-preview   Preview projection show
  projector-calibrate Calibrate projector surfaces

Examples:
  da3d bootstrap
  da3d status
  da3d ui
  da3d webcam3d
  da3d screen3d-viewer
""")

# Enable MPS fallback BEFORE importing torch
# This must happen before any PyTorch imports to take effect
# Only check the flag, don't force it yet (will be controlled by --no-mps-fallback)
if '--no-mps-fallback' not in sys.argv:
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')

# Ensure Video-Depth-Anything is in path. Prefer an in-repo vendor checkout,
# but keep supporting the historical sibling checkout layout.
parent_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
github_dir = os.path.join(parent_dir, '..')

video_depth_candidates = [
    os.path.join(parent_dir, 'vendor', 'Video-Depth-Anything'),
    os.path.join(github_dir, 'Video-Depth-Anything'),
    github_dir,
]

for candidate in video_depth_candidates:
    if os.path.exists(os.path.join(candidate, 'video_depth_anything')):
        sys.path.insert(0, candidate)
        break

def main():
    """Entry point for da3d CLI."""
    import warnings
    # Suppress xformers/torch warnings common on Windows
    warnings.filterwarnings("ignore", message=".*1Torch was not compiled with flash attention.*")
    warnings.filterwarnings("ignore", message=".*triton.*")

    if len(sys.argv) == 1 or sys.argv[1] in ('-h', '--help'):
        print_help()
        return

    # Handle 'status' command before importing dependencies
    if len(sys.argv) > 1 and sys.argv[1] == 'status':
        from da3d.cli.status import show_status
        show_status()
        return
    if len(sys.argv) > 1 and sys.argv[1] == 'bootstrap':
        from da3d.cli.bootstrap import main as bootstrap_main
        bootstrap_main(sys.argv[2:])
        return

    try:
        # Import the full runtime CLI lazily so lightweight commands like
        # `status` can run even when model/runtime dependencies are missing.
        from da3d.cli.commands import main as commands_main

        commands_main()
    except ImportError as e:
        print("=" * 70)
        print("ERROR: Could not import Video-Depth-Anything dependencies")
        print("=" * 70)
        print(f"\nDetails: {e}\n")
        print("The Depth-Anything-3D package depends on the original")
        print("Video-Depth-Anything repository being available.")
        print("\nTo fix this, clone Video-Depth-Anything into this repository:")
        print("   mkdir -p vendor")
        print("   git clone https://github.com/DepthAnything/Video-Depth-Anything vendor/Video-Depth-Anything")
        print()
        print("=" * 70)
        sys.exit(1)


if __name__ == "__main__":
    main()
