# Depth-Anything-3D Viewer

🎥 **Interactive 3D mesh visualization and real-time rendering for Video-Depth-Anything**

Transform depth maps into stunning 3D visualizations with full camera control, real-time webcam/screen capture, and 2.5D parallax effects.

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.11-3.12](https://img.shields.io/badge/python-3.11--3.12-blue.svg)](https://www.python.org/downloads/)

## Features

- 🎮 **Real-time 3D Webcam** - View yourself in true 3D mesh or point cloud with live updates
- 🖥️ **Screen Capture 3D** - Turn any screen content into interactive 3D geometry
- 📊 **Static 3D Viewing** - Load and explore depth maps from any angle
- 🎨 **2.5D Parallax Effects** - Create cinematic depth effects for videos
- 🎬 **Immersive Projection** - Multi-projector calibration and shows for installations
- 🔷 **Mesh & Point Cloud Modes** - Choose between triangle mesh or point cloud visualization
- 📏 **Metric Depth Support** - True 3D reconstruction with camera intrinsics
- ⚡ **Performance Optimized** - GPU-accelerated with adjustable quality settings (CUDA, MPS)
- 🎯 **Depth Range Control** - Automatically reduce extreme values for better visualization
- 🧹 **Statistical Outlier Removal** - Clean noisy depth maps for smoother meshes
- 📸 **High-Quality Capture** - Press X to capture frames with Depth-Anything-3 (DA3)
- 💡 **Lithophanes** - Print a 3D photo as a relief that lights up in colour ([guide](docs/guides/browser_ui.md#print-a-lithophane))
- 🎚️ **GUI Controls** - Real-time parameter adjustment (experimental)

## Quick Start

### Installation

**Recommended: Using uv (faster, better dependency management)**

```bash
# Clone the repository
git clone https://github.com/ricklon/depth-anything-3d-viewer
cd depth-anything-3d-viewer

# Install dependencies, clone Video-Depth-Anything, download the small checkpoint,
# install screen capture support, and run the status check.
uv run --python 3.12 da3d bootstrap
```

**Alternative: Using pip**

```bash
# Install with pip
pip install -e .

# Install with optional dependencies
pip install -e ".[all]"  # Screen capture + virtual cam + demo

# Clone Video-Depth-Anything into this repository.
# The upstream repo is not pip-installable, so do not run pip install -e there.
mkdir -p vendor
git clone https://github.com/DepthAnything/Video-Depth-Anything vendor/Video-Depth-Anything
```

### Download Depth Model Checkpoints

`da3d bootstrap` downloads the Small model automatically. To download models manually, place them in `checkpoints/`:

```bash
# Create checkpoints directory
mkdir -p checkpoints
cd checkpoints

# Download Small model (112MB, fastest, recommended)
curl -L -O https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/main/video_depth_anything_vits.pth

# Optional: Download other models
# Base model (388MB, balanced)
curl -L -O https://huggingface.co/depth-anything/Video-Depth-Anything-Base/resolve/main/video_depth_anything_vitb.pth

# Large model (1.3GB, best quality)
curl -L -O https://huggingface.co/depth-anything/Video-Depth-Anything-Large/resolve/main/video_depth_anything_vitl.pth

cd ..
```

### Usage

> **Note:** All commands use `uv run` to execute in the project's virtual environment automatically. This eliminates the need to manually activate the venv. If you prefer, you can activate the venv with `source .venv/bin/activate` and then run commands directly (e.g., `da3d --help` instead of `uv run da3d --help`).

**If using uv (recommended):**

```bash
# Browser UI: choose a camera, change settings live, view in 3D
uv sync --extra ui
uv run da3d ui                  # then open http://localhost:7870

# View yourself in 3D mesh (webcam)
uv run da3d webcam3d

# Use camera 1 instead of camera 0
uv run da3d webcam3d --camera-id 1

# View as point cloud instead
uv run da3d webcam3d --display-mode pointcloud

# Capture screen in 3D (interactive mesh)
uv run da3d screen3d-viewer

# Fast mode for better FPS
uv run da3d screen3d-viewer --subsample 4 --max-res 320

# View static depth map
uv run da3d view3d image.jpg depth.png

# 2.5D parallax screen capture
uv run da3d screen3d --auto-rotate

# Get help
uv run da3d --help
uv run da3d webcam3d --help
```

**If using pip:**

```bash
# Replace 'uv run da3d' with just 'da3d'
da3d webcam3d
da3d webcam3d --camera-id 1
da3d screen3d-viewer
```

## Quick Reference

| Command | Description | Common Options |
|---------|-------------|----------------|
| `uv run da3d ui` | Camera selector, live controls and 3D view in your browser ([guide](docs/guides/browser_ui.md)) | `--port 7870` |
| `uv run da3d webcam3d` | View webcam in interactive 3D mesh | `--camera-id 1` `--display-mode pointcloud` `--metric` |
| `uv run da3d screen3d-viewer` | View desktop/screen in 3D mesh | `--subsample 4 --max-res 320` (fast mode) |
| `uv run da3d view3d img.jpg depth.png` | View static depth map in 3D | `--depth-scale 0.8` `--display-mode pointcloud` |
| `uv run da3d screen3d --auto-rotate` | 2.5D parallax screen effect | `--mouse-control` `--virtual-cam` |
| `uv run da3d projector-preview` | Preview immersive projection show | `--config config.yaml --show myshow` |
| `uv run da3d projector-calibrate` | Calibrate projector surfaces | `--config config.yaml --projector proj1` |

**3D Viewer Controls (all commands):**
- **Mouse drag:** Rotate 3D view
- **Mouse wheel:** Zoom in/out
- **Shift + drag:** Pan camera
- **Q or ESC:** Exit

## Commands

### `webcam3d` - Real-time Webcam 3D

View yourself as a live-updating 3D mesh:

```bash
# Basic usage (optimized defaults, camera 0)
uv run da3d webcam3d

# Select specific camera (0, 1, 2, etc.)
uv run da3d webcam3d --camera-id 1

# Select camera with custom resolution
uv run da3d webcam3d --camera-id 1 --camera-width 1920 --camera-height 1080

# Point cloud mode (faster, different aesthetic)
uv run da3d webcam3d --display-mode pointcloud

# Fast performance mode
uv run da3d webcam3d --subsample 4 --max-res 320

# High quality mesh
uv run da3d webcam3d --subsample 2 --max-res 640 --smooth

# Custom depth range (reduce background)
uv run da3d webcam3d --depth-max-percentile 80

# Adjust depth effect strength
uv run da3d webcam3d --depth-scale 0.8
```

**Controls:**
- Mouse drag: Rotate camera 360°
- Mouse wheel: Zoom in/out
- Shift + drag: Pan camera
- **X: Capture high-quality frame with Depth-Anything-3 (DA3) - significant quality boost!**
- Q or ESC: Close window and exit

> **💡 Tip:** Press **X** during live viewing to capture the current frame and process it with the high-quality Depth-Anything-3 model. This provides much better depth quality than real-time Video-Depth-Anything, perfect for capturing still 3D scenes.
> Install this optional backend with `uv sync --python 3.12 --extra screen --extra da3`.

**How to find your camera ID:**
```bash
# Test camera 0
uv run da3d webcam3d --camera-id 0

# Test camera 1
uv run da3d webcam3d --camera-id 1

# Continue testing until you find your camera
```

### `screen3d-viewer` - Screen Capture 3D

Turn your screen/desktop into an interactive 3D scene that you can rotate and explore:

```bash
# Capture primary monitor in 3D mesh
uv run da3d screen3d-viewer

# Fast mode (better FPS for real-time viewing)
uv run da3d screen3d-viewer --subsample 4 --max-res 320

# Balanced mode (good quality and performance)
uv run da3d screen3d-viewer --subsample 3 --max-res 480

# High quality (slower but better mesh)
uv run da3d screen3d-viewer --subsample 2 --max-res 640

# Point cloud mode instead of mesh
uv run da3d screen3d-viewer --display-mode pointcloud

# Gaming mode (aggressive depth clamping for better 3D)
uv run da3d screen3d-viewer --depth-min-percentile 10 --depth-max-percentile 90

# Adjust 3D depth effect
uv run da3d screen3d-viewer --depth-scale 0.8

# Custom background color (RGB 0-1 range)
uv run da3d screen3d-viewer --background 0.2,0.2,0.3

# Experimental GUI controls (adjust parameters in real-time)
uv run da3d screen3d-viewer --gui

# For live webcam controls, use the browser UI
uv run da3d ui
```

> **🧪 Experimental:** The `--gui` flag enables a real-time parameter adjustment window. Tune depth scale, percentile ranges, and other settings on-the-fly without restarting.

**Controls:**
- Mouse drag: Rotate 3D view
- Mouse wheel: Zoom in/out
- Shift + drag: Pan camera
- **X: Capture high-quality frame with Depth-Anything-3 (DA3) - significant quality boost!**
- Q or ESC: Close window and exit

> **💡 Tip:** Press **X** during screen capture to freeze and process with the high-quality Depth-Anything-3 model for maximum detail.

**Use Cases:**
- View game footage in true 3D
- Explore photos/videos as interactive 3D scenes
- Create 3D presentations from 2D content
- Analyze depth in videos and streams

### `view3d` - Static 3D Viewing

Explore static depth maps interactively:

```bash
# Basic viewing (mesh mode)
uv run da3d view3d image.jpg depth.png

# View as point cloud
uv run da3d view3d image.jpg depth.png --display-mode pointcloud

# Adjust depth range for better visualization
uv run da3d view3d image.jpg depth.png --depth-min-percentile 5 --depth-max-percentile 95

# High quality with full resolution
uv run da3d view3d image.jpg depth.png --subsample 1 --depth-scale 0.7

# Wireframe mesh mode
uv run da3d view3d image.jpg depth.png --wireframe

# Point cloud with adjusted depth
uv run da3d view3d image.jpg depth.png --display-mode pointcloud --depth-scale 0.8
```

**Controls:**
- Same as webcam3d and screen3d-viewer
- Mouse drag to rotate, wheel to zoom, Shift+drag to pan
- Q or ESC to exit

### `screen3d` - 2.5D Parallax Effects

Real-time screen capture with cinematic parallax effects (not full 3D, but parallax projection):

```bash
# Auto-rotating parallax effect
uv run da3d screen3d --auto-rotate

# Mouse-controlled parallax
uv run da3d screen3d --mouse-control

# With virtual camera output (for OBS streaming)
uv run da3d screen3d --virtual-cam --mouse-control

# Show displacement visualization (debug mode)
uv run da3d screen3d --show-displacement --test-grid
```

**Note:** `screen3d` creates 2.5D parallax effects, while `screen3d-viewer` creates true interactive 3D meshes.

### `projector-preview` - Immersive Projection Preview

Preview multi-projector shows for immersive installations:

```bash
# Preview a configured show
uv run da3d projector-preview --config projection_config.yaml --show lobby_scene

# The config YAML defines:
# - Projector layouts and positions
# - Surface geometries and calibration
# - Show sequences and transitions
```

**Use Cases:**
- Multi-wall projection installations
- Interactive museum exhibits
- Immersive art installations
- Architectural projection mapping

### `projector-calibrate` - Projector Calibration

Calibrate projector surfaces for accurate geometric warping:

```bash
# Calibrate a specific projector
uv run da3d projector-calibrate --config projection_config.yaml --projector projector_1

# Interactive calibration process:
# 1. Click corner points on projected test pattern
# 2. System calculates homography transformation
# 3. Saves calibration to config file
```

**Configuration Example:**
```yaml
projectors:
  projector_1:
    resolution: [1920, 1080]
    position: [0, 0, 2.5]  # X, Y, Z in meters

surfaces:
  wall_left:
    corners:  # Will be filled during calibration
      - [x1, y1]
      - [x2, y2]
      - [x3, y3]
      - [x4, y4]
```

## Python API

```python
from da3d.viewing import view_depth_3d, RealTime3DViewer
from da3d.projection import DepthProjector

# Quick 3D viewing (mesh mode)
view_depth_3d("image.jpg", "depth.png", depth_scale=0.5, subsample=2)

# View as point cloud
view_depth_3d("image.jpg", "depth.png", depth_scale=0.6, display_mode='pointcloud')

# Real-time 3D from custom source (mesh mode)
viewer = RealTime3DViewer(
    depth_scale=0.5,
    subsample=3,
    depth_min_percentile=0,
    depth_max_percentile=90,
    display_mode='mesh'  # or 'pointcloud'
)
viewer.initialize(width=1280, height=720)

# Your video processing loop
for frame, depth in your_video_source():
    viewer.update_mesh(frame, depth)
    if viewer.should_close():
        break

viewer.close()

# 2.5D Parallax effects
projector = DepthProjector(width, height)
projected = projector.project_with_parallax(
    image, depth,
    rotation_x=10,
    rotation_y=5,
    scale_z=0.5
)
```

## Key Parameters

### Metric Depth Mode

**Accurate 3D reconstruction with camera intrinsics:**

Metric depth mode uses camera intrinsics (focal length, principal point) for accurate 3D reconstruction in real-world units, rather than relative depth scaling.

```bash
# Enable metric depth with default camera intrinsics
uv run da3d webcam3d --metric

# Specify custom camera intrinsics (focal lengths in pixels)
uv run da3d webcam3d --metric \
    --focal-length-x 525.0 \
    --focal-length-y 525.0 \
    --principal-point-x 320.0 \
    --principal-point-y 240.0

# High-quality metric mode (better depth, slower)
uv run da3d webcam3d --metric --high-quality
```

**Key Options:**
- `--metric` - Enable metric depth estimation
- `--focal-length-x` / `--focal-length-y` - Camera focal lengths in pixels (default: 470.4)
- `--principal-point-x` / `--principal-point-y` - Optical center (default: image center)
- `--metric-depth-scale` - Scale factor for depth values (default: 1.0)
- `--high-quality` - Use optimized settings for metric depth (slower, better quality)

**When to use metric depth:**
- Accurate measurements needed
- True-to-life 3D proportions
- Scientific/research applications
- When camera calibration data is available

**Note:** Metric depth ignores `--depth-scale` and uses camera intrinsics instead.

### Statistical Outlier Removal (SOR)

Clean noisy depth maps by removing statistical outliers:

```bash
# Enable SOR with custom parameters
uv run da3d webcam3d --sor-neighbors 20 --sor-std-ratio 2.0

# Aggressive noise removal
uv run da3d webcam3d --sor-neighbors 30 --sor-std-ratio 1.5

# Gentle cleanup (preserve more detail)
uv run da3d webcam3d --sor-neighbors 10 --sor-std-ratio 3.0
```

**Parameters:**
- `--sor-neighbors` - Number of neighbors to analyze (default: 20)
- `--sor-std-ratio` - Standard deviation ratio threshold (default: 2.0)

**Effect:**
- Lower `sor-std-ratio` = more aggressive removal
- Higher `sor-neighbors` = more accurate but slower
- Helps eliminate "floating pixels" and depth noise
- Produces smoother, cleaner meshes

### Depth Range Control

**Problem:** Raw depth maps often have extreme values that create stretched, unnatural 3D geometry.

**Solution:** Percentile clamping focuses on meaningful depth ranges:

```bash
--depth-min-percentile N  # Clamp far depth/background (0-100)
--depth-max-percentile N  # Clamp near depth/foreground (0-100)
```

**Defaults:**
- `webcam3d`: 0-100% (full range, preserves foreground)
- `screen3d-viewer`: 5-100% (reduces background noise, preserves foreground)
- `view3d`: 0-100% (full control)

**Examples:**
```bash
# More aggressive background removal
uv run da3d webcam3d --depth-min-percentile 20

# Clip foreground artifacts (if objects get too close/distorted)
uv run da3d webcam3d --depth-max-percentile 95

# Full depth range (no clamping)
uv run da3d view3d image.jpg depth.png --depth-min-percentile 0 --depth-max-percentile 100
```

### Performance Tuning

```bash
--subsample N      # Mesh resolution (2=high, 3=balanced, 4=fast)
--max-res N        # Maximum frame resolution (lower = faster)
--encoder vits     # Model size (vits=fast, vitb=balanced, vitl=best)
--smooth           # Enable mesh smoothing (slower but cleaner)
```

**Performance Tiers:**
```bash
# Maximum FPS (15-20 FPS)
uv run da3d webcam3d --subsample 4 --max-res 320

# Balanced (8-12 FPS, default)
uv run da3d webcam3d --subsample 3 --max-res 480

# High Quality (4-6 FPS)
uv run da3d webcam3d --subsample 2 --max-res 640 --smooth
```

### 3D Appearance

```bash
--depth-scale FLOAT     # Z-displacement strength (0.1-2.0, default: 0.5)
                        # 1.0 = depth spans half the image width
--display-mode MODE     # Visualization mode: 'mesh' or 'pointcloud'
--invert-depth          # Reverse depth direction
--wireframe             # Show mesh structure (mesh mode only)
--background R,G,B      # Background color (0-1 range)
```

**Depth Scale Guide:**
- `0.3` - Subtle depth effect
- `0.5` - Balanced (default)
- `0.7` - Pronounced depth
- `1.0` - Depth spans half image width
- `1.5+` - Very dramatic (may look stretched)

## Documentation

### Quick Start
- 🚀 **[Testing Quickstart](TESTING_QUICKSTART.md)** - Test each feature with available assets
- 📦 **[Models Guide](MODELS.md)** - Download and configure depth models
- 📋 **[Feature Asset Audit](FEATURE_ASSET_AUDIT.md)** - Complete asset inventory

### Detailed Guides
- 📖 [Getting Started Guide](docs/getting_started.md)
- 🎥 [Real-time 3D Viewing](docs/guides/realtime_3d.md)
- 🖼️ [Static 3D Viewing](docs/guides/static_viewing.md)
- 📺 [Screen Capture Guide](docs/guides/screen_capture.md)
- ⚙️ [Depth Tuning Guide](docs/guides/depth_tuning.md)
- 🎯 [Default Settings Explained](docs/guides/depth_defaults.md)
- 🔧 [API Reference](docs/api/viewing.md)

## Examples

See the `examples/` directory for complete Python examples:

- `01_basic_viewing.py` - Simple static depth viewing
- `02_webcam_3d.py` - Custom webcam 3D implementation
- `03_screen_3d.py` - Screen capture integration
- `04_custom_integration.py` - Integrate with your own depth estimator

## Requirements

- Python 3.11+ (3.12 recommended)
- **NVIDIA GPU with CUDA** (highly recommended for real-time performance)
- PyTorch 2.0+ with CUDA support
- Open3D 0.18+ (for 3D viewing)
- OpenCV 4.8+
- NumPy, SciPy

### GPU Acceleration (Recommended)

**GPU acceleration provides 10-20x faster performance!**

The project supports:
- **NVIDIA GPUs** (CUDA) - Windows/Linux
- **Apple Silicon** (Metal/MPS) - macOS (M1/M2/M3/M4)

The project is configured for CUDA 12.1 by default on Windows/Linux. After installation:

```bash
# Verify GPU is detected
uv run --python 3.12 python -c "import torch; print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"MPS\" if hasattr(torch.backends, \"mps\") and torch.backends.mps.is_available() else \"CPU only\"}')"
```

If you see "CPU only", follow the [GPU Setup Guide](GPU_SETUP.md) for detailed instructions.

**Quick GPU fix:**
```bash
# Remove CPU-only environment and reinstall with GPU support
rm -rf .venv
uv sync --python 3.12
```

#### macOS (Apple Silicon) - MPS Support

**Automatic MPS Fallback:** By default, operations not supported by Metal Performance Shaders (MPS) automatically fall back to CPU. This provides maximum compatibility.

```bash
# Default behavior (recommended) - automatic CPU fallback for unsupported ops
uv run da3d webcam3d

# Disable MPS fallback (errors on unsupported operations instead)
uv run da3d webcam3d --no-mps-fallback
```

**When to disable MPS fallback:**
- Debugging MPS compatibility issues
- Ensuring all operations run on GPU
- Performance profiling

**Note:** MPS fallback is automatically enabled on macOS to ensure stable operation with Apple Silicon GPUs.

### Optional Dependencies

- `mss` - Screen capture support
- `pyvirtualcam` - Virtual camera output
- `gradio` - Web demo interface

## Architecture

```
da3d/
├── viewing/           # 3D mesh viewing
│   ├── mesh.py       # Static mesh generation
│   └── realtime.py   # Real-time viewer
├── projection/        # 2.5D parallax
│   └── parallax.py   # Depth projection
├── cli/               # Command-line interface
│   ├── main.py       # Entry point
│   ├── webcam.py     # Webcam commands
│   ├── screen.py     # Screen commands
│   └── viewer.py     # Viewer commands
└── utils/             # Utilities
```

## Performance

| Configuration | FPS (RTX 3080) | Quality | Use Case |
|---------------|----------------|---------|----------|
| `--subsample 4 --max-res 320` | 15-20 | Medium | Fast preview |
| `--subsample 3 --max-res 480` | 8-12 | Good | Balanced (default) |
| `--subsample 2 --max-res 640` | 4-6 | High | Quality viewing |
| `--subsample 2 --smooth` | 2-4 | Highest | Maximum quality |

*Performance varies by GPU. CPU mode is significantly slower.*

## Troubleshooting

### Check Installation Status

Run the diagnostic tool to verify your installation:

```bash
uv run --python 3.12 da3d status
```

To repair or finish a local setup, run:

```bash
uv run --python 3.12 da3d bootstrap
```

This will check:
- Python version compatibility
- All required dependencies
- GPU/CUDA availability
- Model checkpoints
- Optional dependencies

### Errors mentioning xformers or mslk

xformers is not needed and breaks inference unless `mslk` is also installed. Remove it:
```bash
uv pip uninstall xformers
```

### 3D viewer window not appearing

The Open3D window should open automatically with the title "Real-Time 3D Depth Viewer" or "3D Depth Viewer":
- Check your taskbar for a new window
- Try Alt+Tab to switch between windows
- The window might be behind other windows
- On some systems, it may take a few seconds to appear

### Camera not found (webcam3d)

Test different camera IDs:
```bash
# Try camera 0
uv run da3d webcam3d --camera-id 0

# Try camera 1
uv run da3d webcam3d --camera-id 1

# Continue testing with 2, 3, etc.
```

### Face/body cut off in webcam mode

The default 0-90% depth range should prevent this. If still cut off:
```bash
uv run da3d webcam3d --depth-max-percentile 95
```

### Too much background noise

```bash
uv run da3d webcam3d --depth-max-percentile 80
```

### Mesh looks too flat

```bash
uv run da3d view3d image.jpg depth.png --depth-scale 0.8
```

### Depth looks too extreme/stretched

```bash
uv run da3d view3d image.jpg depth.png --depth-scale 0.3
```

### Performance issues (low FPS)

```bash
uv run da3d webcam3d --subsample 4 --max-res 320
uv run da3d screen3d-viewer --subsample 4 --max-res 320
```

### Model checkpoints not found

Ensure checkpoints are in `./checkpoints/` or specify path:
```bash
uv run da3d webcam3d --checkpoints-dir /path/to/checkpoints
```

Download checkpoints if missing:
```bash
cd checkpoints
curl -L -O https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/main/video_depth_anything_vits.pth
cd ..
```

## Credits

Built on top of:
- [Video-Depth-Anything](https://github.com/DepthAnything/Video-Depth-Anything) - Depth estimation model
- [Open3D](https://github.com/isl-org/Open3D) - 3D visualization
- [Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) - Foundation model

## License

Apache-2.0 License - see [LICENSE](LICENSE) file for details.

Video-Depth-Anything-Small is Apache-2.0 licensed.
Video-Depth-Anything-Base/Large are CC-BY-NC-4.0 licensed (non-commercial use).

## Citation

If you use this in your research, please cite:

```bibtex
@article{VideoDepthAnything,
  title={Video Depth Anything: Consistent Video Depth Estimation},
  author={...},
  journal={...},
  year={2025}
}
```

## Contributing

Contributions welcome! Please feel free to submit a Pull Request.

## Support

- 📝 [Issues](https://github.com/ricklon/depth-anything-3d-viewer/issues)
- 💬 [Discussions](https://github.com/ricklon/depth-anything-3d-viewer/discussions)
