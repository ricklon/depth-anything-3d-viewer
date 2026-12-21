# Changelog

All notable changes to Depth-Anything-3D will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `da3d ui`: browser interface with a camera selector, live controls and 3D view
- Browser UI: a phone layout that shows one step, one picture and one large key at a time
- Browser UI: on a phone, set up its camera from one tilted picture of the mat, drag to aim with a magnifier, and slide until picture 2 is kept automatically
- Browser UI: installs as an app on a phone, which keeps a copy of the page and fetches the 3D library only for 3D photos
- `da3d ui --log` prints what each device asks for, and problems that its page reports
- Browser UI: on a phone, 3D photo takes the place of Live view: one still picture becomes a 3D scene to turn around
- Browser UI: on a phone, a 3-second timer before each picture, and Enter or Space to take it at once
- Browser UI: save a 3D photo as a GLB file, and open it again here or in other 3D apps
- Browser UI: a printable grid sheet and wallet-size grid card, for measuring without a mat
- Browser UI: Match by hand, for touch screens without a Shift key
- Browser UI: the Coachable Robots look, with day and night modes
- `da3d ui --allow-host`: open the browser UI from your other devices through Tailscale Serve
- Browser UI: click for depth, drag a box for size, with calibration, a list and CSV export
- Browser UI: Calibrate from object, beside Calibrate from grid. It finds a bank card, a sheet of paper or the printed grid sheet by itself
- Browser UI: the printed grid is recognised without marking its corners, also the first time
- Browser UI: measure from two pictures without a mat, with a bank card or a sheet of paper beside the objects as the zero level
- Browser UI: advice in large letters while you slide to picture 2, such as when the phone is turned or the card leaves the picture
- Browser UI: a finger gets the nearest point that can be measured
- Browser UI: pinch to zoom the pictures on a phone, to place points exactly
- Browser UI: calibrate from a grid such as a cutting mat, measure height above a surface, and use inches or mm
- Browser UI: measure heights above a grid from two pictures, without the depth model
- Browser UI: use the live camera as the second picture, with heights that update as you slide it
- Browser UI: find matching points in two pictures automatically, so one click measures a height
- Browser UI: recognise the mat in new pictures, so the grid corners only need clicking once
- Browser UI: correct a camera's focal length from one height measured by hand
- Browser UI: a toolbox that enables the tools suited to the live view or to two pictures, with one results table
- Browser UI: export a scan as a height map, normal map, straightened photo, outline (SVG, DXF) and 3D model (STL)
- Browser UI: measure the straight distance between two points in a pair of pictures
- Browser UI: scan an object for a height map, by clicking it or tracing its edge, with CSV export
- Browser UI: give a plain spot the height of a measured point on the same surface
- Browser UI: two-picture measurement sessions save themselves, can be reopened later or moved as files, and compare with heights measured by hand
- Point cloud visualization mode alongside mesh mode
- `--display-mode` CLI argument to choose between 'mesh' and 'pointcloud'
- Point cloud support in all 3D viewer commands (view3d, webcam3d, screen3d-viewer)
- Proportional Z-depth scaling that matches X/Y coordinate space
- Better default depth scaling (0.5 instead of 100.0) with new scaling system

### Fixed
- Browser UI: 3D photos on phones work while the computer shows live 3D, with a model of their own
- Browser UI: on a phone, the picture 1 and 2 buttons appear only once both pictures are taken
- Browser UI: corners of a card that are touched by hand may be a little off, and rounded
- Browser UI: it is clear when a camera has been calibrated and is ready
- Browser UI: Two pictures says which picture is the live camera, keeps its video moving, and shows picture 2 on a phone when it is saved
- Browser UI: a camera calibrated from an object of known size and distance is accepted for Two pictures
- Browser UI: on a computer, Two pictures shows what the camera sees before each picture, also for a camera that is not calibrated yet
- Browser UI: a grid of many small squares in an upright picture is no longer refused as "not square cells"
- Browser UI: squares are counted about twice as fast, and more often correctly on printed grids
- Browser UI: searches for points stop when the page no longer needs them, instead of slowing the next one
- DA3METRIC depth is now scaled by focal length, so values are in metres
- `--metric` with a relative DA3 model is an error instead of mislabelled output
- Bootstrap verifies the checkpoint checksum and pins the Video-Depth-Anything commit
- Declared `tqdm`, `pyyaml` and `imageio[ffmpeg]`, missing from installs without DA3
- Metric checkpoint download links

### Changed
- Webcam commands retry for up to 10 seconds when a connected camera is busy (Linux)
- Webcam commands request MJPG on Linux, about 2.5x faster over USB/IP into WSL
- Upgraded to PyTorch 2.13, NumPy 2 and Open3D 0.20 (clears all known dependency advisories)
- Removed the `xformers` extra; DA3 installs require `uv`, which applies the dependency overrides
- **Breaking**: Default `depth_scale` changed from 100.0 to 0.5
- **Breaking**: Z-depth now scales proportionally to image dimensions
- Depth scale now represents fraction of image width (1.0 = half width)
- Updated all CLI help text to reflect new depth scaling
- Improved depth scale documentation and parameter descriptions

### Fixed
- Z-depth appearing too extreme/exaggerated in mesh visualizations
- Z coordinates not matching X/Y coordinate space scale
- Depth visualization looking unnatural in 3D space

## [0.1.0] - 2025-01-XX

### Added
- Initial release of Depth-Anything-3D viewer
- Real-time 3D webcam visualization (`webcam3d` command)
- Real-time 3D screen capture (`screen3d-viewer` command)
- Static 3D depth map viewing (`view3d` command)
- 2.5D parallax effects for screen capture (`screen3d` command)
- Percentile-based depth clamping for better visualization
- Performance tuning options (subsample, max-res)
- Virtual camera output support for OBS
- Mouse and keyboard controls for 3D viewing
- Automatic rotation and interactive controls
- Displacement visualization for debugging
- Support for Video-Depth-Anything models (vits, vitb, vitl)
- CLI interface with comprehensive options
- Python API for custom integrations
- Documentation and usage guides
- Apache-2.0 license

### Features

#### 3D Viewing
- Interactive 3D mesh generation from depth maps
- Real-time mesh updates for webcam/screen capture
- Laplacian mesh smoothing option
- Wireframe visualization mode
- Configurable background colors
- Camera controls (rotate, zoom, pan)

#### Depth Control
- Percentile-based depth clamping
- Separate min/max percentile controls
- Depth inversion option
- Adjustable depth scale

#### Performance
- GPU-accelerated inference
- Subsample options (1-4x)
- Resolution limiting
- FP16/FP32 precision modes
- Multiple model sizes (vits for speed, vitl for quality)

#### 2.5D Parallax
- Real-time parallax effects
- Auto-rotation mode
- Mouse-controlled parallax
- 3D lighting simulation
- Displacement visualization
- Virtual camera output

### Documentation
- Comprehensive README with examples
- Setup and installation guide
- Real-time 3D viewing guide
- Static viewing guide
- Screen capture guide
- Depth tuning guide
- Default settings explained
- CLI reference

### Dependencies
- PyTorch 2.0+
- Open3D 0.18+
- OpenCV 4.8+
- NumPy, SciPy, Matplotlib
- Optional: mss, pyvirtualcam, gradio

## Release Notes

### Upgrading from 0.0.x to 0.1.0

If you used custom `depth_scale` values:
- Old default: 100.0
- New default: 0.5
- **To maintain similar appearance:** Divide your old value by ~200
- Example: `--depth-scale 150` → `--depth-scale 0.75`

The new scaling is proportional to image dimensions, making depth scales more consistent across different resolutions.

### Known Issues
- Virtual camera output requires OBS Virtual Camera installed
- GPU required for real-time performance (CPU mode is very slow)
- First frame in real-time modes may be slow (model warmup)
- Mesh smoothing can significantly reduce FPS

### Future Plans
- [ ] Add test suite
- [ ] Python examples directory
- [ ] Video file 3D playback mode
- [ ] Stereo 3D / anaglyph export
- [ ] Depth map smoothing options
- [ ] Custom colormap support
- [ ] Recording/export functionality improvements
- [ ] Better error messages and validation

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development and contribution guidelines.

## License

Apache-2.0 License - see [LICENSE](LICENSE) for details.
