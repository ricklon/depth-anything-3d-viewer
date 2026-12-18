# Browser UI

Choose a camera, change settings and view live depth in your browser.

```bash
uv sync --extra ui        # once; add --extra screen / --extra da3 if you use them
uv run da3d ui
```

Open <http://localhost:7870>, choose a source and press **Start**. The first time, your
browser asks for permission to use the camera.

On WSL, open the page in your normal **Windows** browser. It uses Windows cameras directly, so
`usbipd` is not needed. A camera attached to WSL is hidden from Windows; return it with
`usbipd detach --busid <id>`.

## Sources

| Source | Use it for |
|---|---|
| Cameras | Any camera your browser can see, listed by name |
| Test pattern | Checking everything works without a camera |
| Open image or video… | Repeatable tests with the same footage |

`http://localhost:7870/?source=C920&autostart=1` opens the first camera whose name contains
"C920" and starts it. `source=pattern` also works.

## Settings

| Setting | Effect |
|---|---|
| View | 3D mesh, points, the camera picture, or flat depth |
| Model quality | Faster or more detailed depth |
| Depth strength | How far near objects stand out (relative depth only) |
| 3D detail | Density of the 3D surface |
| Trim stretched edges | Hides the surface stretched between near and far objects. Browser only |
| Metric depth | Estimated distance in metres; needs the metric model (see `MODELS.md`) |
| Focal length | Your camera's focal length in pixels at the shown frame size |

Drag to rotate, scroll to zoom, right-drag to pan. The bar at the bottom shows the closest
terminal command. Check its `--camera-id`: terminal commands number cameras themselves.

## Measuring

Press **Measure**. This opens the camera picture and turns on metric depth.

- **Click** for the distance at that spot (the median of a 5×5 pixel patch).
- **Drag a box** around an object for its distance, width and height.

Each reading joins the list with its **Recorded** value and the value there **Now**. Rename it,
delete it, or download the list as CSV. A reading marks a fixed place in the picture; it does not
follow an object that moves. To measure a still picture, press **Stop** first.

### Calibrate first

Uncalibrated metric depth is an estimate and can be wrong by several times. For each camera:

1. Put a flat object of known width near the middle of the picture, facing the camera.
2. Drag a box tightly around it and press **Calibrate** on that row.
3. Enter its real distance and width in centimetres, then press **Apply**.

This corrects every reading from that camera and is remembered in this browser. One calibration
works best near the distance where it was made, and error can change as the scene changes. Do not
rely on it where accuracy matters for safety or fit.

Distance is measured straight out from the camera, not along a slant to the edges of the picture.
A box's size assumes the object faces the camera, and its distance comes from the middle of the box.
Without metric depth, readings only compare near and far within one frame.

## Privacy

The server only accepts connections from this computer and rejects requests from other websites.
Frames go from your browser to the model and are not saved. **Save snapshot** downloads a picture
through your browser. Measurements stay in the browser tab until you close it. The page loads nothing from the internet.

## Limits

- One page can use the model at a time; a newer tab takes over.
- Recording, two cameras at once, parallax and screen capture are only in the terminal commands.
- Snapshots do not include measurement marks.

## Testing

```bash
uv run pytest tests/test_web_server.py            # server, no browser needed
uv run playwright install chromium                # once
uv run pytest -m browser                          # the real page, with a fake model and camera
```
