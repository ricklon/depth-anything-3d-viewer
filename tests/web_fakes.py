"""A stand-in depth model so web tests need no GPU, checkpoint or camera."""

import cv2
import numpy as np

from da3d.estimators import DepthPrediction, DepthSemantics

INFO = {"encoder": "vits", "device": "cpu", "relative": True, "metric": True}


class FakeEstimator:
    def __init__(self, metric: bool) -> None:
        self.metric = metric
        self.input_size = None
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1

    def infer_depth(self, image: np.ndarray) -> DepthPrediction:
        """Depth rises from 1 to 3, left to right."""
        height, width = image.shape[:2]
        depth = np.tile(np.linspace(1, 3, width, dtype=np.float32), (height, 1))
        semantics = DepthSemantics.METRIC if self.metric else DepthSemantics.INVERSE
        return DepthPrediction(depth=depth, semantics=semantics)


def grid_picture(
    focal=450.0, tilt=15.0, distance=0.3, size=(480, 360), square=0.0254, move=(0, 0), marks=(),
    tops=(),
):
    """Draw a mat of squares seen by a known camera. Returns the picture and the pixel
    corners of a block 5 squares across and 3 down.

    move slides the camera, in metres. marks are points (x, y, height) in metres from the
    block's first corner; their pixels are added to the returned corners. tops are
    speckled squares (x, y, side, height) whose edges line up with the grid.
    """
    width, height = size
    count, pixels = 24, 40
    mat = np.full((count * pixels + 1,) * 2, 215, np.uint8)
    for line in range(0, count * pixels + 1, pixels):
        mat[max(0, line - 1) : line + 2] = 70
        mat[:, max(0, line - 1) : line + 2] = 70
    camera = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])
    rotation = cv2.Rodrigues(np.array([np.radians(tilt), 0, 0.05]))[0]
    middle = np.array([count / 2, count / 2, 0]) * square
    pose = np.c_[rotation[:, :2], np.array([*move, distance]) - rotation @ middle]
    homography = camera @ pose @ np.diag([square / pixels, square / pixels, 1])
    picture = cv2.warpPerspective(mat, homography, size, flags=cv2.INTER_AREA, borderValue=215)
    for index, (x, y, side, height_above) in enumerate(tops):
        speckle = np.random.default_rng(index + 1).integers(30, 230, (16, 16), np.uint8)
        speckle = cv2.resize(speckle, (320, 320), interpolation=cv2.INTER_CUBIC)
        start = rotation @ [10 * square + x, 10 * square + y, -height_above] + pose[:, 2]
        patch = camera @ np.c_[rotation[:, :2], start] @ np.diag([side / 320, side / 320, 1])
        inside = cv2.warpPerspective(np.full_like(speckle, 255), patch, size) > 127
        picture = np.where(inside, cv2.warpPerspective(speckle, patch, size), picture)
    noise = np.random.default_rng(0).normal(0, 3, picture.shape)
    picture = np.clip(cv2.GaussianBlur(picture, (3, 3), 0) + noise, 0, 255).astype(np.uint8)
    block = np.array([[10, 10], [15, 10], [15, 13], [10, 13]], float) * pixels
    corners = cv2.perspectiveTransform(block[None], homography)[0]
    for x, y, height_above in marks:
        # Mat axes run right and down, so height is towards negative z.
        place = rotation @ [10 * square + x, 10 * square + y, -height_above] + pose[:, 2]
        seen = camera @ place
        corners = np.vstack([corners, seen[:2] / seen[2]])
    return picture, corners


def insert_height(x, y):
    """Metres above the mat of a shape like a shoe insert, 60 by 110 mm, with a raised rim."""
    from_middle = (x / 0.03) ** 2 + (y / 0.055) ** 2
    return np.where(from_middle < 1, 0.008 + 0.016 * from_middle**2, 0.0)


def seen_heights(view, truth, shape=(480, 640), highest=0.0245, step=0.0005):
    """The height of the surface that each pixel sees first, coming down from above."""
    from da3d.web.scan import _lift

    found, below = np.zeros(shape), np.full(shape, np.nan)
    for level in np.arange(highest, -step, -step):
        hit = np.isnan(below) & (truth(_lift(view, np.full(shape, level))) > max(level, 0))
        below[hit] = level
    above = below + step
    for _ in range(8):
        middle = (below + above) / 2
        under = truth(_lift(view, np.nan_to_num(middle))) > middle
        below, above = np.where(under, middle, below), np.where(under, above, middle)
    hit = ~np.isnan(below)
    found[hit] = np.maximum(below[hit], 1e-6)
    return found


def insert_pictures(apart=0.1, away=0.45, focal=660):
    """Two pictures of that shape on a mat. Returns them in colour, their cameras, the pixel
    at its middle in the first one, and a function giving its true heights at places."""
    from da3d.web.grid import measure_grid
    from da3d.web.match import View
    from da3d.web.scan import _lift, _see

    print_ = np.random.default_rng(5).integers(40, 200, (150, 150), np.uint8)
    pictures, cameras, middle = [], [], np.array([0.02, 0.035])

    def truth(place):
        return insert_height(place[..., 0] - middle[0], place[..., 1] - middle[1])

    for side, tilt in ((apart / 2, 8), (-apart / 2, 4)):
        picture, places = grid_picture(focal, tilt, away, (640, 480), move=(side, 0))
        camera = measure_grid(picture, places[:4], 5, 3, 0.0254, focal, exact=True)["camera"]
        view = View.from_dict(camera)
        heights = seen_heights(view, truth)
        place = _lift(view, heights)
        seen = ((place[..., :2] - middle + 0.075) / 0.15 * 149).astype(np.float32)
        colour = cv2.remap(print_, seen, None, cv2.INTER_CUBIC)
        colour = np.dstack([colour // 2 + 100, colour // 2, colour // 3])
        mixed = np.where(heights[..., None] > 0, colour, picture[..., None])
        pictures.append(cv2.GaussianBlur(mixed.astype(np.uint8), (3, 3), 0))
        cameras.append(camera)
    first = View.from_dict(cameras[0])
    at = _see(first, np.array([*middle, 0.008]))
    return pictures, cameras, at, truth
