"""Objects whose size is known beforehand, so that nobody has to point at their corners."""

from functools import cache
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import brentq

from da3d.web.grid import GridError, _clockwise, _fit_camera, measure_grid
from da3d.web.locate import locate_homography

SHEETS_DIR = Path(__file__).parent / "sheets"
SHEET_DOTS = 4  # Pixels per millimetre in the pictures of the printed pages.
# The pages of grid-card.pdf, cropped to their grids: name, squares across and down, their size in mm.
SHEETS = (("sheet", 8, 11, 20), ("card-1", 7, 4, 10), ("card-2", 7, 4, 10))
SHEET_MARGIN = 4  # Millimetres of page around the grid in those pictures.
SQUASH = 0.6
MIN_BLOCK = 3  # Squares each way.
EDGE = 4  # Pixels that a block keeps from the picture's edge.

MIN_TILT = 12.0  # Degrees. Four corners say less than a whole grid, so they need a clearer view.
MAX_ERROR = 0.05
MIN_SHARE = 0.03  # Of the picture, for an object.
PIXEL_NOISE = 0.4  # How well an edge is expected to be found.
MAX_MISFIT = 2.5  # Pixels, at 640 pixels wide.
FOCAL_RANGE = (0.45, 2.2)  # Times the picture's longer side: what cameras really have.


@cache
def _sheet(name: str) -> np.ndarray:
    picture = cv2.imread(str(SHEETS_DIR / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
    if picture is None:
        raise FileNotFoundError(SHEETS_DIR / f"{name}.png")
    return picture


def _visible_block(homography, columns, rows, square, shape):
    """The largest block of whole squares that is in the picture, as corners and its counts."""
    across, down = np.meshgrid(np.arange(columns + 1), np.arange(rows + 1))
    places = (np.dstack([across, down]) * square + SHEET_MARGIN) * SHEET_DOTS - 0.5
    pixels = cv2.perspectiveTransform(places.reshape(1, -1, 2).astype(float), homography)[0]
    inside = ((pixels >= EDGE) & (pixels < np.subtract(shape[1::-1], EDGE))).all(axis=1)
    pixels, inside = pixels.reshape(rows + 1, columns + 1, 2), inside.reshape(rows + 1, columns + 1)
    best = None
    for top in range(rows):
        for left in range(columns):
            for bottom in range(top + MIN_BLOCK, rows + 1):
                for right in range(left + MIN_BLOCK, columns + 1):
                    size = (bottom - top) * (right - left)
                    if best and size <= best[0]:
                        continue
                    # Lines stay straight, so a block is inside if its corners are.
                    around = ((top, left), (top, right), (bottom, right), (bottom, left))
                    if all(inside[place] for place in around):
                        best = size, np.array([pixels[place] for place in around]), right - left, bottom - top
    return best and best[1:]


def _see_sheet(name, columns, rows, square, picture) -> np.ndarray | None:
    """Return the homography from a printed page to the picture, if the page is in it."""
    page = _sheet(name)
    left = top = SHEET_MARGIN
    right, bottom = left + columns * square, top + rows * square
    corners = np.array([[left, top], [right, top], [right, bottom], [left, bottom]]) * SHEET_DOTS - 0.5
    # Seen from a low angle, letters no longer look the same, so compare with a squashed page too.
    for across, down in ((1, 1), (1, SQUASH), (SQUASH, 1)) if name == "sheet" else ((1, 1),):
        squash = np.array([[across, 0, across / 2 - 0.5], [0, down, down / 2 - 0.5], [0, 0, 1]])
        seen = page if across == down else cv2.resize(page, None, fx=across, fy=down, interpolation=cv2.INTER_AREA)
        moved = cv2.perspectiveTransform(corners[None], squash)[0]
        homography = locate_homography(seen, moved, columns, rows, picture)
        if homography is not None:
            return homography @ squash
    return None


def find_sheet(picture: np.ndarray) -> dict | None:
    """Recognise one of the app's own printed grids, and say where a block of its squares is."""
    for name, columns, rows, square in SHEETS:
        homography = _see_sheet(name, columns, rows, square, picture)
        if homography is None:
            continue
        block = _visible_block(homography, columns, rows, square, picture.shape)
        if block:
            around, across, down = block
            return {"corners": around.tolist(), "columns": across, "rows": down, "square": square / 1000}
    return None


def _sharpen_corners(gray: np.ndarray, corners: np.ndarray, reach: float) -> np.ndarray | None:
    """Fit a line to each side and return where they cross, so that rounded corners do not matter."""
    smooth = cv2.GaussianBlur(gray, (5, 5), 0).astype(np.float32)
    steps = np.arange(-reach, reach + 0.5, 0.5)
    middle = corners.mean(axis=0)
    lines = []
    for start, end in zip(corners, np.roll(corners, -1, axis=0)):
        along = end - start
        normal = np.array([-along[1], along[0]]) / np.linalg.norm(along)
        if normal @ (start - middle) < 0:
            normal = -normal
        places = start + np.linspace(0.14, 0.86, 48)[:, None] * along
        at = (places[:, None] + steps[None, :, None] * normal).astype(np.float32)
        values = cv2.remap(smooth, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        slope = np.gradient(values, axis=1)
        # The whole side goes from light to dark, or the other way, so ignore other edges.
        slope *= np.sign(np.median(slope[np.arange(len(slope)), np.abs(slope).argmax(axis=1)])) or 1
        peak = slope.argmax(axis=1).clip(1, len(steps) - 2)
        row = np.arange(len(slope))
        before, here, after = slope[row, peak - 1], slope[row, peak], slope[row, peak + 1]
        good = here > max(0.6, 0.35 * float(np.median(here)))
        if good.sum() < 16:
            return None
        curve = before - 2 * here + after
        shift = np.where(curve < -1e-6, 0.5 * (before - after) / np.where(curve < -1e-6, curve, -1), 0)
        edge = places + (steps[peak] + 0.5 * shift.clip(-1, 1))[:, None] * normal
        dx, dy, x, y = cv2.fitLine(edge[good].astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        off = np.abs((edge[good] - [x, y]) @ [-dy, dx])
        if np.median(off) > 1.5:
            return None
        lines.append(np.cross([x, y, 1], [x + dx, y + dy, 1]))
    crossings = np.array([np.cross(lines[index - 1], lines[index]) for index in range(4)])
    if (np.abs(crossings[:, 2]) < 1e-9).any():
        return None
    return crossings[:, :2] / crossings[:, 2:]


def _outlines(gray: np.ndarray, share: float = MIN_SHARE) -> list[np.ndarray]:
    """Shapes with four sides, the largest first."""
    height, width = gray.shape
    scale = min(1.0, 800 / max(height, width))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    smooth = cv2.bilateralFilter(small, 7, 40, 7)
    masks = [cv2.threshold(smooth, 0, 255, kind | cv2.THRESH_OTSU)[1] for kind in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV)]
    for low in (15, 40, 90):
        masks.append(cv2.dilate(cv2.Canny(smooth, low, 3 * low), np.ones((3, 3), np.uint8)))
    found = []
    for mask in masks:
        for contour in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
            hull = cv2.convexHull(contour)
            area = cv2.contourArea(hull)
            if area < share * small.size:
                continue
            for loose in (0.02, 0.035, 0.05):
                sides = cv2.approxPolyDP(hull, loose * cv2.arcLength(hull, True), True)[:, 0]
                if len(sides) == 4 and cv2.contourArea(sides) > 0.9 * area:
                    at_edge = (sides < 3) | (sides > np.array(small.shape[::-1]) - 4)
                    if not at_edge.any():  # Part of it may be out of the picture.
                        found.append((area, (sides + 0.5) / scale - 0.5))
                    break
    kept = []
    for _, sides in sorted(found, key=lambda item: -item[0]):
        sides = _clockwise(sides)
        if all(np.abs(sides - other).max() > 0.02 * width for other in kept):
            kept.append(sides)
    return kept[:8]


def _fits(corners, size, centre, longer, distance) -> list[dict]:
    """Each way that the rectangle could lie, with the focal length that it needs."""
    fits = []
    for across, down in {tuple(size), tuple(size)[::-1]}:
        block = np.array([[0, 0], [across, 0], [across, down], [0, down]], float)
        block -= block.mean(axis=0)

        def fixed(focal):
            return _fit_camera(block, corners, centre, focal, lens=False, fixed=True)

        try:
            if distance:
                # The origin is the middle of the object, so its distance is the translation's length.
                focal = brentq(
                    lambda value: np.linalg.norm(fixed(value)[2]) - distance,
                    0.3 * longer, 4 * longer, xtol=0.1,
                )
                _, rotation, translation, rms, _ = fixed(focal)
                error = 0.0
            else:
                # Several starts, because a flat rectangle has more than one likely pose.
                tries = [
                    _fit_camera(block, corners, centre, start * longer, lens=False, fixed=False)
                    for start in (0.7, 1.0, 1.5)
                ]
                focal, rotation, translation, rms, error = min(tries, key=lambda item: item[3])
                error *= PIXEL_NOISE * longer / 640 / np.sqrt(max(rms, 0.05) ** 2 / 2)
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            continue
        tilt = float(np.degrees(np.arccos(min(1, abs(rotation[2, 2])))))
        fits.append({
            "focal": float(focal), "distance": float(np.linalg.norm(translation)), "tilt": tilt,
            "rms": rms, "error": error, "plane": _plane(focal, rotation, translation, centre),
        })
    return fits


def measure_object(image, size, distance=None, corners=None) -> dict:
    """Work out the focal length from a flat rectangle, size = (one side, the other) in metres.

    distance is from the lens to the middle of the object. Without it, the rectangle must be
    tilted enough for its far side to look clearly smaller. corners are only needed if the object
    cannot be found by itself.
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    longer, centre = max(width, height), ((width - 1) / 2, (height - 1) / 2)
    by_hand = corners is not None
    outlines = [_clockwise(np.asarray(corners, np.float32))] if by_hand else _outlines(gray)
    seen = []
    for outline in outlines:
        sharp = _sharpen_corners(gray, outline.astype(float), 5 * longer / 640 if by_hand else 4 * longer / 640)
        if sharp is None or np.abs(sharp - outline).max() > 0.03 * longer:
            if not by_hand:
                continue
            sharp = outline.astype(float)  # Trust the person.
        fits = [fit for fit in _fits(sharp, size, centre, longer, distance) if fit["rms"] < MAX_MISFIT * longer / 640]
        usual = [fit for fit in fits if FOCAL_RANGE[0] * longer < fit["focal"] < FOCAL_RANGE[1] * longer]
        seen.append((sharp, fits, usual))
    if not seen:
        raise GridError("Could not find the object. Put it on a plain, darker or lighter surface, with all four corners in view. Or mark its corners.")
    sharp, fits, usual = next((item for item in seen if item[2]), seen[0])
    found = {"corners": sharp.tolist()}
    if not usual:
        if distance:
            return found | {"error": "That distance does not fit the size of the object. Check both, and that the outline is right."}
        return found | {"error": "That shape does not fit. Check the size and the outline, and tilt the camera more."}
    if not distance:
        sure = [fit for fit in usual if fit["error"] < MAX_ERROR and fit["tilt"] >= MIN_TILT]
        if not sure:
            return found | {"error": "The camera is too straight-on, or too far away. Go closer and tilt it, or enter the distance."}
        if len(usual) > 1 and not _clear(usual):
            return found | {"error": "It could be lying either way round. Turn it so that a corner points at you, or enter the distance."}
        usual = sure
    best = min(usual, key=lambda fit: fit["rms"])
    return found | {
        "focal": best["focal"], "distance": best["distance"], "tilt": best["tilt"], "plane": best["plane"],
        "samples": _samples(sharp), "error": None,
    }


def measure_sheet(image: np.ndarray) -> dict:
    """Like measure_object, for the app's own printed grid. distance is to the middle of the picture."""
    block = find_sheet(image)
    if block is None:
        raise GridError("Could not recognise the grid sheet. Go closer, and tilt the camera less.")
    found = {"corners": block["corners"]}
    grid = measure_grid(image, block["corners"], block["columns"], block["rows"], block["square"], max(image.shape[:2]))
    if not grid["focalMeasured"] or grid["tilt"] < MIN_TILT:
        return found | {"error": "The camera is too straight-on. Tilt it more, about a third of the way to lying flat."}
    return found | {key: grid[key] for key in ("focal", "distance", "tilt", "plane")} | {"samples": grid["corners"], "error": None}


def _plane(focal, rotation, translation, centre) -> list[float]:
    """The surface as 1 / distance = a * x + b * y + c at any pixel, as in measure_grid."""
    normal = rotation[:, 2]
    offset = normal @ translation
    a, b = normal[:2] / (focal * offset)
    return [float(a), float(b), float(normal[2] / offset - a * centre[0] - b * centre[1])]


def _samples(corners: np.ndarray) -> list:
    """Pixels spread over the object, away from its edges."""
    square = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    places = np.array([[x, y] for x in np.linspace(0.15, 0.85, 5) for y in np.linspace(0.15, 0.85, 5)])
    return cv2.perspectiveTransform(places[None], cv2.getPerspectiveTransform(square, corners.astype(np.float32)))[0].tolist()


def _clear(fits) -> bool:
    """Whether one way of lying fits much better than the other."""
    first, second = sorted(fit["rms"] for fit in fits)[:2]
    return second > 3 * first + 0.7
