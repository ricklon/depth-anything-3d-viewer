"""Work out a camera's focal length and distance from a picture of a square grid."""

from itertools import product

import cv2
import numpy as np
from scipy.optimize import brentq, least_squares

MAX_SQUARES = 60
MIN_CORNERS = 8
MIN_SPACING = 8  # Pixels; closer grid lines cannot be told apart reliably.
TILTED = 1.6  # How much a tilt may change the shape of a block of squares, for guessing its size.
INLIER_PIXELS = 0.8
MISSED = 2  # How strongly a count is marked down for the corners that it misses.
LIKELY = 0.5  # Share of the best count's score that another count needs.
MAX_RMS_PIXELS = 1.5  # A worse fit means the cells are not square, so the count is wrong.
EXTEND = (0, 1, 2, 4, 6)  # Squares to search beyond the clicked block, a step at a time.
# A camera looking straight down sees no perspective, so focal length is a guess.
MIN_TILT_DEGREES = 6.0
MAX_FOCAL_ERROR = 0.08
MAX_FOCAL = 2.5  # Times the picture's longer side; more means the count is wrong.


class GridError(ValueError):
    """The grid could not be measured; the message says what to do."""


def _clockwise(corners: np.ndarray) -> np.ndarray:
    """Order four corners clockwise from the top left, however they were clicked."""
    # OpenCV's clockwise assumes y points up; in pictures it points down.
    hull = cv2.convexHull(corners.astype(np.float32), clockwise=False)[:, 0]
    if len(hull) != 4 or cv2.contourArea(hull) < 100:
        raise GridError("Those points do not form a block. Start over and click its four corners.")
    return np.roll(hull, -int(np.argmin(hull.sum(axis=1))), axis=0)


def _snap(gray: np.ndarray, strength: np.ndarray, clicked: np.ndarray, reach: float) -> np.ndarray:
    """Move each rough click to the strongest line crossing near it."""
    snapped = clicked.copy()
    for index, (x, y) in enumerate(clicked):
        left, top = max(0, int(x - reach)), max(0, int(y - reach))
        patch = strength[top : int(y + reach) + 1, left : int(x + reach) + 1]
        if patch.size:
            row, column = np.unravel_index(np.argmax(patch), patch.shape)
            snapped[index] = left + column, top + row
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01)
    return cv2.cornerSubPix(gray, snapped[:, None].copy(), (5, 5), (-1, -1), criteria)[:, 0]


def _find_corners(gray, strength, clicked, columns, rows):
    """Return grid positions, pixel positions, homography, and how many lie in the block."""
    block = np.array([[0, 0], [columns, 0], [columns, rows], [0, rows]], np.float32)
    homography = cv2.getPerspectiveTransform(block, clicked)
    height, width = gray.shape
    for extend in EXTEND:
        grid = np.array(
            list(product(range(-extend, columns + extend + 1), range(-extend, rows + extend + 1))),
            np.float32,
        )
        # Ignore positions beyond the horizon, which would project back into view.
        grid = grid[np.c_[grid, np.ones(len(grid))] @ homography[2] > 0.2]
        guess = cv2.perspectiveTransform(grid[None], homography)[0]
        steps = cv2.perspectiveTransform((grid + [[1, 0]]).astype(np.float32)[None], homography)[0]
        downs = cv2.perspectiveTransform((grid + [[0, 1]]).astype(np.float32)[None], homography)[0]
        spacing = np.minimum(
            np.linalg.norm(steps - guess, axis=1), np.linalg.norm(downs - guess, axis=1)
        )
        window = int(np.clip(np.median(spacing) / 5, 3, 16))
        edge = window + 2
        visible = (
            (guess >= edge).all(axis=1)
            & (guess[:, 0] < width - edge)
            & (guess[:, 1] < height - edge)
            & (spacing >= MIN_SPACING)
        )
        grid, guess, spacing = grid[visible], guess[visible], spacing[visible]
        if len(grid) < 4:
            return None
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.01)
        found = cv2.cornerSubPix(
            gray, guess[:, None].copy(), (window, window), (-1, -1), criteria
        )[:, 0]
        column, row = np.round(found).astype(int).T
        # Clicks are rough, so the first pass accepts larger corrections.
        reach = np.maximum(3, spacing * (0.2 if extend == 0 else 0.08))
        good = (np.linalg.norm(found - guess, axis=1) < reach) & (
            strength[row.clip(0, height - 1), column.clip(0, width - 1)] > 0.1 * strength.max()
        )
        grid, found = grid[good], found[good]
        if len(grid) < 4:
            return None
        cv2.setRNGSeed(0)
        homography, inliers = cv2.findHomography(grid, found, cv2.RANSAC, INLIER_PIXELS)
        if homography is None:
            return None
        homography = homography / homography[2, 2]
        inliers = inliers.ravel().astype(bool)
        grid, found = grid[inliers], found[inliers]
        if extend == 0:
            in_block = len(grid)
            # Objects on the grid may hide up to half of the block.
            if in_block < 0.5 * (columns + 1) * (rows + 1):
                return None
    return grid, found, in_block


def _fit_camera(grid, found, centre, focal, lens: bool, fixed: bool):
    """Fit [focal, rotation, translation, lens distortion]; also return focal's error."""
    points = np.c_[grid, np.zeros(len(grid))].astype(float)
    found = found.astype(float)

    def matrix(value):
        return np.array([[value, 0, centre[0]], [0, value, centre[1]], [0, 0, 1.0]])

    def unpack(x):
        return (focal, x[:3], x[3:6], 0.0) if fixed else (x[6], x[:3], x[3:6], x[7] if lens else 0.0)

    def residual(x):
        f, rotation, translation, k1 = unpack(x)
        seen = cv2.projectPoints(
            points, rotation, translation, matrix(f), np.array([k1, 0, 0, 0.0])
        )[0][:, 0]
        return (seen - found).ravel()

    # Seen nearly straight on, a flat grid has two likely poses; start from the better one.
    _, rotations, translations, errors = cv2.solvePnPGeneric(
        points, found, matrix(focal), None, flags=cv2.SOLVEPNP_IPPE
    )
    best = int(np.argmin(errors))
    rotation, translation = rotations[best], translations[best]
    first = np.r_[rotation.ravel(), translation.ravel()]
    if not fixed:
        first = np.r_[first, focal] if not lens else np.r_[first, focal, 0.0]
    fit = least_squares(residual, first, x_scale="jac", loss="soft_l1", f_scale=0.3)
    f, rotation, translation, _ = unpack(fit.x)
    rms = float(np.sqrt(2 * np.mean(residual(fit.x) ** 2)))
    error = 0.0
    if not fixed:
        noise = max(rms, 0.05) ** 2 / 2
        error = 2 * float(np.sqrt(noise * np.linalg.pinv(fit.jac.T @ fit.jac)[6, 6])) / abs(f)
    return f, cv2.Rodrigues(rotation)[0], translation, rms, error


def _attempts(gray, crossings, clicked, columns: int, rows: int) -> list:
    """Look for the grid's corners in each way that the count and the clicks could be meant.

    "Across" is ambiguous on a turned grid, and snapping can pick a stray mark.
    """
    attempts = []
    for across, down in {(columns, rows), (rows, columns)}:
        sides = np.linalg.norm(clicked - np.roll(clicked, -1, axis=0), axis=1)
        spacing = min(sides[[0, 2]].min() / across, sides[[1, 3]].min() / down)
        reach = min(gray.shape[1] / 40, spacing * 0.3)
        for start in (clicked, _snap(gray, crossings, clicked, reach)):
            typical = np.median([crossings[int(y), int(x)] for x, y in start])
            strength = np.minimum(cv2.dilate(crossings, np.ones((5, 5))), typical)
            attempts.append(_find_corners(gray, strength, start, across, down))
    return attempts


def _best_fit(attempts, centre, focal: float) -> tuple[np.ndarray, np.ndarray]:
    """Choose the attempt with the most corners, among those that fit square cells about equally.

    Small squares put a line near almost any place, so a count that is the wrong way around can
    find as many corners as the right one. It fits far worse, even when focal is only a guess.
    """
    misfits = []
    for grid, found, _ in attempts:
        try:
            misfits.append(_fit_camera(grid, found, centre, focal, lens=False, fixed=True)[3])
        except (ValueError, cv2.error, np.linalg.LinAlgError):
            misfits.append(np.inf)
    good = [
        attempt for attempt, misfit in zip(attempts, misfits) if misfit <= 2 * min(misfits) + 0.5
    ]
    return max(good, key=lambda attempt: (attempt[2], len(attempt[0])))[:2]


def _camera_on_grid(clicks, block, focal, centre, rotation, translation, square) -> dict:
    """Describe the camera in axes fixed to the grid, so that two pictures can be compared.

    The first click is the origin, x runs towards the second, and z is height.
    """
    rays = np.c_[(clicks - centre) / focal, np.ones(len(clicks))]
    normal = rotation[:, 2]
    on_plane = rays * (normal @ translation / (rays @ normal))[:, None]
    first, second = np.round((on_plane[:2] - translation) @ rotation)[:, :2]
    side = second - first
    if np.count_nonzero(side) != 1 or np.abs(side).sum() not in block:
        return {"camera": None, "firstSide": None}  # Clicked across the block, not around it.
    along = np.r_[side / np.linalg.norm(side), 0]
    up = np.array([0.0, 0.0, -1.0])  # Grid axes run right and down, so z points away.
    axes = np.array([along, np.cross(up, along), up])
    return {
        "firstSide": int(np.abs(side).sum()),
        "camera": {
            "focal": float(focal),
            "middle": list(centre),
            "position": (axes @ (-rotation.T @ translation - np.r_[first, 0]) * square).tolist(),
            "rotation": (axes @ rotation.T).tolist(),
        },
    }


def measure_grid(
    image: np.ndarray,
    corners,
    columns: int,
    rows: int,
    square: float,
    focal: float,
    distance: float | None = None,
    exact: bool = False,
) -> dict:
    """Measure a flat grid from the four clicked corners of a block of squares.

    square is one side in metres. focal is used when the view is too straight-on to
    measure it; sizes on the grid are still right then, but distance follows the guess.
    distance, if known, is a real measurement in metres from the lens to the grid at the
    middle of the picture. It fixes the focal length better than perspective can.
    exact means focal is already known, so it is not measured again.
    plane gives distance at any pixel: 1 / (a * x + b * y + c), in metres.
    """
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    clicked = np.asarray(corners, np.float32)
    if not ((clicked >= 0) & (clicked < [width, height])).all():
        raise GridError("Click corners inside the picture.")
    in_order = clicked
    clicked = _clockwise(clicked)
    crossings = cv2.cornerMinEigenVal(cv2.GaussianBlur(gray, (3, 3), 0), 9)

    attempts = _attempts(gray, crossings, clicked, columns, rows)
    attempts = [attempt for attempt in attempts if attempt and len(attempt[0]) >= MIN_CORNERS]
    if not attempts:
        raise GridError(
            "The grid lines did not match. Check the number of squares, then start over and "
            "click closer to the corners."
        )
    centre = ((width - 1) / 2, (height - 1) / 2)
    start = max(width, height)
    grid, found = _best_fit(attempts, centre, focal)

    def fit_fixed(value):
        return _fit_camera(grid, found, centre, value, lens=False, fixed=True)

    def centre_distance(fit):
        return fit[2] @ fit[1][:, 2] / fit[1][2, 2] * square

    measured = False
    try:
        if exact:
            raise ValueError("The focal length is given")
        value, rotation, translation, rms, error = _fit_camera(
            grid, found, centre, start, lens=False, fixed=False
        )
        with_lens = _fit_camera(grid, found, centre, start, lens=True, fixed=False)[0]
        tilt = np.degrees(np.arccos(min(1, abs(rotation[2, 2]))))
        measured = bool(
            0.4 * start < value < MAX_FOCAL * start
            and error < MAX_FOCAL_ERROR
            and abs(with_lens / value - 1) < MAX_FOCAL_ERROR
            and tilt >= MIN_TILT_DEGREES
        )
    except (ValueError, cv2.error, np.linalg.LinAlgError):
        pass  # No usable perspective; use the given focal length.
    if distance:
        try:
            focal = brentq(
                lambda value: centre_distance(fit_fixed(value)) - distance,
                0.3 * start, 6 * start, xtol=0.1,
            )
        except ValueError:
            raise GridError(
                "That distance does not fit the size of the squares. Check both numbers."
            ) from None
    if distance or not measured:
        value, rotation, translation, rms, _ = fit_fixed(focal)
        tilt = np.degrees(np.arccos(min(1, abs(rotation[2, 2]))))

    if rms > MAX_RMS_PIXELS:
        raise GridError("Those are not square cells. Check the number of squares each way.")

    normal = rotation[:, 2]
    offset = normal @ translation * square
    a, b = normal[:2] / (value * offset)
    c = normal[2] / offset - a * centre[0] - b * centre[1]
    return {
        "focal": float(value),
        "focalMeasured": measured or exact or bool(distance),
        "distance": float(1 / (a * centre[0] + b * centre[1] + c)),
        "tilt": float(tilt),
        "plane": [float(a), float(b), float(c)],
        "corners": found.round(2).tolist(),
        "rms": rms,
        **_camera_on_grid(in_order, (columns, rows), value, centre, rotation, translation, square),
    }


def suggest_count(image: np.ndarray, corners, focal: float) -> tuple[int, int] | None:
    """Guess how many squares the clicked block has, for when the given count is wrong."""
    sides = np.linalg.norm(np.subtract(corners, np.roll(corners, -1, axis=0)), axis=1)
    # Corners may be clicked in any order, so use the box around them to name the sides.
    width, height = np.ptp(np.asarray(corners), axis=0)
    if min(sides.min(), width, height) < MIN_SPACING:
        return None
    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    crossings = cv2.cornerMinEigenVal(cv2.GaussianBlur(gray, (3, 3), 0), 9)
    try:
        clicked = _clockwise(np.asarray(corners, np.float32))
    except GridError:
        return None
    # A tilted block looks shorter than it is, so compare several shapes.
    ratio = max(width, height) / min(width, height)
    fits = []
    for shorter in range(12, 0, -1):
        for longer in range(max(1, round(shorter * ratio / TILTED)), round(shorter * ratio * TILTED) + 1):
            count = (longer, shorter) if width >= height else (shorter, longer)
            if longer > MAX_SQUARES or min(width / count[0], height / count[1]) < 2 * MIN_SPACING:
                continue
            expected = (longer + 1) * (shorter + 1)
            found = [
                len(attempt[0]) * (attempt[2] / expected) ** MISSED
                for attempt in _attempts(gray, crossings, clicked, *count)
                if attempt and len(attempt[0]) >= MIN_CORNERS
            ]
            if found:
                fits.append((max(found), count))
    # Wrong counts also land on some real lines, or on marks inside the squares, but they miss
    # more of their own corners. Counts that skip lines miss none, but find fewer in all.
    for score, count in sorted(fits, reverse=True):
        if score < LIKELY * max(fits)[0]:
            break
        try:
            measure_grid(image, corners, *count, 1.0, focal)
        except GridError:
            continue
        return count
    return None
