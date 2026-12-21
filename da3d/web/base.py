"""Use a flat rectangle of known size, such as a bank card, in place of a mat under the objects."""

import cv2
import numpy as np
from scipy.optimize import least_squares

from da3d.web.grid import GridError, _clockwise
from da3d.web.known import _outlines, _sharpen_corners
from da3d.web.live import MIN_MOVE
from da3d.web.match import View, track_spots

MAX_MISFIT = 0.8  # Pixels, at 640 pixels wide, for a rectangle of the right shape.
MIN_UPRIGHT = 0.7  # Cosine of 45 degrees. From lower down, a square looks like a card.
CORNER_PIXELS = 0.25  # How well a corner is found.
MATCH_PIXELS = 0.6  # How well the rest of the two pictures can be matched.
MIN_SHARE = 0.01  # Of the picture. The known focal length rules out other shapes of any size.
TAP_REACH = 12  # Pixels at 640 wide, from a touched corner to the edges, as a finger may miss.
MATCH_RATIO = 0.75
MAX_MATCHES = 400
MIN_MATCHES = 12


def _matrix(focal: float, shape) -> np.ndarray:
    height, width = shape[:2]
    return np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1.0]])


def _places(size) -> np.ndarray:
    """The corners in the rectangle's own axes: right along the first side, and down."""
    across, down = size
    return np.array([[0, 0, 0], [across, 0, 0], [across, down, 0], [0, down, 0]], float)


def _poses(corners, size, matrix) -> list[tuple]:
    """Each way that the rectangle could lie, as (misfit, corners in order, pose)."""
    poses = []
    for first in range(4):
        ordered = np.roll(corners, -first, axis=0)
        try:
            _, rotations, translations, errors = cv2.solvePnPGeneric(
                _places(size), ordered, matrix, None, flags=cv2.SOLVEPNP_IPPE
            )
        except cv2.error:
            continue
        for rotation, translation, error in zip(rotations, translations, errors):
            if cv2.Rodrigues(rotation)[0][2, 2] > MIN_UPRIGHT and translation[2, 0] > 0:
                poses.append((float(error[0]), ordered, np.r_[rotation.ravel(), translation.ravel()]))
    return sorted(poses, key=lambda pose: pose[0])


def _turn(pose, like) -> float:
    """How far apart the directions of two cameras are, in radians."""
    return float(np.linalg.norm(cv2.Rodrigues(cv2.Rodrigues(pose[:3])[0] @ cv2.Rodrigues(like[:3])[0].T)[0]))


def _see(picture, size, focal, corners=None, like=None) -> tuple[np.ndarray, np.ndarray]:
    """Return the rectangle's corners in order and the camera's pose. like is another picture's pose."""
    gray = picture if picture.ndim == 2 else cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    longer = max(gray.shape)
    matrix = _matrix(focal, gray.shape)
    by_hand = corners is not None
    best = None
    for outline in [np.asarray(corners, float)] if by_hand else _outlines(gray, MIN_SHARE):
        sharp = _sharpen_corners(gray, outline.astype(float), (TAP_REACH if by_hand else 4) * longer / 640)
        if sharp is None or np.abs(sharp - outline).max() > 0.03 * longer:
            if not by_hand:
                continue
            sharp = outline
        poses = _poses(sharp, size, matrix)
        if not poses or (not by_hand and poses[0][0] > MAX_MISFIT * longer / 640):
            continue
        # The same rectangle turned half around fits equally well.
        close = [pose for pose in poses if pose[0] < poses[0][0] + 0.5 * longer / 640]
        chosen = min(close, key=lambda pose: _turn(pose[2], like)) if like is not None else close[0]
        if like is None:
            same = [pose for pose in poses[:4] if pose[0] < poses[0][0] + 1e-3 and np.allclose(pose[1][0], sharp[0])]
            chosen = same[0] if same else chosen
        if best is None or chosen[0] < best[0]:
            best = chosen
    if best is None:
        raise GridError("Could not find it. Lay it flat on a surface of another colour, with all four corners in view.")
    return best[1], best[2]


def _matches(first, second, matrices) -> tuple[np.ndarray, np.ndarray]:
    """Pixels that show the same spots in both pictures."""
    nothing = np.empty((0, 2)), np.empty((0, 2))
    grays = [image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (first, second)]
    sift = cv2.SIFT_create(1500, contrastThreshold=0.015)
    (spots, looks), (others, other_looks) = (sift.detectAndCompute(gray, None) for gray in grays)
    if min(len(spots), len(others)) < MIN_MATCHES:
        return nothing
    pairs = [pair[0] for pair in cv2.BFMatcher().knnMatch(looks, other_looks, k=2)
             if len(pair) == 2 and pair[0].distance < MATCH_RATIO * pair[1].distance]
    if len(pairs) < MIN_MATCHES:
        return nothing
    a = np.array([spots[pair.queryIdx].pt for pair in pairs])
    b = np.array([others[pair.trainIdx].pt for pair in pairs])
    rays = [cv2.undistortPoints(at[:, None], matrix, None)[:, 0] for at, matrix in zip((a, b), matrices)]
    cv2.setRNGSeed(0)
    try:
        _, good = cv2.findEssentialMat(*rays, np.eye(3), cv2.RANSAC, 0.999, 1.5 / matrices[0][0, 0])
    except cv2.error:
        return nothing  # The pictures are the same, so they say nothing about each other.
    if good is None or good.sum() < MIN_MATCHES:
        return nothing
    good = np.flatnonzero(good.ravel())
    good = good[:: max(1, len(good) // MAX_MATCHES)]
    return a[good], b[good]


def _refine(corners, poses, size, matrices, matches) -> list[np.ndarray]:
    """Fit both cameras to the corners in both pictures and to everything else that they share.

    Four corners alone leave the tilt uncertain, which spoils heights away from the rectangle.
    """
    places = _places(size)
    a, b = (np.c_[at, np.ones(len(at))] for at in matches)
    inverses = [np.linalg.inv(matrix) for matrix in matrices]

    def residual(x):
        off = [
            (cv2.projectPoints(places, pose[:3], pose[3:], matrix, None)[0][:, 0] - seen).ravel() / CORNER_PIXELS
            for pose, matrix, seen in zip((x[:6], x[6:]), matrices, corners)
        ]
        if len(a):
            r1, r2 = (cv2.Rodrigues(pose[:3])[0] for pose in (x[:6], x[6:]))
            turn = r2 @ r1.T
            tx, ty, tz = x[9:] - turn @ x[3:6]
            essential = np.array([[0, -tz, ty], [tz, 0, -tx], [-ty, tx, 0]]) @ turn
            fundamental = inverses[1].T @ essential @ inverses[0]
            lines, back = a @ fundamental.T, b @ fundamental
            miss = (b * lines).sum(1) / np.sqrt((lines[:, :2] ** 2).sum(1) + (back[:, :2] ** 2).sum(1) + 1e-18)
            miss = miss / MATCH_PIXELS
            off.append(np.sqrt(np.log1p(miss**2)))  # Wrong matches hardly count.
        return np.concatenate(off)

    fit = least_squares(residual, np.r_[poses[0], poses[1]], x_scale="jac", max_nfev=40)
    return [fit.x[:6], fit.x[6:]]


def _describe(corners, pose, focal, shape) -> dict:
    """The same axes as measure_grid: from the first corner along the first side, and up."""
    rotation = cv2.Rodrigues(pose[:3])[0]
    axes = np.diag([1.0, -1.0, -1.0])  # The rectangle's run right and down, so z points away.
    matrix = _matrix(focal, shape)
    position = axes @ (-rotation.T @ pose[3:])
    return {
        "corners": corners.tolist(),
        "firstSide": 1,
        "distance": float(np.linalg.norm(pose[3:])),
        "camera": {
            "focal": float(focal), "middle": matrix[:2, 2].tolist(), "position": position.tolist(),
            "rotation": (axes @ rotation.T).tolist(),
        },
    }


def _pose(view: View) -> np.ndarray:
    """The reverse of _describe."""
    rotation = (np.diag([1.0, -1.0, -1.0]) @ np.asarray(view.rotation)).T
    position = np.diag([1.0, -1.0, -1.0]) @ np.asarray(view.position)
    return np.r_[cv2.Rodrigues(rotation)[0].ravel(), -rotation @ position]


def measure_base(pictures, size, focals, corners=None, like: View | None = None, refine=True) -> list[dict]:
    """Find the cameras of one or two pictures from a rectangle of size (one side, the other) in metres.

    corners has the rectangle's corners in each picture, around it, or None to find them. like is the
    camera of the first picture, if it is known, so that the same corner stays the first one.
    """
    corners = corners or [None] * len(pictures)
    seen = []
    near = None if like is None else _pose(like)
    for index, (picture, focal, around) in enumerate(zip(pictures, focals, corners)):
        try:
            seen.append(_see(picture, size, focal, around, near))
        except GridError as error:
            error.picture = index
            raise
        near = seen[0][1]
    found, poses = [item[0] for item in seen], [item[1] for item in seen]
    if len(pictures) == 2 and refine:
        matrices = [_matrix(focal, picture.shape) for focal, picture in zip(focals, pictures)]
        poses = _refine(found, poses, size, matrices, _matches(*pictures, matrices))
    return [_describe(*item) for item in zip(found, poses, focals, (picture.shape for picture in pictures))]


def follow_base(known, corners, size, focal, view: View, points, picture) -> dict:
    """Like live.follow, for a rectangle instead of a mat. "first" is the first camera, corrected:
    the two pictures together tell more about it than the first one alone did."""
    try:
        first, second = measure_base([known, picture], size, [view.focal, focal], [corners, None], view)
    except GridError:
        return {"grid": None, "spots": None}
    views = [View.from_dict(found["camera"]) for found in (first, second)]
    seen = {"grid": second, "first": first["camera"], "spots": None}
    if np.linalg.norm(views[1].position - views[0].position) >= MIN_MOVE * views[0].position[2]:
        seen["spots"] = track_spots([known, picture], views, points)
    return seen
