"""Find a block of grid squares again in a new picture of the same mat."""

from itertools import product

import cv2
import numpy as np

MAX_SIDE = 960  # Pixels; larger pictures are shrunk first.
MAX_FEATURES = 4000
MATCH_RATIO = 0.8
INLIER_PIXELS = 2.5
MIN_INLIERS = 20
MIN_AGREEMENT = 0.1  # Share of the matches that fit one flat mat.
MAX_SURFACES = 4
MIN_SPREAD = 0.3  # Share of the picture that they must cover, each way.
MIN_LIKENESS = 0.5  # Correlation of the two pictures of the mat.
MIN_LEAD = 0.1  # How much better the mat must fit than when moved by whole squares.


def _shrink(picture: np.ndarray) -> tuple[np.ndarray, float]:
    gray = picture if picture.ndim == 2 else cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    scale = min(1.0, MAX_SIDE / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return gray, scale


def _likeness(first: np.ndarray, second: np.ndarray, homography: np.ndarray) -> float:
    """Correlation of the second picture with the first one moved onto it."""
    # Blurring forgives the last pixel of misalignment, which thin lines would not.
    first, second = (cv2.GaussianBlur(image, (0, 0), 2) for image in (first, second))
    size = second.shape[::-1]
    moved = cv2.warpPerspective(first, homography, size)
    seen = cv2.warpPerspective(np.full_like(first, 255), homography, size) == 255
    if seen.mean() < 0.1:
        return -1.0
    return float(np.corrcoef(moved[seen], second[seen])[0, 1])


def _align(first: np.ndarray, second: np.ndarray, homography: np.ndarray) -> np.ndarray:
    """Adjust homography so that the pictures as a whole line up, if that makes them more alike.

    Matches on a raised object can pull it away from the mat; the grid lines pull it back.
    """
    best, score = homography, _likeness(first, second, homography)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
    for blur in (15, 5):  # Coarse, then fine.
        try:
            inverse = np.linalg.inv(best)
            _, inverse = cv2.findTransformECC(
                second,
                first,
                (inverse / inverse[2, 2]).astype(np.float32),
                cv2.MOTION_HOMOGRAPHY,
                criteria,
                None,
                blur,
            )
            moved = np.linalg.inv(inverse.astype(float))
        except (cv2.error, np.linalg.LinAlgError):
            continue  # It did not settle.
        likeness = _likeness(first, second, moved)
        if likeness > score:
            best, score = moved, likeness
    return best


def locate_homography(known, corners, columns: int, rows: int, picture) -> np.ndarray | None:
    """Return the homography from pixels in known to pixels in picture.

    Both pictures show the same mat, but objects on it may have moved. corners go around a
    block of columns by rows squares. Returns None unless the mat is clearly recognised.
    """
    (first, first_scale), (second, second_scale) = _shrink(known), _shrink(picture)
    sift = cv2.SIFT_create(MAX_FEATURES, contrastThreshold=0.01)
    (spots, looks), (other_spots, other_looks) = (
        sift.detectAndCompute(gray, None) for gray in (first, second)
    )
    if min(len(spots), len(other_spots)) < MIN_INLIERS:
        return None
    pairs = [
        pair[0]
        for pair in cv2.BFMatcher().knnMatch(looks, other_looks, k=2)
        if pair[0].distance < MATCH_RATIO * pair[1].distance
    ]
    if len(pairs) < MIN_INLIERS:
        return None
    start = np.float32([spots[pair.queryIdx].pt for pair in pairs])
    end = np.float32([other_spots[pair.trainIdx].pt for pair in pairs])
    total = len(pairs)
    # The top of an object can have more detail than the mat, so compare several flat surfaces.
    surfaces = []
    for _ in range(MAX_SURFACES):
        if len(start) < MIN_INLIERS:
            break
        cv2.setRNGSeed(0)
        homography, fits = cv2.findHomography(start, end, cv2.RANSAC, INLIER_PIXELS, maxIters=5000)
        if homography is None:
            break
        fits = fits.ravel().astype(bool)
        if fits.sum() < max(MIN_INLIERS, MIN_AGREEMENT * total):
            break
        if (np.ptp(start[fits], axis=0) / first.shape[::-1]).min() >= MIN_SPREAD:
            surfaces.append((_likeness(first, second, homography), homography))
        start, end = start[~fits], end[~fits]
    if not surfaces:
        return None
    homography = _align(first, second, max(surfaces, key=lambda surface: surface[0])[1])

    # A grid looks much the same one square along, so check that no such move fits as well.
    around = (np.float32(corners) + 0.5) * first_scale - 0.5
    block = np.float32([[0, 0], [columns, 0], [columns, rows], [0, rows]])
    to_pixels = cv2.getPerspectiveTransform(block, around)
    likeness = {}
    for step in product((-1, 0, 1), repeat=2):
        along = np.array([[1, 0, step[0]], [0, 1, step[1]], [0, 0, 1]], float)
        moved = homography @ to_pixels @ along @ np.linalg.inv(to_pixels)
        likeness[step] = _likeness(first, second, moved)
    best = likeness.pop((0, 0))
    if best < max(MIN_LIKENESS, max(likeness.values()) + MIN_LEAD):
        return None

    def resize(scale):  # From full-size pixels, whose centres are whole numbers.
        return np.array([[scale, 0, scale / 2 - 0.5], [0, scale, scale / 2 - 0.5], [0, 0, 1]])

    return np.linalg.inv(resize(second_scale)) @ homography @ resize(first_scale)


def locate_block(known, corners, columns: int, rows: int, picture) -> np.ndarray | None:
    """Return the pixels in picture of corners in known, in the same order. See locate_homography."""
    homography = locate_homography(known, corners, columns, rows, picture)
    if homography is None:
        return None
    found = cv2.perspectiveTransform(np.asarray(corners, float)[None], homography)[0]
    height, width = picture.shape[:2]
    inside = (found >= 0).all() and (found < [width, height]).all()
    return found if inside else None
