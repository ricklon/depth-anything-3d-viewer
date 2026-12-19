"""Find the same spots in two pictures of a grid, and their heights above it."""

from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Callable

import cv2
import numpy as np

WINDOW = 15  # Pixels across the patch that is compared.
STEP_PIXELS = 0.5  # How far a spot moves in the second picture between trial heights.
LOWEST = -0.01  # Metres. A little below the grid, so that zero is not at the end of the range.
HIGHEST = 0.7  # Times the height of the lower camera.
MAX_STEPS = 1500
MIN_SCORE = 0.85
MIN_LEAD = 0.15  # How much better the best height must match than any other.
RIVAL_PIXELS = 4.0  # Matches closer than this to the best one are the same match.
MAX_SPREAD_PIXELS = 2.5  # A longer run of good heights means a line or a plain area.
MIN_CONTRAST = 4.0  # Grey levels; less is camera noise.
MAX_SPOTS = 1500
MAX_SEARCH_SIDE = 720  # Pixels. Searching whole pictures larger than this is slow.
SPOT_SPACING = 5
RETURN_PIXELS = 2.0  # How far matching back may land from where it started.
REACH = 6  # Pixels from a click to search for a better spot.

# Searching takes seconds. The server sets this to stop a search that nobody waits for.
is_abandoned: ContextVar[Callable[[], bool]] = ContextVar("is_abandoned", default=lambda: False)


class Abandoned(Exception):
    """The search was stopped, because is_abandoned said so."""


@dataclass(frozen=True)
class View:
    """A camera in the grid's axes: metres, with z as height above the grid."""

    focal: float
    middle: np.ndarray
    position: np.ndarray
    rotation: np.ndarray  # Camera directions to grid directions.

    @classmethod
    def from_dict(cls, data: dict) -> "View":
        """Raise ValueError unless data describes a camera above the grid."""
        try:
            view = cls(
                float(data["focal"]),
                np.array(data["middle"], float).reshape(2),
                np.array(data["position"], float).reshape(3),
                np.array(data["rotation"], float).reshape(3, 3),
            )
        except (KeyError, TypeError) as error:
            raise ValueError("Not a camera") from error
        values = np.r_[view.focal, view.middle, view.position, view.rotation.ravel()]
        if not np.isfinite(values).all() or np.abs(values).max() > 1e5:
            raise ValueError("Not a camera")
        if not 50 <= view.focal <= 10000 or not 0.01 <= view.position[2] <= 100:
            raise ValueError("The camera must be above the grid")
        if not np.allclose(view.rotation @ view.rotation.T, np.eye(3), atol=1e-3):
            raise ValueError("Not a rotation")
        return view

    def scaled(self, scale: float) -> "View":
        # Pixel centres are whole numbers, so the picture starts at -0.5.
        return replace(
            self, focal=self.focal * scale, middle=(self.middle + 0.5) * scale - 0.5
        )

    def plane(self, height: float) -> np.ndarray:
        """Homography from grid x, y at a height to pixels."""
        camera = np.array(
            [[self.focal, 0, self.middle[0]], [0, self.focal, self.middle[1]], [0, 0, 1]]
        )
        shift = np.array([[1, 0, -self.position[0]], [0, 1, -self.position[1]], [0, 0, 0]])
        shift[2, 2] = height - self.position[2]
        return camera @ self.rotation.T @ shift


def _between(first: View, second: View, height: float) -> np.ndarray:
    return second.plane(height) @ np.linalg.inv(first.plane(height))


def _move(points: np.ndarray, homography: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(points[None].astype(float), homography)[0]


def _trial_heights(first: View, second: View) -> np.ndarray:
    """Heights that move a spot in the second picture by about STEP_PIXELS each time."""
    low, high = LOWEST, HIGHEST * min(first.position[2], second.position[2])
    camera = first.position[2]
    ends = 1 / (camera - low), 1 / (camera - high)
    baseline = np.linalg.norm(first.position - second.position)
    steps = int(np.ceil(second.focal * baseline * (ends[1] - ends[0]) / STEP_PIXELS)) + 1
    return camera - 1 / np.linspace(*ends, int(np.clip(steps, 8, MAX_STEPS)))


def _scores(pictures, views, heights, points) -> tuple[np.ndarray, np.ndarray]:
    """How well each point matches at each height, from -1 to 1, and each point's contrast."""
    # Only the part of the first picture around the points is needed.
    half = WINDOW // 2 + 1
    left, top = np.maximum(np.floor(points.min(axis=0)).astype(int) - half, 0)
    right, bottom = np.ceil(points.max(axis=0)).astype(int) + half + 1
    first = pictures[0][top:bottom, left:right].astype(np.float32)
    size = first.shape[::-1]
    back = np.array([[1, 0, left], [0, 1, top], [0, 0, 1]], float)
    at = (points - [left, top]).astype(np.float32)

    def blur(image):
        return cv2.boxFilter(image, cv2.CV_32F, (WINDOW, WINDOW), borderType=cv2.BORDER_REFLECT)

    def sample(image):
        return cv2.remap(image, at[:, :1], at[:, 1:], cv2.INTER_LINEAR)[:, 0]

    mean = blur(first)
    variance = blur(first * first) - mean**2
    scores = np.full((len(heights), len(points)), -1, np.float32)
    limits = np.array(pictures[1].shape[::-1]) - 1 - half
    second = pictures[1].astype(np.float32)
    for index, trial in enumerate(heights):
        if is_abandoned.get()():
            raise Abandoned
        homography = _between(*views, trial)
        seen = _move(points, homography)
        inside = ((seen >= half) & (seen <= limits)).all(axis=1)
        if not inside.any():
            continue
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        warped = cv2.warpPerspective(second, homography @ back, size, flags=flags)
        other = blur(warped)
        spread = np.maximum(blur(warped * warped) - other**2, 1.0)
        shared = blur(first * warped) - mean * other
        score = sample(shared / np.sqrt(np.maximum(variance, 1.0) * spread))
        scores[index, inside] = score[inside]
    return scores, np.sqrt(np.maximum(sample(variance), 0))


def _patch_scores(pictures, views, heights, points) -> tuple[np.ndarray, np.ndarray]:
    """The same as _scores, but much faster for a few points that are far apart."""
    half = WINDOW // 2
    steps = np.arange(-half, half + 1)
    patch = np.stack(np.meshgrid(steps, steps), axis=-1).reshape(-1, 2)
    moves = np.array([_between(*views, height) for height in heights])
    limits = np.array(pictures[1].shape[::-1]) - 1 - half - 1
    scores = np.full((len(heights), len(points)), -1, np.float32)
    contrast = np.zeros(len(points))

    def sample(picture, places):
        places = places.astype(np.float32)
        return cv2.remap(picture, places[..., 0], places[..., 1], cv2.INTER_LINEAR).astype(float)

    for index, point in enumerate(points):
        places = point + patch
        first = sample(pictures[0], places[None])[0]
        contrast[index] = first.std()
        first -= first.mean()
        seen = np.c_[places, np.ones(len(places))] @ moves.transpose(0, 2, 1)
        seen = seen[..., :2] / seen[..., 2:]
        middle = seen[:, len(patch) // 2]
        inside = ((middle > half) & (middle <= limits)).all(axis=1)
        if not inside.any():
            continue
        second = sample(pictures[1], seen[inside])
        second -= second.mean(axis=1, keepdims=True)
        spread = np.maximum((second**2).mean(axis=1), 1.0) * max(contrast[index] ** 2, 1.0)
        scores[inside, index] = (second @ first) / len(patch) / np.sqrt(spread)
    return scores, contrast


def _measure(pictures, views, points, score=_scores) -> list[dict | None]:
    """The height and matching pixel of each point, or None where there is no clear match."""
    heights = _trial_heights(*views)
    scores, contrast = score(pictures, views, heights, points)
    results = []
    for index, point in enumerate(points):
        column = scores[:, index]
        best = int(np.argmax(column))
        score = float(column[best])
        results.append(None)
        if score < MIN_SCORE or contrast[index] < MIN_CONTRAST or not 0 < best < len(column) - 1:
            continue
        near = np.abs(np.arange(len(column)) - best) * STEP_PIXELS <= RIVAL_PIXELS
        if column[~near].max(initial=-1) > score - MIN_LEAD:
            continue
        good = np.flatnonzero(near & (column > score - 0.03))
        if np.ptp(good) * STEP_PIXELS > MAX_SPREAD_PIXELS:
            continue
        before, after = column[best - 1], column[best + 1]
        bend = before - 2 * score + after
        offset = 0.5 * (before - after) / bend if bend < 0 and min(before, after) > -1 else 0.0
        height = float(np.interp(best + offset, np.arange(len(heights)), heights))
        seen = _move(point[None], _between(*views, height))[0]
        results[-1] = {
            "pixels": [point.round(2).tolist(), seen.round(2).tolist()],
            "height": height,
            "score": round(score, 3),
        }
    return results


def _grays(pictures) -> list[np.ndarray]:
    return [cv2.GaussianBlur(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY), (3, 3), 0) for p in pictures]


def _confirmed(grays, views, spots: list[dict], score=None) -> list[dict]:
    """The spots that also match backwards: a wrong match rarely leads back to its start."""
    there = np.array([spot["pixels"][1] for spot in spots])
    back = _measure(grays[::-1], views[::-1], there, score or _scores)
    return [
        spot
        for spot, other in zip(spots, back)
        if other
        and np.linalg.norm(np.subtract(other["pixels"][1], spot["pixels"][0])) < RETURN_PIXELS
    ]


def _detail(gray: np.ndarray, quality: float, mask: np.ndarray | None = None) -> np.ndarray:
    found = cv2.goodFeaturesToTrack(gray, MAX_SPOTS, quality, SPOT_SPACING, mask=mask)
    return np.empty((0, 2)) if found is None else found[:, 0].astype(float)


def find_spots(pictures: list[np.ndarray], views: list[View], near=None) -> list[dict]:
    """Match spots between two pictures (BGR).

    Without near, return every spot that can be measured. With near, a pixel in the first
    picture, return the spot there or the closest one with enough detail, or nothing.
    """
    if near is None:
        scales = [min(1.0, MAX_SEARCH_SIDE / max(p.shape[:2])) for p in pictures]
        if min(scales) < 1:
            small = [
                cv2.resize(p, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                for p, scale in zip(pictures, scales)
            ]
            spots = find_spots(small, [v.scaled(scale) for v, scale in zip(views, scales)])
            for spot in spots:
                spot["pixels"] = [
                    [round((value + 0.5) / scale - 0.5, 2) for value in pixel]
                    for pixel, scale in zip(spot["pixels"], scales)
                ]
            return spots
    grays = _grays(pictures)
    height, width = grays[0].shape
    if near is None:
        points = _detail(grays[0], 0.004)
    else:
        near = np.array(near, float)
        x, y = near.round().astype(int)
        mask = np.zeros_like(grays[0])
        cv2.circle(mask, (int(x), int(y)), REACH, 255, -1)
        around = _detail(grays[0], 0.05, mask)
        around = around[np.argsort(np.linalg.norm(around - near, axis=1))]
        points = np.vstack([near, around])
    edge = WINDOW // 2
    inside = (points >= edge) & (points <= [width - 1 - edge, height - 1 - edge])
    points = points[inside.all(axis=1)]
    if not len(points):
        return []
    spots = [spot for spot in _measure(grays, views, points) if spot]
    if not spots:
        return []
    spots = _confirmed(grays, views, spots)
    return spots if near is None else spots[:1]


def track_spots(pictures: list[np.ndarray], views: list[View], points) -> list[dict | None]:
    """Match exactly these pixels of the first picture, or None for each that has no match."""
    grays = _grays(pictures)
    points = np.asarray(points, float).reshape(-1, 2)
    edge = WINDOW // 2
    inside = (points >= edge) & (points <= np.array(grays[0].shape[::-1]) - 1 - edge)
    found = [None] * len(points)
    for index in np.flatnonzero(inside.all(axis=1)):
        spots = [spot for spot in _measure(grays, views, points[[index]], _patch_scores) if spot]
        if spots:
            found[index] = next(iter(_confirmed(grays, views, spots, _patch_scores)), None)
    return found
