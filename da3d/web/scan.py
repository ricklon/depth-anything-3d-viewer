"""A height for every pixel of one object, from two pictures of it on a grid."""

import cv2
import numpy as np

from da3d.web.match import MAX_SEARCH_SIDE, View, _between, find_spots

WINDOW = 7  # Pixels across the patch that is compared.
STEP_PIXELS = 0.5
LOWEST = -0.01  # Metres.
HIGHEST = 0.7  # Times the height of the lower camera.
MAX_STEPS = 200
NOISE = 4.0  # Grey levels squared; keeps plain areas from matching anything.
SMALL_CHANGE, BIG_CHANGE = 0.05, 0.6  # Costs of a height differing from its neighbour's.
MAX_COST = 0.5  # A pixel that matches worse than this only follows its neighbours.
AGREE_PIXELS = 0.75  # How closely matching back must give the same height.
MIN_RAISED = 0.002  # Metres above the grid.
RAISED_PIXELS = 0.6
EDGE = 7  # Pixels either side of the rough outline where colour decides.
GAP = 9  # Pixels. Smaller plain places on an object are bridged.
NECK = 6  # Pixels. Parts joined by less than twice this are separate objects.
RIM = 4  # Pixels inside the outline that see a mixture of the object and the grid.
MIN_AREA = 150  # Pixels.
MIN_MEASURED = 0.2


class ScanError(ValueError):
    """The object could not be scanned; the message is for the user."""


def _costs(pictures, views, heights) -> np.ndarray:
    """How badly every pixel of the first picture matches at each height, from 0 to 2."""
    first, second = pictures

    def blur(image):
        return cv2.boxFilter(image, -1, (WINDOW, WINDOW), borderType=cv2.BORDER_REFLECT)

    mean = blur(first)
    variance = np.maximum(blur(first * first) - mean**2, 0) + NOISE
    costs = np.empty((*first.shape, len(heights)), np.float32)
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    kernel = np.ones((WINDOW, WINDOW), np.uint8)
    for index, height in enumerate(heights):
        homography = _between(*views, height)
        size = first.shape[::-1]
        warped = cv2.warpPerspective(second, homography, size, flags=flags, borderValue=-1e4)
        outside = warped < 0
        warped[outside] = 0
        other = blur(warped)
        spread = np.maximum(blur(warped * warped) - other**2, 0) + NOISE
        cost = 1 - (blur(first * warped) - mean * other) / np.sqrt(variance * spread)
        cost[cv2.dilate(outside.astype(np.uint8), kernel) > 0] = 1
        costs[..., index] = cost
    return costs


def _smooth_costs(costs: np.ndarray) -> np.ndarray:
    """Semi-global matching: let each pixel's neighbours in 8 directions support its height."""
    total = np.zeros_like(costs)

    def sweep(costs, total, sideways):
        line = costs[0].copy()
        total[0] += line
        for index in range(1, len(costs)):
            if sideways:
                line = np.roll(line, sideways, axis=0)
                line[0 if sideways > 0 else -1] = 0
            lowest = line.min(axis=1, keepdims=True)
            near = np.full_like(line, np.inf)
            near[:, 1:] = line[:, :-1]
            near[:, :-1] = np.minimum(near[:, :-1], line[:, 1:])
            best = np.minimum(np.minimum(line, near + SMALL_CHANGE), lowest + BIG_CHANGE)
            line = costs[index] + best - lowest
            total[index] += line

    for flip in (slice(None), slice(None, None, -1)):
        for sideways in (0, 1, -1):
            sweep(costs[flip], total[flip], sideways)
        sweep(costs.swapaxes(0, 1)[flip], total.swapaxes(0, 1)[flip], 0)
    return total


def _height_map(pictures, views, heights) -> tuple[np.ndarray, np.ndarray]:
    """Every pixel's height, and whether its own surroundings support it."""
    costs = _costs(pictures, views, heights)
    total = _smooth_costs(costs)
    best = np.clip(total.argmin(axis=2), 1, len(heights) - 2)

    def at(offset):
        return np.take_along_axis(total, (best + offset)[..., None], axis=2)[..., 0]

    before, middle, after = at(-1), at(0), at(1)
    bend = np.maximum(before - 2 * middle + after, 1e-6)
    offset = np.clip(0.5 * (before - after) / bend, -0.5, 0.5)
    own = np.take_along_axis(costs, best[..., None], axis=2)[..., 0]
    return np.interp(best + offset, np.arange(len(heights)), heights), own < MAX_COST


def _lift(view: View, heights: np.ndarray) -> np.ndarray:
    """The place on the grid, x y z, seen by every pixel."""
    rows, columns = np.mgrid[: heights.shape[0], : heights.shape[1]]
    rays = np.dstack(
        [(columns - view.middle[0]) / view.focal, (rows - view.middle[1]) / view.focal,
         np.ones(heights.shape)]
    ) @ view.rotation.T
    return view.position + rays * ((heights - view.position[2]) / rays[..., 2])[..., None]


def _see(view: View, places: np.ndarray) -> np.ndarray:
    local = (places - view.position) @ view.rotation
    return local[..., :2] / local[..., 2:] * view.focal + view.middle


def _largest(mask: np.ndarray) -> np.ndarray | None:
    """The outline around the biggest part of a mask."""
    found, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(found, key=cv2.contourArea, default=None)


def _fill(shape, outline) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(outline).astype(np.int32)], 1)
    return mask > 0


def _part_at(mask: np.ndarray, at, reach: int) -> np.ndarray | None:
    """The connected part of a mask at a pixel, without holes."""
    _, labels = cv2.connectedComponents(mask)
    x, y = np.round(at).astype(int)
    around = labels[max(0, y - reach) : y + reach + 1, max(0, x - reach) : x + reach + 1]
    around = around[around > 0]
    if not len(around):
        return None
    part = _largest(labels == np.bincount(around).argmax())
    return _fill(mask.shape, part[:, 0]).astype(np.uint8)


def _find_object(picture, heights, agreed, at, raised) -> np.ndarray:
    """The raised object at a pixel: height finds it, then colour sharpens its edge."""
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    level = cv2.medianBlur(heights.astype(np.float32), 5)
    # Plain areas get random heights, so only use those that both pictures support.
    high = ((level > raised) & agreed).astype(np.uint8)
    high = cv2.morphologyEx(high, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (GAP, GAP)))
    high = cv2.morphologyEx(high, cv2.MORPH_OPEN, disc)
    rough = _part_at(high, at, 4)
    if rough is None:
        raise ScanError(
            "Nothing raised was found there. Click the middle of the object, or trace it by hand."
        )
    # Objects that almost touch are joined only by a narrow bridge.
    neck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * NECK + 1, 2 * NECK + 1))
    core = _part_at(cv2.erode(rough, neck), at, 2 * NECK)
    if core is not None:
        rough &= cv2.dilate(core, neck)
    if rough.sum() < MIN_AREA:
        raise ScanError("That is too small to scan. Move the camera closer, or trace it by hand.")
    band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * EDGE + 1, 2 * EDGE + 1))
    inner, outer = cv2.erode(rough, band), cv2.dilate(rough, band)
    if inner.sum() < MIN_AREA:
        return rough > 0
    # Compare with the colours close by, not with the whole desk.
    near = cv2.dilate(outer, np.ones((41, 41), np.uint8))
    left, top, width, height = cv2.boundingRect(near)
    part = np.s_[top : top + height, left : left + width]
    marks = np.where(rough > 0, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    marks[inner > 0] = cv2.GC_FGD
    marks[outer == 0] = cv2.GC_BGD
    marks = marks[part].copy()
    cv2.setRNGSeed(0)
    cv2.grabCut(picture[part].copy(), marks, None, np.zeros((1, 65)), np.zeros((1, 65)), 4,
                cv2.GC_INIT_WITH_MASK)
    sharp = np.zeros_like(rough)
    sharp[part] = marks & 1
    sharp = cv2.morphologyEx(sharp, cv2.MORPH_OPEN, disc)
    outline = _largest(sharp)
    return rough > 0 if outline is None else _fill(high.shape, outline[:, 0])


def _complete(heights, good, step) -> np.ndarray:
    """Heights for a whole object from its good pixels, smoothed by less than a step."""
    total = np.where(good, heights, 0).astype(np.float32)
    weight = good.astype(np.float32)
    filled = np.zeros_like(total)
    missing = np.ones(total.shape, bool)
    for size in (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0):
        below = cv2.GaussianBlur(weight, (0, 0), size)
        ready = missing & (below > 0.15)
        filled[ready] = (cv2.GaussianBlur(total, (0, 0), size) / np.maximum(below, 1e-6))[ready]
        missing &= ~ready
    filled[missing] = np.median(heights[good])
    return cv2.bilateralFilter(filled, 0, step, 4)


def scan_object(pictures, views, at=None, outline=None) -> dict:
    """Measure the object at a pixel of the first picture (BGR), or inside an outline.

    Returns its outline, and heights in metres for the box of pixels around it: NaN outside
    the object, with "measured" False where a height was filled in from around it.
    """
    full = pictures[0].shape[:2]
    scales = [min(1.0, MAX_SEARCH_SIDE / max(p.shape[:2])) for p in pictures]
    pictures = [
        cv2.resize(p, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else p
        for p, s in zip(pictures, scales)
    ]
    views = [view.scaled(scale) for view, scale in zip(views, scales)]
    scale = scales[0]

    spots = find_spots(pictures, views)
    lowest_camera = min(view.position[2] for view in views)
    tall = np.percentile([spot["height"] for spot in spots], 99.5) if spots else 0.05
    top = min(HIGHEST * lowest_camera, max(0.03, 1.3 * tall + 0.01))
    camera = views[0].position[2]
    baseline = np.linalg.norm(views[0].position - views[1].position)
    ends = 1 / (camera - LOWEST), 1 / (camera - top)
    steps = int(np.ceil(views[1].focal * baseline * (ends[1] - ends[0]) / STEP_PIXELS)) + 1
    trials = camera - 1 / np.linspace(*ends, int(np.clip(steps, 8, MAX_STEPS)))
    pixel = camera**2 / (views[1].focal * baseline)  # Metres of height per pixel of movement.

    grays = [
        cv2.GaussianBlur(cv2.cvtColor(p, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
        for p in pictures
    ]
    heights, seen_well = _height_map(grays, views, trials)
    other, _ = _height_map(grays[::-1], views[::-1], trials)
    seen = _see(views[1], _lift(views[0], heights)).astype(np.float32)
    back = cv2.remap(other.astype(np.float32), seen, None, cv2.INTER_NEAREST, borderValue=-9)
    agreed = seen_well & (np.abs(back - heights) < AGREE_PIXELS * pixel)

    if outline is None:
        at = (np.asarray(at, float) + 0.5) * scale - 0.5
        raised = max(MIN_RAISED, RAISED_PIXELS * pixel)
        mask = _find_object(pictures[0], heights, agreed, at, raised)
    else:
        mask = _fill(heights.shape, (np.asarray(outline, float) + 0.5) * scale - 0.5)
        # Nothing is known about what only the first picture shows.
        both = np.full(grays[1].shape, 255, np.uint8)
        flags = cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
        mask &= cv2.warpPerspective(both, _between(*views, 0.0), mask.shape[::-1], flags=flags) > 0
    if mask.sum() < MIN_AREA:
        raise ScanError("That outline is too small to scan.")
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RIM + 1, 2 * RIM + 1))
    good = agreed & (cv2.erode(mask.astype(np.uint8), disc) > 0)
    # Wrong matches stand far from everything around them.
    level = cv2.medianBlur(heights.astype(np.float32), 5)
    good &= np.abs(heights - level) < 1.5 * pixel
    if good.sum() < MIN_MEASURED * mask.sum():
        raise ScanError(
            "Too little of that object matches between the pictures. It may be too plain or shiny: "
            "add some tape or pen marks and take both pictures again."
        )
    filled = _complete(heights, good, pixel)
    contour = _largest(mask)[:, 0].astype(float)
    inside = _lift(views[0], filled)[mask]
    _, size, _ = cv2.minAreaRect(inside[:, :2].astype(np.float32))
    # That is between the middles of the outer pixels; add their halves.
    size = np.array(size) + (camera - np.median(filled[mask])) / views[0].focal

    if scale < 1:
        filled = cv2.resize(filled, full[::-1], interpolation=cv2.INTER_LINEAR)
        mask, good = (
            cv2.resize(m.astype(np.uint8), full[::-1], interpolation=cv2.INTER_NEAREST) > 0
            for m in (mask, good)
        )
        contour = (contour + 0.5) / scale - 0.5
    left, top_row, width, height = cv2.boundingRect(mask.astype(np.uint8))
    part = np.s_[top_row : top_row + height, left : left + width]
    simple = cv2.approxPolyDP(contour.astype(np.float32)[:, None], 0.7, True)[:, 0]
    return {
        "outline": simple.round(2).tolist(),
        "corner": [left, top_row],
        "heights": np.where(mask, filled, np.nan)[part],
        "measured": good[part],
        "size": sorted((float(side) for side in size), reverse=True),
        "pixel": float(pixel),
    }
