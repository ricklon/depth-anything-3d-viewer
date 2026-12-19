"""Files made from a scanned object: maps, a photo, an outline and a 3D model, in real sizes."""

import io
import struct
import zipfile
import zlib

import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator

from da3d.web.match import View

PARTS = ("height", "normal", "photo", "outline", "model")
SMOOTHING = {"none": 0.0, "light": 1.0, "strong": 3.0}  # Millimetres.
STEPS = (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 20.0, 50.0)  # Millimetres per pixel.
MAX_POINTS = 400_000
MAX_PIXELS = 4_000_000
MAX_CORNERS = 250_000  # Of the 3D model, which keeps its file near 25 MB.
MIN_THICKNESS = 0.2  # Millimetres.
LINE_DETAIL = 0.75  # Pixels an outline may be simplified by, to lose the steps between them.


def _pick_step(finest: float, area: float, most: int) -> float:
    """The smallest round step, no finer than given, that needs at most this many pixels."""
    return next((s for s in STEPS if s >= finest * 0.75 and area / s**2 <= most), STEPS[-1])


class TopView:
    """A scan seen from straight above. Lengths are in millimetres, and rows run down the picture."""

    def __init__(self, view: View, corner, heights: np.ndarray, outline, smoothing: float):
        rows, columns = np.nonzero(np.isfinite(heights))
        pixels = np.c_[columns, rows] + np.asarray(corner, float)
        inside = heights[rows, columns]
        rays = np.c_[(pixels - view.middle) / view.focal, np.ones(len(pixels))] @ view.rotation.T
        places = view.position + rays * ((inside - view.position[2]) / rays[:, 2])[:, None]
        places *= 1000
        low, high = places[:, :2].min(axis=0), places[:, :2].max(axis=0)
        footprint = 1000 * (view.position[2] - np.median(inside)) / view.focal
        self.step = _pick_step(footprint, float(np.prod(high - low)), MAX_PIXELS)
        self.left, self.top = low[0] - self.step, high[1] + self.step
        width, height = np.ceil((high - low) / self.step).astype(int) + 3

        # Every place seen, with its height and where its colour is.
        skip = int(np.ceil(np.sqrt(len(places) / MAX_POINTS)))
        use = (rows % skip == 0) & (columns % skip == 0)
        known = np.c_[places[:, 2], pixels]
        interpolate = LinearNDInterpolator(places[use, :2], known[use])
        x = self.left + np.arange(width) * self.step
        y = self.top - np.arange(height) * self.step
        values = interpolate(*np.meshgrid(x, y)).astype(np.float32)

        # The outline lies at the height of the object's edge.
        outline = np.asarray(outline, float)
        box = np.array(heights.shape[::-1]) - 1
        at = np.clip(np.round(outline - corner), 0, box).astype(int)
        filled = cv2.dilate(np.nan_to_num(heights).astype(np.float32), np.ones((3, 3)))
        edge = filled[at[:, 1], at[:, 0]]
        rays = np.c_[(outline - view.middle) / view.focal, np.ones(len(outline))] @ view.rotation.T
        edge = 1000 * (view.position + rays * ((edge - view.position[2]) / rays[:, 2])[:, None])
        mask = np.zeros((height, width), np.uint8)
        shape = np.c_[edge[:, 0] - self.left, self.top - edge[:, 1]] / self.step
        cv2.fillPoly(mask, [np.round(shape).astype(np.int32)], 1)
        mask[~np.isfinite(values[..., 0])] = 0
        found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not found or max(map(cv2.contourArea, found)) < 4:
            raise ValueError("The object is too small")
        contour = max(found, key=cv2.contourArea)
        mask[:] = 0
        cv2.drawContours(mask, [contour], -1, 1, -1)
        self.mask = (mask > 0) & np.isfinite(values[..., 0])
        self.contour = contour[:, 0].astype(float)
        self.source = np.nan_to_num(values[..., 1:], nan=-1)
        self.heights = np.where(self.mask, np.maximum(values[..., 0], 0), 0).astype(np.float32)
        if smoothing:
            weight = self.mask.astype(np.float32)
            blur = [cv2.GaussianBlur(i, (0, 0), smoothing / self.step) for i in (self.heights, weight)]
            self.heights = np.where(self.mask, blur[0] / np.maximum(blur[1], 1e-6), 0)

    def outline(self) -> np.ndarray:
        """The edge in millimetres: x to the right and y up, from the object's lower left."""
        simple = cv2.approxPolyDP(
            self.contour.astype(np.float32)[:, None], LINE_DETAIL, True
        )[:, 0]
        points = simple * [self.step, -self.step]
        return points - points.min(axis=0)


def _png(picture: np.ndarray, step: float) -> bytes:
    """A PNG that knows its real size."""
    data = cv2.imencode(".png", picture)[1].tobytes()
    per_metre = round(1000 / step)
    chunk = b"pHYs" + struct.pack(">IIB", per_metre, per_metre, 1)
    chunk = struct.pack(">I", 9) + chunk + struct.pack(">I", zlib.crc32(chunk))
    return data[:33] + chunk + data[33:]  # After the header chunk.


def height_png(top: TopView) -> tuple[bytes, float]:
    """16-bit grey, where white is the returned number of millimetres above the grid."""
    white = max(1.0, float(np.ceil(top.heights.max())))
    return _png(np.round(top.heights / white * 65535).astype(np.uint16), top.step), white


def normal_png(top: TopView) -> bytes:
    """Slopes as colours, with green pointing up the picture (OpenGL style)."""
    # Continue the surface past its edge, so that the edge is not drawn as a cliff.
    _, labels = cv2.distanceTransformWithLabels(
        (~top.mask).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    nearest = np.zeros(labels.max() + 1, np.float32)
    nearest[labels[top.mask]] = top.heights[top.mask]
    down, right = np.gradient(nearest[labels], top.step)
    normal = np.dstack([-right, down, np.ones_like(down)])
    normal /= np.linalg.norm(normal, axis=2, keepdims=True)
    normal[~top.mask] = (0, 0, 1)
    colour = np.round((normal + 1) * 127.5).astype(np.uint8)
    return _png(colour[..., ::-1], top.step)


def photo_png(top: TopView, picture: np.ndarray) -> bytes:
    seen = cv2.remap(picture, top.source.astype(np.float32), None, cv2.INTER_LINEAR)
    return _png(np.dstack([seen, top.mask.astype(np.uint8) * 255]), top.step)


def outline_svg(points: np.ndarray) -> str:
    width, height = points.max(axis=0)
    path = " L".join(f"{x:.2f},{height - y:.2f}" for x, y in points)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.2f}mm" height="{height:.2f}mm" '
        f'viewBox="0 0 {width:.2f} {height:.2f}">\n'
        f'<path d="M{path} Z" fill="none" stroke="#000" stroke-width="0.2"/>\n</svg>\n'
    )


def outline_dxf(points: np.ndarray) -> str:
    """A closed line in the oldest common DXF format; 4 means the unit is millimetres."""
    tags = [(0, "SECTION"), (2, "HEADER"), (9, "$INSUNITS"), (70, 4), (0, "ENDSEC")]
    tags += [(0, "SECTION"), (2, "ENTITIES"), (0, "POLYLINE"), (8, "outline"), (66, 1), (70, 1)]
    for x, y in points:
        tags += [(0, "VERTEX"), (8, "outline"), (10, f"{x:.3f}"), (20, f"{y:.3f}")]
    tags += [(0, "SEQEND"), (8, "outline"), (0, "ENDSEC"), (0, "EOF")]
    return "".join(f"{code}\n{value}\n" for code, value in tags)


def _solid_squares(corners: np.ndarray) -> np.ndarray:
    """Squares between four corners inside the object, without any that only touch diagonally."""
    squares = corners[:-1, :-1] & corners[1:, :-1] & corners[:-1, 1:] & corners[1:, 1:]
    while True:
        a, b, c, d = squares[:-1, :-1], squares[:-1, 1:], squares[1:, :-1], squares[1:, 1:]
        falling, rising = a & d & ~b & ~c, b & c & ~a & ~d
        if not (falling.any() or rising.any()):
            return squares
        squares[:-1, :-1][falling] = False
        squares[:-1, 1:][rising] = False


def model_triangles(top: TopView) -> np.ndarray:
    """A closed solid from the grid up to the scanned surface, as triangles of x, y, z."""
    skip = 1
    while top.mask[::skip, ::skip].sum() > MAX_CORNERS:
        skip += 1
    heights, step = top.heights[::skip, ::skip], top.step * skip
    squares = _solid_squares(top.mask[::skip, ::skip])
    if not squares.any():
        raise ValueError("The object is too small")
    rows, columns = np.indices(heights.shape)
    x, y = columns * step, (heights.shape[0] - 1 - rows) * step
    upper = np.dstack([x, y, np.maximum(heights, MIN_THICKNESS)]).astype(np.float32)
    lower = np.dstack([x, y, np.zeros_like(heights)]).astype(np.float32)

    r, c = np.nonzero(squares)
    nw, ne, sw, se = (r, c), (r, c + 1), (r + 1, c), (r + 1, c + 1)

    def faces(*corners):
        return np.stack(corners, axis=1)

    parts = [
        faces(upper[nw], upper[sw], upper[se]), faces(upper[nw], upper[se], upper[ne]),
        faces(lower[nw], lower[se], lower[sw]), faces(lower[nw], lower[ne], lower[se]),
    ]
    around = np.pad(squares, 1)
    # Walls, each with its outside to the right of the direction from one corner to the next.
    for (down, right), start, end in (
        ((-1, 0), ne, nw), ((1, 0), sw, se), ((0, -1), nw, sw), ((0, 1), se, ne),
    ):
        open_side = ~around[r + 1 + down, c + 1 + right]
        p, q = [tuple(index[open_side] for index in side) for side in (start, end)]
        parts += [faces(upper[q], upper[p], lower[p]), faces(upper[q], lower[p], lower[q])]
    triangles = np.concatenate(parts)
    return triangles - [*triangles[..., :2].min(axis=(0, 1)), 0]


def model_stl(top: TopView) -> bytes:
    triangles = model_triangles(top).astype("<f4")
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    records = np.zeros(
        len(triangles), np.dtype([("normal", "<f4", 3), ("points", "<f4", (3, 3)), ("end", "<u2")])
    )
    records["normal"], records["points"] = normals, triangles
    return b"da3d scan, millimetres".ljust(80) + struct.pack("<I", len(records)) + records.tobytes()


def export_scan(
    picture, view: View, corner, heights, outline, parts=PARTS, smoothing="light", measurements=""
) -> bytes:
    """A zip of the chosen parts. heights are in metres, NaN outside the object."""
    top = TopView(view, corner, heights, outline, SMOOTHING[smoothing])
    size = top.outline().max(axis=0)
    notes = [
        "Made by Depth Anything 3D from two pictures. All sizes are in millimetres.",
        f"Object: {size[0]:.1f} across, {size[1]:.1f} down, {top.heights.max():.1f} high.",
        f"Every PNG: 1 pixel is {top.step:g} mm, seen from straight above.",
        f"Smoothing: {smoothing} ({SMOOTHING[smoothing]:g} mm).",
        "",
    ]
    files = {}
    if "height" in parts:
        files["height_map.png"], white = height_png(top)
        notes.append(
            f"height_map.png: black is the grid (0 mm), white is {white:g} mm. "
            "It is data, not colour: in Blender choose Non-Color."
        )
    if "normal" in parts:
        files["normal_map.png"] = normal_png(top)
        notes.append("normal_map.png: OpenGL style, green up. For DirectX, invert green.")
    if "photo" in parts:
        files["photo.png"] = photo_png(top, picture)
        notes.append("photo.png: straightened photo, lined up with the maps, clear outside.")
    if "outline" in parts:
        files["outline.svg"] = outline_svg(top.outline())
        files["outline.dxf"] = outline_dxf(top.outline())
        notes.append("outline.svg, outline.dxf: the edge at real size.")
    if "model" in parts:
        files["model.stl"] = model_stl(top)
        notes.append(
            "model.stl: solid from the grid up to the scanned surface. STL has no unit; "
            "choose millimetres. Hollows underneath were not seen, so they are filled."
        )
    if measurements:
        files["measurements.csv"] = measurements
    files["README.txt"] = "\n".join(notes) + "\n"
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as bundle:
        for name, content in files.items():
            bundle.writestr(name, content)
    return archive.getvalue()
