"""Lithophanes in two pieces: a white panel with a raised picture, and a colour sheet behind it.

The panel is as thick as the picture is dark, and its front follows the depth, so it is a relief in
daylight and a photo when lit. It is printed standing. The sheet mixes colours from thin layers of
cyan, magenta and yellow, which only works lying flat, so it is a piece of its own.
"""

import io
import zipfile

import cv2
import numpy as np
from scipy.spatial import cKDTree

from da3d.web.threemf import Part, Solid, Thing, boxes, slab, write_3mf

SIZES = {"full": (144.0, 108.0), "small": (72.0, 54.0)}  # Millimetres, long side first.
NOZZLES = {  # Millimetres: between points of the panel, across a colour cell, and the panel's layers.
    0.4: (0.4, 0.8, 0.16),
    0.2: (0.3, 0.4, 0.1),
}
RELIEFS = (1.5, 3.0, 5.0)
BED = 270.0
BORDER = 3.0
THIN, THICK = 0.8, 3.0
LAYER = 0.08
BASE = 0.28  # White under the colours. It ends well inside a layer for a first layer of 0.1 or 0.2.
MOST_STEPS = 12  # Layers of one colour.
MOST_LAYERS = 16  # Layers of all colours in one place.
WHITE_ABSORBS = 0.94  # Per millimetre: Polymaker's white passes about 5% of the light at 3.2 mm.
DARKEST = 0.03  # No filament blocks a colour of light completely.
# Polymaker's published colours, taken as what a full measure of each looks like with light behind.
INKS = {"Cyan": "#08ABFB", "Magenta": "#D93B90", "Yellow": "#F9ED3D"}
WHITE = 4  # Filaments are numbered in the order above, then white.

SHEET_SETTINGS = {
    "layer_height": LAYER, "sparse_infill_density": "100%", "sparse_infill_pattern": "rectilinear",
    "wall_loops": 1, "enable_support": 0, "brim_type": "no_brim",
}
PANEL_SETTINGS = {
    "sparse_infill_density": "100%", "sparse_infill_pattern": "rectilinear", "wall_loops": 2,
    "enable_support": 0, "brim_type": "outer_only", "brim_width": 8, "seam_position": "back",
}


def _to_light(picture: np.ndarray) -> np.ndarray:
    """Amounts of light from sRGB between 0 and 1."""
    return np.where(picture <= 0.04045, picture / 12.92, ((picture + 0.055) / 1.055) ** 2.4)


def _to_picture(light: np.ndarray) -> np.ndarray:
    light = np.clip(light, 0, 1)
    return np.where(light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055)


def _lab(light: np.ndarray) -> np.ndarray:
    """Colours as eyes compare them, from rows of red, green and blue light."""
    return cv2.cvtColor(_to_picture(light).astype(np.float32)[None], cv2.COLOR_RGB2LAB)[0]


def _brightest_is_one(light: np.ndarray) -> np.ndarray:
    """Only the colour: the panel takes care of the brightness."""
    light = light + 0.02  # Nearly black has no reliable colour.
    return light / light.max(axis=-1, keepdims=True)


def _crop(image: np.ndarray, width: float, height: float) -> np.ndarray:
    """The largest middle part with the shape of width to height."""
    rows, columns = image.shape[:2]
    scale = min(columns / width, rows / height)
    across, down = max(1, round(width * scale)), max(1, round(height * scale))
    left, top = (columns - across) // 2, (rows - down) // 2
    return image[top : top + down, left : left + across]


def _rectangles(labels: np.ndarray) -> list[tuple[int, int, int, int, int]]:
    """Cover equal labels above 0 with rectangles: row, column, end row, end column, label."""
    done, going = [], {}
    for row, line in enumerate(np.vstack([labels, np.zeros_like(labels[:1])])):
        ends = np.flatnonzero(np.diff(line, prepend=0, append=0))
        runs = {
            (left, right, int(line[left])) for left, right in zip(ends[:-1].tolist(), ends[1:].tolist())
            if line[left] > 0
        }
        for run in going.keys() - runs:
            left, right, label = run
            done.append((going.pop(run), left, row, right, label))
        for run in runs - going.keys():
            going[run] = row
    return sorted(done)


def _rim(width: float, height: float, side: float, top: float) -> list:
    """A white base with a raised rim, which keeps a thin sheet stiff."""
    return [
        (0, 0, 0, width, height, BASE),
        (0, 0, BASE, width, side, top), (0, height - side, BASE, width, height, top),
        (0, side, BASE, side, height - side, top),
        (width - side, side, BASE, width, height - side, top),
    ]


def _ink_parts(counts: np.ndarray, cell: tuple[float, float], corner: tuple[float, float]) -> list:
    """Stacks of cyan, then magenta, then yellow. counts is rows x columns x 3, in layers."""
    ends = counts.cumsum(axis=2)
    parts = []
    for number, name in enumerate(INKS):
        low, high = ends[..., number] - counts[..., number], ends[..., number]
        labels = np.where(high > low, low * 1000 + high, 0)
        spans = [
            (corner[0] + left * cell[0], corner[1] + (len(counts) - below) * cell[1],
             BASE + label // 1000 * LAYER, corner[0] + right * cell[0],
             corner[1] + (len(counts) - row) * cell[1], BASE + label % 1000 * LAYER)
            for row, left, below, right, label in _rectangles(labels)
        ]
        if spans:
            parts.append(Part(name, number + 1, boxes(spans)))
    return parts


class Lithophane:
    """The shapes of both pieces. near is 0 for the farthest and 1 for the nearest places."""

    def __init__(self, picture: np.ndarray, near: np.ndarray, size="full", nozzle=0.4, relief=3.0,
                 steps=(10, 10, 10)):
        self.step, cell, self.panel_layer = NOZZLES[nozzle]
        long, short = SIZES[size]
        upright = picture.shape[0] > picture.shape[1]
        self.width, self.height = (short, long) if upright else (long, short)
        inner = self.width - 2 * BORDER, self.height - 2 * BORDER
        self.edge = round(BORDER / self.step)
        self.columns, self.rows = [round(side / self.step) + 1 for side in (self.width, self.height)]
        points = self.columns - 2 * self.edge, self.rows - 2 * self.edge
        cells = [round(side / cell) for side in inner]
        self.cell = inner[0] / cells[0], inner[1] / cells[1]

        photo = _crop(picture, *inner).astype(np.float32)[..., ::-1] / 255
        sharp = cv2.resize(photo, points, interpolation=cv2.INTER_AREA)
        light = cv2.cvtColor(sharp, cv2.COLOR_RGB2LAB)[..., 0] / 100
        low, high = np.percentile(light, (1, 99))
        light = np.clip((light - low) / max(high - low, 0.05), 0, 1)

        self.raised = self._raise(_crop(near, *inner), points, relief)
        self.counts = self._mix(cv2.resize(photo, cells, interpolation=cv2.INTER_AREA), steps)
        colour = self.colour_of(self.counts, steps)
        # Light spreads on its way to the panel and inside it, so the colours reach the front soft.
        gap = float((self.raised + (THICK - THIN) * light).mean()) + THICK / 4
        self.colour = cv2.GaussianBlur(
            cv2.resize(colour, points, interpolation=cv2.INTER_NEAREST), (0, 0), 0.85 * gap / self.step
        )
        # Where the colours take light away, the panel gives it back by being thinner.
        lost = -np.log(self.colour @ (0.2126, 0.7152, 0.0722))
        dark = THIN + (THICK - THIN) * (1 - light) - (lost - lost.min()) / WHITE_ABSORBS
        self.thickness = np.clip(dark, THIN, THICK).astype(np.float32)

    def _raise(self, near: np.ndarray, points, relief: float) -> np.ndarray:
        """Millimetres that the front stands out. Printed standing, it may lean out 45 degrees."""
        shape = cv2.resize(near.astype(np.float32), points, interpolation=cv2.INTER_AREA)
        shape = cv2.GaussianBlur(shape, (0, 0), 0.4 / self.step)
        low, high = np.percentile(shape, (2, 98))
        shape = np.clip((shape - low) / max(high - low, 1e-6), 0, 1) * relief
        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        for _ in range(int(relief / self.step) + 1):
            shape = np.maximum(shape, cv2.dilate(shape, cross) - self.step)
        row, column = np.ogrid[: points[1], : points[0]]
        to_side = np.minimum(
            np.minimum(row, points[1] - 1 - row), np.minimum(column, points[0] - 1 - column)
        )
        return np.minimum(shape, to_side * self.step).astype(np.float32)

    @staticmethod
    def colour_of(counts: np.ndarray, steps) -> np.ndarray:
        """Light that passes each stack of layers; steps are how many make each colour full."""
        inks = np.array([[int(code[i : i + 2], 16) for i in (1, 3, 5)] for code in INKS.values()]) / 255
        absorbs = -np.log(np.maximum(_to_light(inks), DARKEST)) / np.array(steps)[:, None]
        return np.exp(-(counts @ absorbs)).astype(np.float32)

    def _mix(self, photo: np.ndarray, steps) -> np.ndarray:
        """Layers of each colour in each cell. Two colours make any hue; a third only makes grey."""
        every = np.stack(np.meshgrid(*[np.arange(MOST_STEPS + 1)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
        choices = every[
            (every <= steps).all(axis=1) & (every.min(axis=1) == 0) & (every.sum(axis=1) <= MOST_LAYERS)
        ]
        wanted = _brightest_is_one(_to_light(cv2.GaussianBlur(photo, (0, 0), 0.7))).reshape(-1, 3)
        possible = _brightest_is_one(self.colour_of(choices, steps))
        _, best = cKDTree(_lab(possible)).query(_lab(wanted))
        return choices[best].reshape(*photo.shape[:2], 3)

    def panel(self) -> Solid:
        """The white panel, standing with its front to the viewer."""
        front = np.pad(self.raised, self.edge) + THICK
        back = front - np.pad(self.thickness, self.edge, constant_values=THICK)
        across = np.linspace(0, self.width, self.columns, dtype=np.float32)
        up = np.linspace(self.height, 0, self.rows, dtype=np.float32)
        x, z = np.meshgrid(across, up)
        deep = front.max()
        return slab(np.dstack([x, deep - front, z]), np.dstack([x, deep - back, z]))

    def sheet(self) -> list[Part]:
        """The parts of the colour sheet, face up. Its rim matches the panel's border."""
        top = BASE + max(int(self.counts.sum(axis=2).max()), 6) * LAYER
        return [
            *_ink_parts(self.counts, self.cell, (BORDER, BORDER)),
            Part("White", WHITE, boxes(_rim(self.width, self.height, BORDER, top))),
        ]

    def preview(self) -> np.ndarray:
        """How it should look: lit on the left, in daylight on the right."""
        lit = self.colour * np.exp(-WHITE_ABSORBS * (self.thickness - THIN))[..., None]
        lit = _to_picture(lit / np.percentile(lit.max(axis=2), 99.5))
        down, right = np.gradient(self.raised, self.step)
        # Lit from the upper left; flat places are a light grey.
        shade = (0.75 + 0.45 * down + 0.45 * right) / np.sqrt(1 + down**2 + right**2)
        plain = np.repeat(np.clip(shade, 0, 1)[..., None], 3, axis=2)
        gap = np.zeros((len(lit), 10, 3))
        both = np.hstack([lit, gap, plain])[..., ::-1]
        return (np.clip(both, 0, 1) * 255).astype(np.uint8)


def test_card() -> list[Part]:
    """Steps of 1 to 12 layers of each colour, to see with light behind how many make it full."""
    side, cell = 10.0, 9.0
    counts = np.zeros((3, MOST_STEPS, 3), dtype=int)
    for number in range(3):
        counts[number, :, number] = np.arange(1, MOST_STEPS + 1)
    width, height = MOST_STEPS * cell + 2 * side, 3 * cell + 2 * side
    top = BASE + 8 * LAYER
    # The step's number stands above it, in the rim.
    fine = 0.25
    mask = np.zeros((round(side / fine), round(width / fine)), np.uint8)
    for step in range(1, MOST_STEPS + 1):
        text = str(step)
        (wide, high), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 3)
        middle = (side + (step - 0.5) * cell) / fine
        cv2.putText(
            mask, text, (round(middle - wide / 2), (len(mask) + high) // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, 1, 3,
        )
    digits = [
        (left * fine, height - below * fine, top, right * fine, height - row * fine, top + 6 * LAYER)
        for row, left, below, right, _ in _rectangles(mask.astype(int))
    ]
    white = boxes([*_rim(width, height, side, top), *digits])
    return [*_ink_parts(counts, (cell, cell), (side, side)), Part("White", WHITE, white)]


def _guide(made: Lithophane, nozzle: float, steps) -> str:
    size = f"{made.width:g} x {made.height:g} mm"
    return f"""LITHOPHANE, {size}, {nozzle:g} mm nozzle
Made by Depth Anything 3D.

1 White panel.3mf    Raised picture. Printed standing, in white only.
2 Colour sheet.3mf   Goes behind the panel. Printed flat, in four colours.
3 Test card.3mf      Print this once, to set the colours for your filament.
Preview.jpg          Lit on the left, in daylight on the right. An estimate.

FILAMENTS
Tool head 1 cyan, 2 magenta, 3 yellow, 4 white.

IN ORCA
1. Choose your printer with its {nozzle:g} mm nozzle, the process "0.08mm Standard" and your four
   filaments in the order above.
2. File > Open Project, and choose one of the 3MF files. Open it as a project, not as geometry
   only: the pieces carry their own layer height and 100% infill.
3. Check that the parts are named Cyan, Magenta, Yellow and White with filaments 1 to 4.
4. Slice and print. Do not scale it and do not turn the panel down: the thickness makes the picture.

FIRST TIME
Print the test card and hold it in front of the light. For each colour, find the first step that is
as strong as you want its full colour. Enter the three numbers in the app and make the files again.
These files used cyan {steps[0]}, magenta {steps[1]}, yellow {steps[2]}.

PUT TOGETHER
Light, then the colour sheet with its colours facing you, then the panel with its raised side facing
you. The edges line up. Hold them with tape or a frame.
"""


def make_files(picture, near, size="full", nozzle=0.4, relief=3.0, steps=(10, 10, 10)) -> bytes:
    """A zip of both pieces and a test card as 3MF, with a preview and a guide."""
    made = Lithophane(picture, near, size, nozzle, relief, steps)
    panel = Thing("White panel", [Part("White", WHITE, made.panel())],
                  {"layer_height": made.panel_layer, **PANEL_SETTINGS})
    files = {
        "1 White panel.3mf": write_3mf(panel, BED / 2),
        "2 Colour sheet.3mf": write_3mf(Thing("Colour sheet", made.sheet(), SHEET_SETTINGS), BED / 2),
        "3 Test card.3mf": write_3mf(Thing("Test card", test_card(), SHEET_SETTINGS), BED / 2),
        "Preview.jpg": preview_jpeg(made),
        "Read me.txt": _guide(made, nozzle, steps).replace("\n", "\r\n"),
    }
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as bundle:
        for name, content in files.items():
            bundle.writestr(name, content)
    return archive.getvalue()


def preview_jpeg(made: Lithophane) -> bytes:
    return cv2.imencode(".jpg", made.preview(), [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
