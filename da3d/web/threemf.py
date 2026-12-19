"""3MF files for a slicer: solid parts, each with its filament, and settings that go with them."""

import io
import zipfile
from dataclasses import dataclass, field
from xml.sax.saxutils import quoteattr

import numpy as np

CORE = "http://schemas.microsoft.com/3dmanufacturing"
PACKAGE = "http://schemas.openxmlformats.org/package/2006"
HEAD = '<?xml version="1.0" encoding="UTF-8"?>\n'
TYPES = (
    f'{HEAD}<Types xmlns="{PACKAGE}/content-types">'
    f'<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    f'<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>'
    "</Types>"
)
LINKS = (
    f'{HEAD}<Relationships xmlns="{PACKAGE}/relationships"><Relationship Id="rel-1" '
    f'Target="/3D/3dmodel.model" Type="{CORE}/2013/01/3dmodel"/></Relationships>'
)
# A cube's faces, for corners numbered x + 2 y + 4 z, with the outside to the right hand.
CUBE = np.array([
    (0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4),
    (2, 6, 7), (2, 7, 3), (0, 4, 6), (0, 6, 2), (1, 3, 7), (1, 7, 5),
])


@dataclass
class Solid:
    """Corners in millimetres, and triangles as numbers of corners."""

    corners: np.ndarray
    triangles: np.ndarray


@dataclass
class Part:
    name: str
    filament: int  # Counted from 1, as slicers show them.
    solid: Solid


@dataclass
class Thing:
    """One object on the print bed. settings are the slicer's own names for what it must have."""

    name: str
    parts: list
    settings: dict = field(default_factory=dict)


def boxes(spans: np.ndarray) -> Solid:
    """Boxes given as rows of x0, y0, z0, x1, y1, z1."""
    spans = np.asarray(spans, dtype=np.float32).reshape(-1, 2, 3)
    number = np.arange(8)
    pick = np.stack([number & 1, number >> 1 & 1, number >> 2], axis=1)
    corners = spans[:, pick, np.arange(3)].reshape(-1, 3)
    return Solid(corners, (CUBE + 8 * np.arange(len(spans))[:, None, None]).reshape(-1, 3))


def slab(front: np.ndarray, back: np.ndarray) -> Solid:
    """A closed solid between two grids of points, each rows x columns x 3, seen from the front."""
    rows, columns = front.shape[:2]
    index = np.arange(rows * columns).reshape(rows, columns)
    nw, ne, sw, se = index[:-1, :-1], index[:-1, 1:], index[1:, :-1], index[1:, 1:]
    face = np.concatenate([np.dstack([nw, sw, se]), np.dstack([nw, se, ne])]).reshape(-1, 3)
    # Once round the edge, anticlockwise from the front.
    edge = np.concatenate([index[:-1, 0], index[-1, :-1], index[:0:-1, -1], index[0, :0:-1]])
    following, behind = np.roll(edge, -1), rows * columns
    sides = np.concatenate([
        np.stack([edge, edge + behind, following + behind], axis=1),
        np.stack([edge, following + behind, following], axis=1),
    ])
    corners = np.concatenate([front.reshape(-1, 3), back.reshape(-1, 3)])
    return Solid(corners, np.concatenate([face, face[:, ::-1] + behind, sides]))


def _mesh(solid: Solid) -> str:
    corners = "".join(
        f'<vertex x="{x:.3f}" y="{y:.3f}" z="{z:.3f}"/>' for x, y, z in solid.corners.tolist()
    )
    triangles = "".join(
        f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in solid.triangles.tolist()
    )
    return f"<mesh><vertices>{corners}</vertices><triangles>{triangles}</triangles></mesh>"


def _facts(values: dict) -> str:
    return "".join(f"<metadata key={quoteattr(k)} value={quoteattr(str(v))}/>" for k, v in values.items())


def write_3mf(thing: Thing, centre: float) -> bytes:
    """A file with one object in the middle of the bed; centre is half the bed's side.

    It holds no printer or filament settings, so the slicer keeps the ones that were chosen in it.
    """
    corners = np.concatenate([part.solid.corners for part in thing.parts])
    low, high = corners.min(axis=0), corners.max(axis=0)
    x, y = centre - (low + high)[:2] / 2
    whole = len(thing.parts) + 1
    objects = "".join(
        f'<object id="{number}" type="model">{_mesh(part.solid)}</object>'
        for number, part in enumerate(thing.parts, 1)
    )
    links = "".join(f'<component objectid="{number}"/>' for number in range(1, whole))
    model = (
        f'{HEAD}<model unit="millimeter" xml:lang="en-US" xmlns="{CORE}/core/2015/02"><resources>'
        f'{objects}<object id="{whole}" type="model"><components>{links}</components></object></resources>'
        f'<build><item objectid="{whole}" transform="1 0 0 0 1 0 0 0 1 {x:.3f} {y:.3f} {-low[2]:.3f}"/>'
        "</build></model>"
    )
    parts = "".join(
        f'<part id="{number}" subtype="normal_part">'
        f'{_facts({"name": part.name, "extruder": part.filament})}</part>'
        for number, part in enumerate(thing.parts, 1)
    )
    about = _facts({"name": thing.name, "extruder": thing.parts[-1].filament, **thing.settings})
    file = io.BytesIO()
    with zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("[Content_Types].xml", TYPES)
        bundle.writestr("_rels/.rels", LINKS)
        bundle.writestr("3D/3dmodel.model", model)
        bundle.writestr(
            "Metadata/model_settings.config",
            f'{HEAD}<config><object id="{whole}">{about}{parts}</object></config>',
        )
    return file.getvalue()
