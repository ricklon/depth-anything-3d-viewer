"""Lithophanes: the shapes, the files for the slicer and the requests that make them."""

import base64
import io
import json
import re
import zipfile
from xml.etree import ElementTree

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402
from web_fakes import INFO, FakeEstimator  # noqa: E402

from da3d.web import lithophane  # noqa: E402
from da3d.web.lithophane import BASE, BORDER, LAYER, THICK, THIN, Lithophane, make_files  # noqa: E402
from da3d.web.server import create_app  # noqa: E402
from da3d.web.threemf import Solid, boxes  # noqa: E402

CORE = "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}"


def make_picture(rows=360, columns=480):
    """Red, green, blue and yellow quarters with a dark bar, and a ball that stands out."""
    picture = np.zeros((rows, columns, 3), np.uint8)
    half = rows // 2, columns // 2
    picture[: half[0], : half[1]] = (40, 40, 230)
    picture[: half[0], half[1] :] = (40, 200, 40)
    picture[half[0] :, : half[1]] = (230, 60, 40)
    picture[half[0] :, half[1] :] = (40, 230, 240)
    picture[:, half[1] - 10 : half[1] + 10] = 10
    y, x = np.mgrid[:rows, :columns]
    away = np.hypot(y - half[0], x - half[1]) / (rows / 3)
    return picture, np.sqrt(np.clip(1 - away**2, 0, 1)).astype(np.float32)


@pytest.fixture(scope="module")
def made():
    return Lithophane(*make_picture())


def is_closed(solid: Solid) -> bool:
    """Every edge has one triangle on each side, so inside and outside are clear."""
    edges = solid.triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    there = {tuple(edge) for edge in edges.tolist()}
    return len(there) == len(edges) and all((b, a) in there for a, b in there)


def volume(solid: Solid) -> float:
    a, b, c = solid.corners[solid.triangles].astype(float).transpose(1, 0, 2)
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def test_the_panel_is_a_closed_solid_of_the_right_size(made):
    panel = made.panel()
    assert is_closed(panel)
    low, high = panel.corners.min(axis=0), panel.corners.max(axis=0)
    np.testing.assert_allclose(high - low, [144, THICK + 3, 108], atol=0.05)
    inside = made.thickness.mean() * 138 * 102
    border = THICK * (144 * 108 - 138 * 102)
    assert volume(panel) == pytest.approx(inside + border, rel=0.02)


def test_dark_places_are_thick_and_near_places_stand_out(made):
    rows, columns = made.thickness.shape
    # A little thinner than the most, to make up for the colours around it.
    assert made.thickness[:, columns // 2].mean() > THICK - 0.3
    assert made.thickness[rows * 3 // 4, columns * 3 // 4] < THIN + 0.5
    assert made.thickness.min() >= THIN and made.thickness.max() <= THICK
    assert made.raised[rows // 2, columns // 2] == pytest.approx(3, abs=0.1)
    assert made.raised[5, 5] == 0


def test_nothing_leans_out_more_than_45_degrees():
    picture, near = make_picture()
    for nozzle in lithophane.NOZZLES:
        made = Lithophane(picture, (near > 0.5).astype(np.float32), nozzle=nozzle, relief=5.0)
        for axis in (0, 1):
            assert np.abs(np.diff(made.raised, axis=axis)).max() <= made.step + 1e-4
        assert made.raised[0].max() == 0 and made.raised[1].max() <= made.step + 1e-4


def test_colours_come_from_the_right_filaments(made):
    rows, columns = made.counts.shape[:2]
    names = {
        "red": (made.counts[rows // 4, columns // 4], (1, 2)), "green": (made.counts[rows // 4, columns * 3 // 4], (0, 2)),
        "blue": (made.counts[rows * 3 // 4, columns // 4], (0, 1)), "yellow": (made.counts[rows * 3 // 4, columns * 3 // 4], (2,)),
    }
    for name, (counts, wanted) in names.items():
        most = counts.max()
        assert all(counts[ink] >= most / 2 for ink in wanted), (name, counts)
        assert all(counts[ink] <= most / 3 for ink in range(3) if ink not in wanted), (name, counts)
    assert made.counts.sum(axis=2).max() <= lithophane.MOST_LAYERS


def test_grey_needs_no_colour():
    grey = np.repeat(np.tile(np.linspace(0, 255, 480).astype(np.uint8), (360, 1))[..., None], 3, axis=2)
    assert Lithophane(grey, np.zeros((360, 480), np.float32)).counts.max() == 0


def test_weaker_filaments_get_more_layers():
    picture, near = make_picture()
    few, many = (Lithophane(picture, near, steps=(n, n, n)).counts.sum() for n in (4, 8))
    assert many == pytest.approx(2 * few, rel=0.15)


def test_the_sheet_stacks_whole_layers_without_overlap(made):
    sheet = made.sheet()
    assert [(part.name, part.filament) for part in sheet] == [
        ("Cyan", 1), ("Magenta", 2), ("Yellow", 3), ("White", 4),
    ]
    area = made.cell[0] * made.cell[1]
    for number, part in enumerate(sheet[:3]):
        assert is_closed(part.solid)
        assert volume(part.solid) == pytest.approx(made.counts[..., number].sum() * area * LAYER, rel=1e-3)
        layers = (part.solid.corners[:, 2] - BASE) / LAYER
        np.testing.assert_allclose(layers, np.round(layers), atol=1e-3)
        assert part.solid.corners[:, :2].min() >= BORDER - 1e-3
    white = sheet[3].solid.corners
    np.testing.assert_allclose(white.max(axis=0)[:2] - white.min(axis=0)[:2], [144, 108], atol=0.01)
    assert white.min() == 0


def test_the_sheet_lines_up_with_the_picture(made):
    """Seen from above, the yellow quarter is at the lower right, as in the picture."""
    yellow = next(part for part in made.sheet() if part.name == "Yellow").solid.corners
    lower_right = yellow[(yellow[:, 0] > 90) & (yellow[:, 1] < 40)]
    lower_left = yellow[(yellow[:, 0] < 50) & (yellow[:, 1] < 40)]
    assert len(lower_right) and not len(lower_left)


def test_tall_pictures_stand_upright():
    picture, near = make_picture(480, 360)
    made = Lithophane(picture, near, "small")
    assert (made.width, made.height) == (54, 72)
    assert is_closed(made.panel())


@pytest.mark.parametrize("size", [(1080, 1920), (100, 1500), (1500, 100), (16, 16)])
def test_any_shape_of_picture_is_cropped(size):
    picture, near = make_picture(*size)
    made = Lithophane(picture, cv2.resize(near, (64, 48)), "small")
    assert is_closed(made.panel()) and np.isfinite(made.panel().corners).all()


def test_a_plain_picture_still_works():
    made = Lithophane(np.full((48, 64, 3), 128, np.uint8), np.zeros((48, 64), np.float32), "small")
    assert np.isfinite(made.panel().corners).all() and np.isfinite(made.preview()).all()
    assert [part.name for part in made.sheet()] == ["White"]


def read_3mf(content: bytes) -> tuple[dict, dict, list]:
    """The object's settings, each part's filament by name, and the parts' meshes."""
    with zipfile.ZipFile(io.BytesIO(content)) as bundle:
        model = ElementTree.fromstring(bundle.read("3D/3dmodel.model"))
        config = ElementTree.fromstring(bundle.read("Metadata/model_settings.config"))
        assert set(bundle.namelist()) == {
            "[Content_Types].xml", "_rels/.rels", "3D/3dmodel.model", "Metadata/model_settings.config",
        }
    (whole,) = config
    facts = {item.get("key"): item.get("value") for item in whole.findall("metadata")}
    filaments = {}
    for part in whole.findall("part"):
        about = {item.get("key"): item.get("value") for item in part}
        filaments[about["name"]] = int(about["extruder"])
    meshes = [item for item in model.iter(f"{CORE}object") if item.find(f"{CORE}mesh") is not None]
    assert [item.get("id") for item in meshes] == [part.get("id") for part in whole.findall("part")]
    (placed,) = model.iter(f"{CORE}item")
    assert placed.get("objectid") == whole.get("id")
    x, y, z = [float(value) for value in placed.get("transform").split()[9:]]
    corners = np.array([
        [float(v.get(axis)) for axis in "xyz"] for v in model.iter(f"{CORE}vertex")
    ]) + (x, y, z)
    np.testing.assert_allclose((corners.min(axis=0) + corners.max(axis=0))[:2] / 2, 135, atol=0.01)
    assert corners[:, 2].min() == pytest.approx(0, abs=1e-3)
    return facts, filaments, meshes


def test_the_files_tell_the_slicer_what_it_must_know():
    with zipfile.ZipFile(io.BytesIO(make_files(*make_picture(), "small", steps=(9, 8, 7)))) as bundle:
        assert bundle.testzip() is None
        files = {name: bundle.read(name) for name in bundle.namelist()}
    assert list(files) == [
        "1 White panel.3mf", "2 Colour sheet.3mf", "3 Test card.3mf", "Preview.jpg", "Read me.txt",
    ]
    facts, filaments, _ = read_3mf(files["1 White panel.3mf"])
    assert filaments == {"White": 4} and facts["layer_height"] == "0.16"
    assert facts["sparse_infill_density"] == "100%" and facts["brim_type"] == "outer_only"
    for name in ("2 Colour sheet.3mf", "3 Test card.3mf"):
        facts, filaments, _ = read_3mf(files[name])
        assert filaments == {"Cyan": 1, "Magenta": 2, "Yellow": 3, "White": 4}
        assert facts["layer_height"] == "0.08" and facts["sparse_infill_density"] == "100%"
    assert cv2.imdecode(np.frombuffer(files["Preview.jpg"], np.uint8), 1) is not None
    guide = files["Read me.txt"].decode()
    assert "72 x 54 mm" in guide and "cyan 9, magenta 8, yellow 7" in guide


def test_the_card_has_twelve_steps_of_each_colour():
    for number, part in enumerate(lithophane.test_card()[:3]):
        tops = part.solid.corners.reshape(-1, 8, 3)[..., 2].max(axis=1)
        steps = np.round((tops - BASE) / LAYER).astype(int)
        assert part.filament == number + 1 and steps.tolist() == list(range(1, 13))


def test_boxes_are_closed_and_hold_their_volume():
    solid = boxes([(0, 0, 0, 1, 2, 3), (5, 5, 5, 6, 6, 6)])
    assert is_closed(solid) and volume(solid) == pytest.approx(7)


def ask(**changes) -> dict:
    picture, near = make_picture(96, 128)
    jpeg = cv2.imencode(".jpg", picture)[1].tobytes()
    return {
        "picture": base64.b64encode(jpeg).decode(), "width": 128,
        "near": base64.b64encode((near * 65535).astype("<u2").tobytes()).decode(),
        "size": "small", "nozzle": 0.4, "relief": 3, "steps": [10, 10, 10], **changes,
    }


def test_requests_make_a_preview_and_files_that_can_be_fetched_again():
    with TestClient(create_app(lambda metric: FakeEstimator(), INFO), base_url="http://localhost") as client:
        assert client.get("/api/lithophane").status_code == 204
        assert client.get("/api/info").json() == INFO | {"lithophane": False}
        preview = client.post("/api/lithophane?preview=true", json=ask())
        assert preview.headers["content-type"] == "image/jpeg"
        assert client.get("/api/lithophane").status_code == 204  # A preview is not worth printing.

        reply = client.post("/api/lithophane", json=ask())
        assert reply.headers["content-type"] == "application/zip"
        again = client.get("/api/lithophane")
        assert again.content == reply.content
        assert re.search(r'filename="[\w-]+\.zip"', again.headers["content-disposition"])
        assert client.get("/api/info").json()["lithophane"] is True


@pytest.mark.parametrize("changes", [
    {"size": "huge"}, {"nozzle": 0.6}, {"relief": 50}, {"steps": [10, 10]}, {"steps": [0, 10, 10]},
    {"steps": [10, 10, 13]}, {"steps": [1.5, 10, 10]}, {"steps": 10}, {"near": ""}, {"near": "AAA"}, {"width": 0},
    {"width": 7}, {"picture": ""}, {"picture": "eA=="}, {"size": None}, {"nozzle": [0.4]},
])
def test_bad_requests_are_refused(changes):
    with TestClient(create_app(lambda metric: FakeEstimator(), INFO), base_url="http://localhost") as client:
        assert client.post("/api/lithophane", json=ask(**changes)).status_code == 400
        assert client.post("/api/lithophane", content=b"[]").status_code == 400
        assert client.get("/api/info").json()["lithophane"] is False


def test_other_websites_cannot_ask():
    with TestClient(create_app(lambda metric: FakeEstimator(), INFO), base_url="http://localhost") as client:
        reply = client.post("/api/lithophane", content=json.dumps(ask()), headers={"Origin": "https://evil.example"})
        assert reply.status_code == 403
