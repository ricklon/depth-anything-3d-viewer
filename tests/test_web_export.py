"""Files made from a scanned object, at real sizes."""

import base64
import io
import re
import zipfile

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402
from web_fakes import INFO, FakeEstimator, insert_height, insert_pictures, seen_heights  # noqa: E402

from da3d.web.export import TopView, export_scan, model_triangles  # noqa: E402
from da3d.web.match import View  # noqa: E402
from da3d.web.server import create_app  # noqa: E402


@pytest.fixture(scope="module")
def scan():
    """The exact scan of the drawn insert, so that only the export is tested."""
    pictures, cameras, _, truth = insert_pictures()
    view = View.from_dict(cameras[0])
    heights = seen_heights(view, truth)
    mask = (heights > 0).astype(np.uint8)
    (contour,), _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    left, top, width, rows = cv2.boundingRect(mask)
    part = np.where(mask > 0, heights, np.nan)[top : top + rows, left : left + width]
    return {
        "picture": pictures[0], "view": view, "corner": (left, top),
        "heights": part.astype(np.float32), "outline": contour[:, 0].astype(float),
    }, cameras[0]


@pytest.fixture(scope="module")
def files(scan):
    with zipfile.ZipFile(io.BytesIO(export_scan(**scan[0], smoothing="none"))) as bundle:
        return {name: bundle.read(name) for name in bundle.namelist()}


def image(files, name):
    return cv2.imdecode(np.frombuffer(files[name], np.uint8), cv2.IMREAD_UNCHANGED)


def test_height_map_matches_the_object(files):
    notes = files["README.txt"].decode()
    step = float(re.search(r"1 pixel is ([\d.]+) mm", notes)[1])
    white = float(re.search(r"white is ([\d.]+) mm", notes)[1])
    picture = image(files, "height_map.png")
    assert picture.dtype == np.uint16
    rows, columns = np.nonzero(picture)
    assert np.ptp(rows) * step == pytest.approx(110, abs=2)
    assert np.ptp(columns) * step == pytest.approx(60, abs=2)
    x = (columns - (columns.min() + columns.max()) / 2) * step / 1000
    y = (rows - (rows.min() + rows.max()) / 2) * step / 1000
    inner = (x / 0.03) ** 2 + (y / 0.055) ** 2 < 0.8
    heights = picture[rows, columns] / 65535 * white
    assert heights[inner] == pytest.approx(insert_height(x, y)[inner] * 1000, abs=1)
    # The file knows its own size.
    assert files["height_map.png"][37:41] == b"pHYs"
    assert int.from_bytes(files["height_map.png"][41:45], "big") == round(1000 / step)


def test_normal_map_slopes_face_the_hollow(files):
    normals = image(files, "normal_map.png")[..., ::-1].astype(int)
    rows, columns = normals.shape[:2]
    middle = normals[rows // 2, columns // 2]
    assert middle == pytest.approx([128, 128, 255], abs=8)
    left, right = normals[rows // 2, columns // 6], normals[rows // 2, -columns // 6]
    upper, lower = normals[rows // 8, columns // 2], normals[-rows // 8, columns // 2]
    assert left[0] > 150 and right[0] < 105  # Red faces right.
    assert lower[1] > 140 and upper[1] < 115  # Green faces up.
    assert (normals[0, 0] == [128, 128, 255]).all()


def test_photo_lines_up_with_the_height_map(files):
    photo, heights = image(files, "photo.png"), image(files, "height_map.png")
    assert photo.shape == (*heights.shape, 4)
    assert ((photo[..., 3] > 0) == (heights > 0)).mean() > 0.999
    assert photo[..., 0][heights > 0].mean() > 100  # The insert is mostly blue.


def test_outlines_have_the_real_size(files):
    svg = files["outline.svg"].decode()
    width, height = (float(v) for v in re.search(r'width="([\d.]+)mm" height="([\d.]+)mm"', svg).groups())
    assert (width, height) == pytest.approx((60, 110), abs=2)
    dxf = files["outline.dxf"].decode().splitlines()
    values = list(zip(dxf[::2], dxf[1::2]))
    x = [float(value) for code, value in values if code == "10"]
    assert max(x) == pytest.approx(width, abs=0.01)
    assert values[-1] == ("0", "EOF")


@pytest.mark.parametrize("smoothing", [0.0, 3.0])
def test_model_is_a_closed_solid(scan, smoothing):
    data = scan[0]
    top = TopView(data["view"], data["corner"], data["heights"], data["outline"], smoothing)
    triangles = model_triangles(top)
    _, corners = np.unique(triangles.reshape(-1, 3).round(4), axis=0, return_inverse=True)
    corners = corners.reshape(-1, 3)
    edges = np.concatenate([corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [2, 0]]])
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    assert (counts == 1).all()
    assert set(map(tuple, unique)) == set(map(tuple, unique[:, ::-1]))
    volume = np.einsum("ij,ij", triangles[:, 0], np.cross(triangles[:, 1], triangles[:, 2])) / 6
    # An ellipse of 60 by 110 mm whose height averages 8 + 16 / 3 mm.
    assert volume == pytest.approx(np.pi * 30 * 55 * (8 + 16 / 3), rel=0.05)


def test_only_the_chosen_parts_are_made(scan):
    bundle = export_scan(**scan[0], parts=["outline"], measurements="type,name")
    with zipfile.ZipFile(io.BytesIO(bundle)) as files:
        assert files.namelist() == ["outline.svg", "outline.dxf", "measurements.csv", "README.txt"]


def post(scan, headers=None, **changes):
    data, camera = scan
    body = {
        "picture": base64.b64encode(cv2.imencode(".png", data["picture"])[1]).decode(),
        "camera": camera, "corner": data["corner"], "width": data["heights"].shape[1],
        "heights": base64.b64encode(data["heights"].astype("<f4").tobytes()).decode(),
        "outline": data["outline"].tolist(), "parts": ["height"], "smoothing": "light",
    } | changes
    client = TestClient(create_app(FakeEstimator, INFO), base_url="http://localhost")
    return client.post("/api/export", json=body, headers=headers)


def test_endpoint_returns_a_zip(scan):
    reply = post(scan)
    assert reply.status_code == 200
    with zipfile.ZipFile(io.BytesIO(reply.content)) as files:
        assert files.namelist() == ["height_map.png", "README.txt"]


def test_endpoint_rejects_other_sites_and_bad_requests(scan):
    nothing = base64.b64encode(np.full(1000, np.nan, "<f4").tobytes()).decode()
    endless = base64.b64encode(np.full(1000, np.inf, "<f4").tobytes()).decode()
    assert post(scan, {"origin": "http://evil.example"}).status_code == 403
    for change in (
        {"parts": []}, {"parts": ["../x"]}, {"parts": 5}, {"smoothing": "extreme"}, {"width": 0}, {"width": 7},
        {"corner": [600, 400]}, {"corner": [-1, 0]}, {"outline": [[1, 1]]}, {"camera": {}},
        {"heights": nothing, "width": 100}, {"heights": endless, "width": 100}, {"picture": "AAAA"},
        {"measurements": 5}, {"corner": None},
    ):
        assert post(scan, **change).status_code == 400, change
