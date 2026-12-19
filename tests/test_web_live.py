"""Following a live camera over a mat."""

import base64
import json

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402
from web_fakes import INFO, FakeEstimator, grid_picture  # noqa: E402

from da3d.web.grid import measure_grid  # noqa: E402
from da3d.web.live import follow  # noqa: E402
from da3d.web.match import View, find_spots, track_spots  # noqa: E402
from da3d.web.server import MAX_TRACKED, create_app  # noqa: E402

PRINT = [(-0.08, -0.06, 0.04, 0), (0.14, 0.01, 0.03, 0), (0.0, 0.085, 0.035, 0)]
TOPS = [*PRINT, (0.03, 0.082, 0.045, 0.03)]
MARKS = [(0.0525, 0.1045, 0.03), (0.14, 0.01, 0.0)]


def take(tilt, side):
    picture, places = grid_picture(609, tilt, 0.3, (640, 480), move=(side, 0), tops=TOPS, marks=MARKS)
    picture = cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR)
    camera = measure_grid(picture, places[:4], 5, 3, 0.0254, 609, exact=True)["camera"]
    return picture, places, camera


@pytest.fixture(scope="module")
def first():
    return take(10, 0.04)


@pytest.fixture(scope="module")
def marks(first):
    """Pixels close to the marks, with enough detail to match."""
    second = take(6, -0.04)
    pictures, views = [first[0], second[0]], [View.from_dict(shot[2]) for shot in (first, second)]
    return [find_spots(pictures, views, near)[0]["pixels"][0] for near in first[1][4:]]


def followed(first, picture, points):
    known, places, camera = first
    view = View.from_dict(camera)
    return follow(known, places[:4], 5, 3, 0.0254, 609, view, points, picture)


def test_heights_follow_the_camera(first, marks):
    plain = first[1][0] * 0.5 + first[1][2] * 0.5
    for tilt, side in ((7, -0.02), (6, -0.05)):
        picture, places, camera = take(tilt, side)
        result = followed(first, picture, [*marks, plain, (2, 2)])
        assert result["grid"]["camera"]["position"] == pytest.approx(camera["position"], abs=0.002)
        top, flat, *others = result["spots"]
        assert top["height"] == pytest.approx(0.03, abs=0.001)
        assert flat["height"] == pytest.approx(0, abs=0.001)
        assert top["pixels"][1] == pytest.approx(places[4], abs=8)
        assert others == [None, None]  # Too plain, and too close to the edge.


def test_no_heights_until_the_camera_has_moved_or_without_the_mat(first):
    result = followed(first, take(10, 0.03)[0], first[1][4:])
    assert result["grid"] and result["spots"] is None
    blank = np.full((480, 640, 3), 128, np.uint8)
    assert followed(first, blank, first[1][4:]) == {"grid": None, "spots": None}


def test_tracking_agrees_with_the_search_for_spots(first):
    second = take(6, -0.04)
    pictures, views = [first[0], second[0]], [View.from_dict(p[2]) for p in (first, second)]
    spots = find_spots(pictures, views)[::10]
    tracked = track_spots(pictures, views, [spot["pixels"][0] for spot in spots])
    pairs = [(a["height"], b["height"]) for a, b in zip(spots, tracked) if b]
    assert len(pairs) > 0.9 * len(spots) > 10
    assert np.abs(np.subtract(*np.transpose(pairs))).max() < 0.0005
    assert track_spots(pictures, views, []) == []


def test_endpoint_follows_and_rejects_bad_requests(first, marks):
    client = TestClient(create_app(FakeEstimator, INFO), base_url="http://localhost")

    def encode(picture):
        return base64.b64encode(cv2.imencode(".jpg", picture)[1]).decode()

    good = {
        "pictures": [encode(first[0]), encode(take(6, -0.04)[0])], "corners": first[1][:4].tolist(),
        "columns": 5, "rows": 3, "square": 0.0254, "focal": 609, "camera": first[2],
        "points": marks,
    }
    reply = client.post("/api/live", json=good)
    assert reply.status_code == 200
    assert reply.json()["spots"][0]["height"] == pytest.approx(0.03, abs=0.001)
    for wrong in (
        {"pictures": good["pictures"][:1]}, {"corners": [[0, 0]] * 4}, {"columns": 0}, {"square": 0},
        {"square": float("nan")}, {"focal": 1}, {"camera": None}, {"points": [[-5, 0]]},
        {"points": [[10, 10]] * (MAX_TRACKED + 1)}, {"points": None},
    ):
        body = json.dumps(good | wrong)
        assert client.post("/api/live", content=body).status_code == 400, wrong
    assert client.post("/api/live", content="[]").status_code == 400
    headers = {"Origin": "http://example.com"}
    assert client.post("/api/live", json=good, headers=headers).status_code == 403
