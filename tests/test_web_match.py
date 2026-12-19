"""Matching spots between two pictures of a grid."""

import base64

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402
from web_fakes import INFO, FakeEstimator, grid_picture  # noqa: E402

from da3d.web.grid import measure_grid  # noqa: E402
from da3d.web.match import Abandoned, View, find_spots, is_abandoned  # noqa: E402
from da3d.web.server import create_app  # noqa: E402

TOP = (0.03, 0.082, 0.045, 0.03)
MIDDLE = (0.0525, 0.1045, 0.03)


def take(size=(640, 480)):
    """Two pictures of a 30 mm high speckled square, and their cameras."""
    scale = size[0] / 640
    shots = [
        grid_picture(609 * scale, tilt, away, size, move=move, marks=[MIDDLE], tops=[TOP])
        for tilt, away, move in ((12, 0.3, (0.04, 0)), (5, 0.31, (-0.04, 0.01)))
    ]
    cameras = [
        measure_grid(picture, places[:4], 5, 3, 0.0254, 609 * scale, exact=True)["camera"]
        for picture, places in shots
    ]
    pictures = [cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR) for picture, _ in shots]
    return pictures, cameras, [places[4] for _, places in shots]


@pytest.fixture(scope="module")
def pair():
    return take()


def check_heights(spots, outline):
    """Spots well inside the raised square are 30 mm up; those well clear of it are on the mat."""
    middle, half = outline
    away = [np.abs(np.subtract(spot["pixels"][0], middle)).max() for spot in spots]
    raised = [s["height"] for s, far in zip(spots, away) if far < half - 12]
    mat = [s["height"] for s, far in zip(spots, away) if far > half * 1.5]
    assert len(raised) > 20
    assert raised == pytest.approx([0.03] * len(raised), abs=0.0015)
    assert mat == pytest.approx([0] * len(mat), abs=0.002)


def test_finds_spots_and_their_heights(pair):
    pictures, cameras, middles = pair
    spots = find_spots(pictures, [View.from_dict(camera) for camera in cameras])
    check_heights(spots, (middles[0], 0.0225 * 609 / 0.27))


def test_large_pictures_give_the_same_heights():
    pictures, cameras, middles = take((1280, 960))
    spots = find_spots(pictures, [View.from_dict(camera) for camera in cameras])
    check_heights(spots, (middles[0], 0.0225 * 1218 / 0.27))


def test_click_finds_the_same_spot_in_the_other_picture(pair):
    pictures, cameras, (first, second) = pair
    views = [View.from_dict(camera) for camera in cameras]

    (spot,) = find_spots(pictures, views, first)
    assert spot["height"] == pytest.approx(0.03, abs=0.001)
    shift = np.subtract(spot["pixels"], [first, second])
    assert np.linalg.norm(shift[0]) <= 6
    assert np.linalg.norm(shift[0] - shift[1]) < 2


def test_plain_areas_have_no_height(pair):
    pictures, cameras, (first, _) = pair
    views = [View.from_dict(camera) for camera in cameras]
    plain = [picture.copy() for picture in pictures]
    for picture, middle in zip(plain, pair[2]):
        x, y = middle.astype(int)
        noise = np.random.default_rng(x).normal(120, 2, (71, 71, 1))
        picture[y - 35 : y + 36, x - 35 : x + 36] = noise.astype(np.uint8)
    assert find_spots(plain, views, first) == []


def post(pair, **changes):
    pictures, cameras, _ = pair
    data = {
        "pictures": [
            base64.b64encode(cv2.imencode(".jpg", picture)[1]).decode() for picture in pictures
        ],
        "cameras": cameras,
    } | changes
    client = TestClient(create_app(FakeEstimator, INFO), base_url="http://localhost")
    return client.post("/api/match", json=data, headers=changes.pop("headers", None))


def test_endpoint_returns_the_clicked_spot(pair):
    reply = post(pair, near=pair[2][0].tolist())
    assert reply.status_code == 200
    assert reply.json()["spots"][0]["height"] == pytest.approx(0.03, abs=0.001)


def test_endpoint_rejects_other_sites_and_bad_requests(pair):
    _, cameras, _ = pair
    below = {**cameras[0], "position": [0, 0, -0.3]}
    skewed = {**cameras[0], "rotation": [[2, 0, 0], [0, 1, 0], [0, 0, 1]]}

    assert post(pair, headers={"origin": "http://evil.example"}).status_code == 403
    assert post(pair, pictures=["AAAA", "AAAA"]).status_code == 400
    assert post(pair, pictures=[]).status_code == 400
    assert post(pair, near=[5000, 5]).status_code == 400
    assert post(pair, near=["nan", 5]).status_code == 400
    for camera in (below, skewed, {}, None, {**cameras[0], "focal": "nan"}):
        assert post(pair, cameras=[camera, cameras[1]]).status_code == 400


def test_an_abandoned_search_stops(pair):
    pictures, cameras, _ = pair
    looks = []

    def check():
        looks.append(1)
        return len(looks) == 3

    token = is_abandoned.set(check)
    try:
        with pytest.raises(Abandoned):
            find_spots(pictures, [View.from_dict(camera) for camera in cameras])
    finally:
        is_abandoned.reset(token)
    assert len(looks) == 3
