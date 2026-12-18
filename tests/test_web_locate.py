"""Recognising a mat in a new picture."""

import base64

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402
from web_fakes import INFO, FakeEstimator, grid_picture  # noqa: E402

from da3d.web.locate import locate_block  # noqa: E402
from da3d.web.server import create_app  # noqa: E402

PRINT = [(-0.08, -0.06, 0.04, 0), (0.14, 0.01, 0.03, 0), (0.0, 0.085, 0.035, 0)]
OBJECT = (0.06, 0.03, 0.04, 0.03)


def take(tilt, move, tops, size=(640, 480)):
    focal = 609 * size[0] / 640
    picture, corners = grid_picture(focal, tilt, 0.3, size, move=move, tops=tops)
    return picture, corners[:4]


def test_finds_the_same_block_after_the_camera_and_objects_move():
    known, corners = take(12, (0.04, 0), PRINT)
    for size in ((640, 480), (1280, 960)):
        picture, expected = take(5, (-0.03, 0.01), [*PRINT, OBJECT], size)
        found = locate_block(known, corners, 5, 3, picture)
        assert found == pytest.approx(expected, abs=2.5 * size[0] / 640)


def test_an_object_with_more_detail_than_the_mat_is_not_mistaken_for_it():
    tops = [*PRINT[:2], (0.03, 0.082, 0.045, 0.03), (-0.04, 0.0, 0.045, 0.03)]
    known, corners = take(8, (0.04, 0.01), tops)
    picture, expected = take(10, (-0.03, 0), tops)
    assert locate_block(known, corners, 5, 3, picture) == pytest.approx(expected, abs=2.5)


def test_detail_on_mat_and_object_together_is_not_mistaken_for_one_surface():
    """One tilted surface fits the print and the object's top, but not the grid lines."""
    tops = [*PRINT[:2], (0.09, -0.05, 0.03, 0), (0.03, 0.082, 0.045, 0.03)]
    known, corners = grid_picture(609, 8, 0.32, (640, 480), move=(0.05, 0.01), tops=tops)
    picture, expected = take(10, (-0.03, 0), tops)
    assert locate_block(known, corners[:4], 5, 3, picture) == pytest.approx(expected, abs=2.5)


def test_a_turned_mat_keeps_the_same_first_corner():
    known, corners = take(12, (0.0, 0), PRINT)
    found = locate_block(known, corners, 5, 3, cv2.rotate(known, cv2.ROTATE_180))
    assert found == pytest.approx([639, 479] - corners, abs=2)


@pytest.mark.parametrize("move", [(-0.05, 0), (-0.0254, 0), (0.01, 0.0254), (0.03, -0.02)])
def test_a_grid_with_nothing_to_recognise_is_refused(move):
    known, corners = take(12, (0, 0), [])
    assert locate_block(known, corners, 5, 3, take(5, move, [])[0]) is None


def test_other_scenes_are_refused():
    known, corners = take(12, (0, 0), PRINT)
    noise = np.random.default_rng(0).integers(0, 255, (480, 640), np.uint8)
    assert locate_block(known, corners, 5, 3, noise) is None
    assert locate_block(known, corners, 5, 3, np.full((480, 640), 90, np.uint8)) is None


def test_endpoint_finds_the_block_and_rejects_bad_requests():
    known, corners = take(12, (0.04, 0), PRINT)
    picture, expected = take(5, (-0.03, 0.01), PRINT)
    encode = lambda image: base64.b64encode(cv2.imencode(".jpg", image)[1]).decode()  # noqa: E731
    good = {
        "pictures": [encode(known), encode(picture)],
        "corners": corners.tolist(),
        "columns": 5,
        "rows": 3,
    }
    client = TestClient(create_app(FakeEstimator, INFO), base_url="http://localhost")

    assert client.post("/api/locate", json=good).json()["corners"] == [
        pytest.approx(corner, abs=2.5) for corner in expected
    ]
    evil = {"origin": "http://evil.example"}
    assert client.post("/api/locate", json=good, headers=evil).status_code == 403
    for change in (
        {"pictures": good["pictures"][:1]},
        {"pictures": ["AAAA", "AAAA"]},
        {"corners": [[0, 0]] * 4},
        {"corners": [[9999, 0], [1, 1], [2, 2], [3, 3]]},
        {"columns": 0},
        {"rows": "many"},
    ):
        assert client.post("/api/locate", json=good | change).status_code == 400
