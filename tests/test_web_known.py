"""Finds objects of known size by itself, and works out the camera from them."""

import base64
import json

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402
from web_fakes import INFO, FakeEstimator, card_drawing, flat_picture, grid_picture  # noqa: E402

from da3d.web import known  # noqa: E402
from da3d.web.grid import GridError  # noqa: E402
from da3d.web.server import create_app  # noqa: E402

CARD = (0.0856, 0.05398)
LETTER = (0.2159, 0.2794)


def sheet_picture(name="sheet", tilt=35, distance=0.4, turn=20):
    page = known._sheet(name)
    size = [side / known.SHEET_DOTS / 1000 for side in page.shape[::-1]]
    return flat_picture(page, size, tilt=tilt, distance=distance, turn=turn)


@pytest.mark.parametrize("turn", [0, 20, 90])
def test_a_card_gives_the_focal_length(turn):
    found = known.measure_object(flat_picture(card_drawing(), CARD, turn=turn, tilt=45), CARD)
    assert found["error"] is None
    assert found["focal"] == pytest.approx(609, rel=0.03)
    assert found["distance"] == pytest.approx(0.2, rel=0.03)
    a, b, c = found["plane"]
    assert 1 / (a * 319.5 + b * 239.5 + c) == pytest.approx(0.2, rel=0.03)
    assert len(found["samples"]) == 25


def test_a_measured_distance_works_from_straight_above():
    paper = np.full((1118, 864), 235, np.uint8)
    picture = flat_picture(paper, LETTER, tilt=2, distance=0.6)
    assert "straight-on" in known.measure_object(picture, LETTER)["error"]
    found = known.measure_object(picture, LETTER, distance=0.6)
    assert found["error"] is None
    assert found["focal"] == pytest.approx(609, rel=0.03)


def test_corners_can_be_marked_by_hand():
    picture = flat_picture(card_drawing(), CARD)
    corners = np.array(known.measure_object(picture, CARD)["corners"])
    found = known.measure_object(picture, CARD, corners=corners[[2, 0, 3, 1]] + [[2, 1], [-2, 1], [1, -2], [-1, -1]])
    assert found["corners"] == pytest.approx(corners, abs=0.5)
    assert found["focal"] == pytest.approx(609, rel=0.03)


def test_nothing_to_find():
    plain = np.full((480, 640), 120, np.uint8)
    with pytest.raises(GridError, match="Could not find the object"):
        known.measure_object(plain, CARD)
    with pytest.raises(GridError, match="recognise"):
        known.measure_sheet(plain)
    assert known.find_sheet(plain) is None


@pytest.mark.parametrize("name, square, distance, tilt", [("sheet", 0.02, 0.4, 45), ("card-1", 0.01, 0.18, 25), ("card-2", 0.01, 0.18, 25)])
def test_the_printed_grids_are_recognised(name, square, distance, tilt):
    block = known.find_sheet(sheet_picture(name, tilt, distance))
    assert block["square"] == square
    assert block["columns"] >= 3 and block["rows"] >= 3


def test_the_grid_sheet_gives_the_focal_length():
    found = known.measure_sheet(sheet_picture())
    assert found["error"] is None
    assert found["focal"] == pytest.approx(609, rel=0.03)
    assert "straight-on" in known.measure_sheet(sheet_picture(tilt=3))["error"]


def test_another_mat_is_not_taken_for_the_sheet():
    assert known.find_sheet(grid_picture(609, 30, 0.3, (640, 480))[0]) is None


def test_the_server_answers_and_checks_requests():
    def ask(path, **data):
        return client.post(path, content=json.dumps(data))

    def encode(picture):
        return base64.b64encode(cv2.imencode(".png", picture)[1]).decode()

    client = TestClient(create_app(FakeEstimator, INFO), base_url="http://localhost")
    card = {"picture": encode(flat_picture(card_drawing(), CARD)), "size": CARD, "distance": None, "corners": None}
    assert ask("/api/object", **card).json()["focal"] == pytest.approx(609, rel=0.03)
    sheet = encode(sheet_picture())
    assert ask("/api/sheet", picture=sheet).json()["square"] == 0.02
    assert ask("/api/object", **card | {"picture": sheet, "size": None}).json()["error"] is None
    assert ask("/api/sheet", picture=card["picture"]).json() == {"corners": None}
    for wrong in ({"size": [1]}, {"size": [0, 1]}, {"size": ["x", 1]}, {"distance": -1}, {"corners": [[0, 0]]}, {"picture": "no"}):
        assert ask("/api/object", **card | wrong).status_code == 400, wrong
    assert ask("/api/sheet").status_code == 400
    assert client.post("/api/object", content="{}", headers={"origin": "http://elsewhere"}).status_code == 403
