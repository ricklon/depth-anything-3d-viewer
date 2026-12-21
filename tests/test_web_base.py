"""A card beside the objects, in place of a mat under them."""

import base64
import json

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402
from web_fakes import BLOCKS, CARD, INFO, FakeEstimator, card_scene  # noqa: E402

from da3d.web.base import follow_base, measure_base  # noqa: E402
from da3d.web.grid import GridError  # noqa: E402
from da3d.web.match import View  # noqa: E402
from da3d.web.server import create_app  # noqa: E402


def in_colour(picture):
    return cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR)


def heights(views, pixels):
    """Where the lines of sight of each spot cross."""
    found = []
    for pair in zip(*pixels):
        rays = [view.rotation @ np.r_[(at - view.middle) / view.focal, 1] for view, at in zip(views, pair)]
        a, b = (view.position for view in views)
        s, t = np.linalg.lstsq(np.c_[rays[0], -rays[1]], b - a, rcond=None)[0]
        found.append(((a + s * rays[0] + b + t * rays[1]) / 2)[2])
    return found


@pytest.mark.parametrize("slide, turn", [(0.08, 5), (-0.08, 95), (0.1, -170)])
def test_heights_beside_a_card(slide, turn):
    """Also when the camera turns a little, which must not change which corner is the first."""
    first, places = card_scene(0, turn=turn)
    second, others = card_scene(slide, tilt=6, turn=turn + 8, seed=1)
    views = [View.from_dict(found["camera"]) for found in measure_base([first, second], CARD, [609, 609])]
    assert heights(views, (places, others)) == pytest.approx([block[3] for block in BLOCKS], abs=0.002)


def test_a_marked_corner_stays_the_first():
    picture = card_scene()[0]
    (found,) = measure_base([picture], CARD, [609])
    corners = np.array(found["corners"])
    (again,) = measure_base([picture], CARD, [609], [np.roll(corners, 2, axis=0)])
    assert again["corners"] == pytest.approx(np.roll(corners, 2, axis=0), abs=0.3)
    assert again["camera"]["position"][2] == pytest.approx(0.36, rel=0.03)


def test_other_shapes_are_not_taken_for_it():
    with pytest.raises(GridError, match="Could not find"):
        measure_base([card_scene(card=False)[0]], CARD, [609])
    with pytest.raises(GridError, match="Could not find"):
        measure_base([card_scene()[0]], (0.3, 0.1), [609])


def test_following_the_camera():
    first, places = card_scene()
    first = in_colour(first)
    (found,) = measure_base([first], CARD, [609])
    view = View.from_dict(found["camera"])
    near = follow_base(first, np.array(found["corners"]), CARD, 609, view, places, in_colour(card_scene(0.01, seed=1)[0]))
    assert near["grid"] and near["spots"] is None
    far = follow_base(first, np.array(found["corners"]), CARD, 609, view, places, in_colour(card_scene(0.08, seed=1)[0]))
    assert [spot["height"] for spot in far["spots"]] == pytest.approx([block[3] for block in BLOCKS], abs=0.002)
    gone = follow_base(first, np.array(found["corners"]), CARD, 609, view, places, np.full((480, 640, 3), 90, np.uint8))
    assert gone == {"grid": None, "spots": None}
    same = follow_base(first, np.array(found["corners"]), CARD, 609, view, places, first)
    assert same["grid"] and same["spots"] is None


def test_the_server_checks_requests():
    client = TestClient(create_app(FakeEstimator, INFO), base_url="http://localhost")
    picture = base64.b64encode(cv2.imencode(".png", card_scene()[0])[1]).decode()
    good = {"pictures": [picture], "size": CARD, "focals": [609], "corners": [None]}

    def ask(**change):
        return client.post("/api/base", content=json.dumps(good | change))

    assert len(ask().json()["replies"]) == 1
    assert "Could not find" in ask(size=[0.3, 0.1]).json()["error"]
    for wrong in ({"size": [1]}, {"size": None}, {"focals": []}, {"focals": [1]}, {"corners": [[1]]}, {"pictures": []}):
        assert ask(**wrong).status_code == 400, wrong


def test_corners_touched_a_little_off():
    """A finger misses by a few pixels, and a card's corners are rounded."""
    first, places = card_scene(0)
    second, others = card_scene(0.08, tilt=6, turn=13, seed=1)
    found = measure_base([in_colour(first)], CARD, [609])[0]["corners"]
    random = np.random.default_rng(3)
    for miss in (4, 7):
        touched = np.array(found) + random.choice([-1, 1], (4, 2)) * miss
        replies = measure_base([in_colour(first), in_colour(second)], CARD, [609, 609], [touched.tolist(), None])
        views = [View.from_dict(reply["camera"]) for reply in replies]
        assert np.abs(np.array(heights(views, [places, others])) - [top for *_, top in BLOCKS]).max() < 0.002, miss
