"""Height maps of whole objects from two pictures."""

import base64

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402
from web_fakes import INFO, FakeEstimator, insert_pictures  # noqa: E402

from da3d.web.match import View  # noqa: E402
from da3d.web.scan import ScanError, _lift, scan_object  # noqa: E402
from da3d.web.server import create_app  # noqa: E402


@pytest.fixture(scope="module")
def insert():
    return insert_pictures()


def views_of(cameras):
    return [View.from_dict(camera) for camera in cameras]


def errors(scan, view, truth, shape=(480, 640)):
    """Height errors in metres, away from the outline where a pixel sees a cliff."""
    heights = np.full(shape, np.nan)
    left, top = scan["corner"]
    rows, width = scan["heights"].shape
    heights[top : top + rows, left : left + width] = scan["heights"]
    real = np.zeros(shape)
    for _ in range(60):
        real = truth(_lift(view, real))
    inner = cv2.erode((real > 0).astype(np.uint8), np.ones((9, 9))) > 0
    assert (~np.isnan(heights) & inner).sum() > 0.97 * inner.sum()
    return np.abs(heights - real)[inner & ~np.isnan(heights)]


def test_a_click_scans_a_curved_object(insert):
    pictures, cameras, at, truth = insert
    views = views_of(cameras)
    scan = scan_object(pictures, views, at)
    assert scan["size"] == pytest.approx([0.11, 0.06], abs=0.005)
    wrong = errors(scan, views[0], truth)
    assert np.median(wrong) < 0.0005
    assert np.percentile(wrong, 90) < 0.0025
    assert np.nanpercentile(scan["heights"], 1) == pytest.approx(0.008, abs=0.001)  # Not the mat.
    assert scan["measured"].sum() > 0.7 * (~np.isnan(scan["heights"])).sum()


def test_large_pictures_give_outlines_in_their_own_pixels(insert):
    pictures, cameras, at, _ = insert
    double = [cv2.resize(picture, None, fx=2, fy=2) for picture in pictures]
    views = [view.scaled(2) for view in views_of(cameras)]
    scan = scan_object(double, views, at * 2 + 0.5)
    assert scan["size"] == pytest.approx([0.11, 0.06], abs=0.005)
    middle = np.mean([np.min(scan["outline"], axis=0), np.max(scan["outline"], axis=0)], axis=0)
    assert middle == pytest.approx(at * 2, abs=12)


def test_an_outline_is_used_as_drawn(insert):
    pictures, cameras, at, _ = insert
    outline = at + [[-20, -30], [20, -30], [20, 30], [-20, 30]]
    scan = scan_object(pictures, views_of(cameras), outline=outline)
    assert scan["corner"] == pytest.approx(outline[0], abs=1)
    assert scan["heights"].shape == pytest.approx((61, 41), abs=1)


def test_bare_grid_is_not_an_object(insert):
    pictures, cameras, _, _ = insert
    with pytest.raises(ScanError, match="Nothing raised"):
        scan_object(pictures, views_of(cameras), (20, 460))


def test_plain_objects_are_refused(insert):
    pictures, cameras, at, _ = insert
    plain = [picture.copy() for picture in pictures]
    for seed, picture in enumerate(plain):
        noise = np.random.default_rng(seed).normal(120, 2, (200, 300, 1))
        picture[:200, 200:500] = noise.astype(np.uint8)
    outline = at + [[-20, -30], [20, -30], [20, 30], [-20, 30]]
    with pytest.raises(ScanError, match="Too little"):
        scan_object(plain, views_of(cameras), outline=outline)


def post(insert, headers=None, **changes):
    pictures, cameras, at, _ = insert
    encoded = [base64.b64encode(cv2.imencode(".jpg", p)[1]).decode() for p in pictures]
    data = {"pictures": encoded, "cameras": cameras, "near": at.tolist()} | changes
    client = TestClient(create_app(FakeEstimator, INFO), base_url="http://localhost")
    return client.post("/api/scan", json=data, headers=headers)


def test_endpoint_returns_the_map(insert):
    reply = post(insert).json()
    heights = np.frombuffer(base64.b64decode(reply["heights"]), "<f4")
    measured = np.frombuffer(base64.b64decode(reply["measured"]), np.uint8)
    assert len(heights) == len(measured) == reply["rows"] * reply["width"]
    assert np.nanpercentile(heights, [1, 99]) == pytest.approx([0.008, 0.02], abs=0.004)
    assert "Nothing raised" in post(insert, near=[20, 460]).json()["error"]


def test_endpoint_rejects_other_sites_and_bad_requests(insert):
    assert post(insert, {"origin": "http://evil.example"}).status_code == 403
    assert post(insert, near=None).status_code == 400
    assert post(insert, near=[5000, 5]).status_code == 400
    assert post(insert, pictures=["AAAA", "AAAA"]).status_code == 400
    for outline in ([], [[1, 1], [2, 2]], 5, [[1, 1], [2, 2], [9000, 3]], [[1, "nan"]] * 3):
        assert post(insert, outline=outline).status_code == 400
    assert post(insert, outline=[[1, 1]] * 6000).status_code == 400
