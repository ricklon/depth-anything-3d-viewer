import cv2
import pytest

from da3d import video
from da3d.video import encoder_safe_size, open_webcam


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ((720, 405), (720, 404)),
        ((960, 540), (960, 540)),
        ((3, 3), (2, 2)),
    ],
)
def test_encoder_safe_size(source, expected):
    assert encoder_safe_size(*source) == expected


@pytest.mark.parametrize("source", [(1, 10), (10, 1), (0, 0)])
def test_encoder_safe_size_rejects_tiny_frames(source):
    with pytest.raises(ValueError, match="at least 2x2"):
        encoder_safe_size(*source)


class FakeCapture:
    readable = True
    instances = []

    def __init__(self, camera_id, backend):
        self.backend = backend
        self.calls = []
        self.instances.append(self)

    def isOpened(self):
        return True

    def set(self, prop, value):
        self.calls.append((prop, value))

    def read(self):
        self.calls.append("read")
        return self.readable, None

    def release(self):
        self.calls.append("release")


@pytest.fixture
def fake_camera(monkeypatch):
    monkeypatch.setattr(FakeCapture, "instances", [])
    monkeypatch.setattr(video.cv2, "VideoCapture", FakeCapture)
    return FakeCapture


def test_open_webcam_requests_mjpg_before_reading_on_linux(fake_camera, monkeypatch):
    monkeypatch.setattr(video.sys, "platform", "linux")

    capture = open_webcam(0)

    mjpg = (cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    assert capture.calls == [mjpg, "read"]


def test_open_webcam_keeps_default_format_on_windows(fake_camera, monkeypatch):
    monkeypatch.setattr(video.sys, "platform", "win32")

    capture = open_webcam(0)

    assert capture.backend == cv2.CAP_DSHOW
    assert capture.calls == ["read"]


def test_open_webcam_releases_cameras_that_deliver_no_frames(fake_camera, monkeypatch):
    monkeypatch.setattr(video.sys, "platform", "win32")
    monkeypatch.setattr(fake_camera, "readable", False)

    assert open_webcam(0) is None
    assert [capture.calls[-1] for capture in fake_camera.instances] == ["release"] * 3
