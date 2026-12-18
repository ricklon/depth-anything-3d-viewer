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


@pytest.fixture
def linux_camera(monkeypatch, tmp_path):
    """Pretend to be Linux with a controllable clock and device node."""
    device = tmp_path / "video0"
    device.touch()
    clock = [0.0]
    monkeypatch.setattr(video.sys, "platform", "linux")
    monkeypatch.setattr(video, "_camera_device", lambda camera_id: device)
    monkeypatch.setattr(video.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(video.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
    return device, clock


def test_open_webcam_retries_busy_camera_until_it_opens(linux_camera, monkeypatch):
    results = [None, None, "camera"]
    monkeypatch.setattr(video, "_try_open_webcam", lambda camera_id: results.pop(0))

    assert open_webcam(0) == "camera"
    assert results == []


def test_open_webcam_gives_up_on_camera_that_stays_busy(linux_camera, monkeypatch, capsys):
    _, clock = linux_camera
    monkeypatch.setattr(video, "_try_open_webcam", lambda camera_id: None)

    assert open_webcam(0) is None
    assert clock[0] == pytest.approx(video.CAMERA_RETRY_SECONDS)
    assert "connected but busy" in capsys.readouterr().out


def test_open_webcam_does_not_wait_for_missing_camera(linux_camera, monkeypatch):
    device, clock = linux_camera
    device.unlink()
    monkeypatch.setattr(video, "_try_open_webcam", lambda camera_id: None)

    assert open_webcam(0) is None
    assert clock[0] == 0.0


def test_open_webcam_waits_for_camera_that_resets(linux_camera, monkeypatch):
    device, _ = linux_camera

    def reset_then_open(camera_id):
        if device.exists():
            device.unlink()
            return None
        return "camera"

    monkeypatch.setattr(video, "_try_open_webcam", reset_then_open)

    assert open_webcam(0) == "camera"
