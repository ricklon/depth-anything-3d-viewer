"""Video processing utilities."""

import sys
import time
from pathlib import Path

import cv2

CAMERA_RETRY_SECONDS = 10.0
CAMERA_RETRY_INTERVAL = 0.5


def encoder_safe_size(width: int, height: int) -> tuple[int, int]:
    """Return positive even dimensions compatible with YUV420 encoders."""
    if width < 2 or height < 2:
        raise ValueError("Video dimensions must be at least 2x2")
    return width - width % 2, height - height % 2


def open_webcam(camera_id: int) -> cv2.VideoCapture | None:
    """Open a webcam that is confirmed to deliver frames, or return None.

    On Linux a connected camera can be briefly unavailable. Two cameras starting
    together over USB/IP can even make one reset, which removes its device node
    for about a second, so keep trying for a few seconds.
    """
    connected = sys.platform.startswith("linux") and _camera_device(camera_id).exists()
    deadline = time.monotonic() + CAMERA_RETRY_SECONDS
    announced = False
    while True:
        capture = _try_open_webcam(camera_id)
        if capture is not None:
            return capture
        # OpenCV does not report why opening failed. Only wait for a camera that
        # was present to begin with.
        if not connected:
            return None
        if time.monotonic() >= deadline:
            print(f"Camera {camera_id} is connected but busy or not sending video.")
            return None
        if not announced:
            print(f"Camera {camera_id} is busy; retrying for {CAMERA_RETRY_SECONDS:.0f} seconds...")
            announced = True
        time.sleep(CAMERA_RETRY_INTERVAL)


def _camera_device(camera_id: int) -> Path:
    return Path(f"/dev/video{camera_id}")


def _try_open_webcam(camera_id: int) -> cv2.VideoCapture | None:
    """Try each suitable backend once."""
    backends = [(cv2.CAP_ANY, "Auto")]
    if sys.platform == "win32":
        backends = [
            (cv2.CAP_DSHOW, "DirectShow"),
            (cv2.CAP_MSMF, "Media Foundation"),
            *backends,
        ]

    for backend, name in backends:
        print(f"Trying {name} backend...")
        capture = cv2.VideoCapture(camera_id, backend)
        if capture.isOpened():
            if sys.platform.startswith("linux"):
                # Uncompressed video saturates USB, especially over USB/IP into WSL.
                # Cameras without MJPG keep their existing format. Set before reading.
                capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            if capture.read()[0]:
                print(f"[OK] Successfully opened camera using {name}")
                return capture
            print(f"  {name} opened but couldn't read frames")
        else:
            print(f"  {name} failed to open")
        capture.release()
    return None
