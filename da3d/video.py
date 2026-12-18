"""Video processing utilities."""

import sys

import cv2


def encoder_safe_size(width: int, height: int) -> tuple[int, int]:
    """Return positive even dimensions compatible with YUV420 encoders."""
    if width < 2 or height < 2:
        raise ValueError("Video dimensions must be at least 2x2")
    return width - width % 2, height - height % 2


def open_webcam(camera_id: int) -> cv2.VideoCapture | None:
    """Open a webcam that is confirmed to deliver frames, or return None."""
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
