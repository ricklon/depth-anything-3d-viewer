"""Video processing utilities."""


def encoder_safe_size(width: int, height: int) -> tuple[int, int]:
    """Return positive even dimensions compatible with YUV420 encoders."""
    if width < 2 or height < 2:
        raise ValueError("Video dimensions must be at least 2x2")
    return width - width % 2, height - height % 2
