import pytest

from da3d.video import encoder_safe_size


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
