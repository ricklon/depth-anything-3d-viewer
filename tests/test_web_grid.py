"""Grid calibration against pictures from a known camera."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from web_fakes import grid_picture

from da3d.web.grid import GridError, measure_grid, suggest_count

SQUARE = 0.0254


@pytest.mark.parametrize("focal", [420, 700])
@pytest.mark.parametrize("tilt", [12, 30])
def test_rough_clicks_recover_the_camera(focal, tilt):
    picture, corners = grid_picture(focal, tilt)
    rough = corners[[2, 0, 3, 1]] + [[4, -3], [-4, 2], [3, 4], [-2, -4]]

    result = measure_grid(picture, rough, 5, 3, SQUARE, focal=470)

    assert result["focalMeasured"]
    assert result["focal"] == pytest.approx(focal, rel=0.03)
    assert result["distance"] == pytest.approx(0.3, rel=0.03)
    assert result["tilt"] == pytest.approx(tilt, abs=1.5)
    a, b, c = result["plane"]
    assert 1 / (a * 239.5 + b * 179.5 + c) == pytest.approx(result["distance"])


def test_straight_on_view_keeps_sizes_right_but_not_distance():
    picture, corners = grid_picture(focal=420, tilt=1)

    result = measure_grid(picture, corners, 5, 3, SQUARE, focal=470)

    assert not result["focalMeasured"]
    assert result["focal"] == 470
    assert result["distance"] / result["focal"] == pytest.approx(0.3 / 420, rel=0.02)


def test_tape_distance_fixes_a_straight_on_view():
    picture, corners = grid_picture(focal=420, tilt=1)

    result = measure_grid(picture, corners, 5, 3, SQUARE, focal=470, distance=0.3)

    assert result["focal"] == pytest.approx(420, rel=0.02)
    assert result["distance"] == pytest.approx(0.3, rel=0.005)


def test_across_and_down_may_be_swapped():
    picture, corners = grid_picture()
    assert measure_grid(picture, corners, 3, 5, SQUARE, 470)["focal"] == pytest.approx(450, rel=0.03)


def test_an_object_may_cover_part_of_the_block():
    picture, corners = grid_picture()
    left, top = corners.min(axis=0).astype(int) + [40, -15]
    picture[top : top + 150, left : left + 75] = 120

    result = measure_grid(picture, corners, 5, 3, SQUARE, 470)

    assert result["focal"] == pytest.approx(450, rel=0.03)


@pytest.mark.parametrize(
    "columns, rows", [(3, 3), (4, 3), (6, 3), (5, 2), (5, 4), (5, 5), (4, 5), (9, 7)]
)
def test_wrong_counts_are_refused(columns, rows):
    picture, corners = grid_picture()
    with pytest.raises(GridError):
        measure_grid(picture, corners, columns, rows, SQUARE, 470)


def test_pictures_without_a_grid_and_bad_input_are_refused():
    _, corners = grid_picture()
    picture = np.random.default_rng(0).integers(0, 255, (360, 480), np.uint8)
    with pytest.raises(GridError):
        measure_grid(np.full_like(picture, 128), corners, 5, 3, SQUARE, 470)
    with pytest.raises(GridError):
        measure_grid(picture, corners, 5, 3, SQUARE, 470)
    with pytest.raises(GridError, match="block"):
        measure_grid(picture, [[10, 10], [50, 50], [90, 90], [130, 130]], 5, 3, SQUARE, 470)
    with pytest.raises(GridError, match="inside"):
        measure_grid(picture, [[-5, 10], [50, 10], [50, 50], [10, 50]], 5, 3, SQUARE, 470)


@pytest.mark.parametrize("start", range(4))
def test_camera_position_follows_the_first_click(start):
    """Any starting corner and direction gives axes that put each clicked corner in place."""
    picture, corners = grid_picture()
    for clicks in (np.roll(corners, -start, axis=0), np.roll(corners, -start, axis=0)[[1, 0, 3, 2]]):
        camera = measure_grid(picture, clicks, 5, 3, SQUARE, 450, exact=True)["camera"]
        position, rotation = np.array(camera["position"]), np.array(camera["rotation"])
        rays = np.c_[(clicks - camera["middle"]) / camera["focal"], np.ones(4)] @ rotation.T
        places = position + rays * (-position[2] / rays[:, 2])[:, None]

        assert position[2] > 0.25
        np.testing.assert_allclose(places[0], 0, atol=1e-3)
        np.testing.assert_allclose(places[1, 1:], 0, atol=1e-3)
        assert places[1, 0] > 0


def test_corners_clicked_across_the_block_give_no_camera():
    picture, corners = grid_picture()
    assert measure_grid(picture, corners[[0, 2, 1, 3]], 5, 3, SQUARE, 470)["camera"] is None


@pytest.mark.parametrize("columns, rows", [(5, 3), (1, 1), (2, 2), (2, 3)])
def test_the_count_is_suggested_from_the_clicks(columns, rows):
    picture, corners = grid_picture()
    top_left, top_right, _, bottom_left = corners
    across, down = (top_right - top_left) / 5, (bottom_left - top_left) / 3
    block = [
        top_left,
        top_left + across * columns,
        top_left + across * columns + down * rows,
        top_left + down * rows,
    ]
    assert suggest_count(picture, np.array(block), 470) == (columns, rows)


def test_upright_picture_of_many_small_squares():
    # Read the wrong way around, so many small squares also land on lines.
    square = 0.01
    ends = [(-7, -9), (10, -9), (10, 13), (-7, 13)]
    picture, corners = grid_picture(
        focal=500, tilt=38, distance=0.33, size=(480, 640), square=square,
        marks=[(x * square, y * square, 0) for x, y in ends],
    )

    result = measure_grid(picture, corners[4:], 17, 22, square, focal=470)

    assert result["focal"] == pytest.approx(500, rel=0.03)
    assert result["tilt"] == pytest.approx(38, abs=1.5)


def test_printable_grid_is_up_to_date():
    path = Path(__file__).parents[1] / "tools/make_grid_card.py"
    spec = importlib.util.spec_from_file_location("make_grid_card", path)
    card = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(card)

    assert card.TARGET.read_bytes() == card.make_pdf([card.card_page(), card.sheet_page()])
