"""Use a live camera as the second picture of a pair."""

import numpy as np

from da3d.web.grid import GridError, measure_grid
from da3d.web.locate import locate_block
from da3d.web.match import View, track_spots

MIN_MOVE = 0.1  # Times the camera's height; closer pictures give poor heights.


def follow(known, corners, columns, rows, square, focal, view: View, points, picture) -> dict:
    """Find the camera of picture from the mat, and match points of the known picture in it.

    corners go around a block of columns by rows squares in known, which view took. Returns
    "grid", as measure_grid does, or None if the mat is not recognised; and "spots", one
    for each point or None, or None for them all until the camera has moved far enough.
    """
    nothing = {"grid": None, "spots": None}
    found = locate_block(known, corners, columns, rows, picture)
    if found is None:
        return nothing
    try:
        grid = measure_grid(picture, found, columns, rows, square, focal, exact=True)
    except GridError:
        return nothing
    if grid["camera"] is None:
        return nothing
    other = View.from_dict(grid["camera"])
    if np.linalg.norm(other.position - view.position) < MIN_MOVE * view.position[2]:
        return {"grid": grid, "spots": None}
    return {"grid": grid, "spots": track_spots([known, picture], [view, other], points)}
