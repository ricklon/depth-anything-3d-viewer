"""Make the printable grid card and grid sheet: da3d/web/static/grid-card.pdf.

Also makes the pictures of them in da3d/web/sheets, which da3d/web/known.py recognises them by.
That needs pdftoppm (Poppler).

Every size is in millimetres, so it must be printed at 100%. The letters make each part of the
grid look different, which is how the page finds the same squares in another picture.
"""

import random
import subprocess
import tempfile
from pathlib import Path

import cv2

MM = 72 / 25.4  # PDF points.
PAGE = (215.9, 279.4)  # US Letter. What is drawn also fits on A4.
SQUARE = 10
OVER = 4  # How far the lines run past the outer squares.
CARD = (85.6, 54.0)  # The size of a bank card.
GLYPHS = "ABCDEFGHJKLMNPRSTUVWXYZ2345679"
TARGET = Path(__file__).parents[1] / "da3d/web/static/grid-card.pdf"
PICTURES = TARGET.parents[1] / "sheets"


class Page:
    def __init__(self) -> None:
        self.parts = []

    def line(self, x1, y1, x2, y2, width=0.4, grey=0.0) -> None:
        points = [x1 * MM, (PAGE[1] - y1) * MM, x2 * MM, (PAGE[1] - y2) * MM]
        self.parts.append(
            f"{grey} G {width * MM:.3f} w {points[0]:.3f} {points[1]:.3f} m "
            f"{points[2]:.3f} {points[3]:.3f} l S"
        )

    def text(self, x, y, text, size, bold=False, centre=False) -> None:
        """size is in millimetres. Centred text is a single letter."""
        if centre:
            x -= size * 0.34
        font = "F2" if bold else "F1"
        self.parts.append(
            f"BT /{font} {size * MM:.3f} Tf {x * MM:.3f} {(PAGE[1] - y) * MM:.3f} Td ({text}) Tj ET"
        )

    def grid(self, left, top, columns, rows, seed, square=SQUARE, over=OVER, letters=0.5) -> None:
        """Lines run past the outer squares, so that every corner is a whole crossing."""
        right, bottom = left + columns * square, top + rows * square
        for column in range(columns + 1):
            x = left + column * square
            self.line(x, top - over, x, bottom + over)
        for row in range(rows + 1):
            y = top + row * square
            self.line(left - over, y, right + over, y)
        size = letters * square
        shuffled = []
        for row in range(rows):
            for column in range(row % 2, columns, 2):
                if not shuffled:
                    shuffled = list(GLYPHS)
                    random.Random(seed).shuffle(shuffled)
                    seed += 1
                x, y = left + (column + 0.5) * square, top + (row + 0.5) * square
                letter = shuffled.pop()
                if size:
                    self.text(x, y + size * 0.36, letter, size, bold=True, centre=True)


def card_page(columns=7, rows=4, **look) -> Page:
    page = Page()
    left = (PAGE[0] - 100) / 2
    page.text(left, 22, "Grid card: 10 mm squares", 5.5, bold=True)
    page.text(left, 30, "Print at 100% \\(actual size\\), not fit to page. Then measure this line:", 3.4)
    page.line(left, 37, left + 100, 37)
    for end in (left, left + 100):
        page.line(end, 35, end, 39)
    page.text(left, 43.5, "It must be 100 mm long. If it is not, print again.", 3.4)
    for index, top in enumerate((55, 122)):
        x, y = (PAGE[0] - CARD[0]) / 2, top
        for edge in ((0, 0, 1, 0), (1, 0, 1, 1), (1, 1, 0, 1), (0, 1, 0, 0)):
            x1, y1, x2, y2 = (v * CARD[i % 2] for i, v in enumerate(edge))
            page.line(x + x1, y + y1, x + x2, y + y2, 0.15, 0.6)
        x, y = x + (CARD[0] - columns * SQUARE) / 2, y + (CARD[1] - rows * SQUARE) / 2
        page.grid(x, y, columns, rows, seed=1 + 10 * index, **look)
    page.text(left, 188, f"Cut along the thin line. The grid is {columns} by {rows} squares.", 3.4)
    page.text(left, 194, "Lay it flat beside the object, on the same surface, as close as you can.", 3.4)
    page.text(left, 200, "Heights are measured from the card, so keep it thin and flat.", 3.4)
    page.text(left, 210, "To set up a new camera, use the grid sheet or a larger mat. This card is", 3.4)
    page.text(left, 215, "too small for that.", 3.4)
    return page


def sheet_page(**look) -> Page:
    page = Page()
    left = (PAGE[0] - 160) / 2
    page.text(left, 20, "Grid sheet: 20 mm squares, 8 by 11", 5.5, bold=True)
    page.text(left, 27, "Print at 100%. The 8 squares must be 160 mm wide. Tape it flat and put the object on it.", 3.4)
    page.grid(left, 38, 8, 11, seed=100, square=20, **look)
    return page


def make_pdf(pages) -> bytes:
    kids = " ".join(f"{5 + 2 * index} 0 R" for index in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R /ViewerPreferences << /PrintScaling /None >> >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    ]
    for index, page in enumerate(pages):
        content = "\n".join(page.parts)
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE[0] * MM:.2f} {PAGE[1] * MM:.2f}] "
            f"/Contents {6 + 2 * index} 0 R /Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> >>"
        )
        objects.append(f"<< /Length {len(content)} >>\nstream\n{content}\nendstream")
    data, starts = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        starts.append(len(data))
        data += f"{number} 0 obj\n{body}\nendobj\n".encode("ascii")
    table = "".join(f"{start:010d} 00000 n \n" for start in starts)
    return data + (
        f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}"
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{len(data)}\n%%EOF\n"
    ).encode("ascii")


def save_pictures() -> None:
    """Crop the grids out of the pages, as SHEETS in known.py describes them."""
    dots, margin = 4, 4  # SHEET_DOTS and SHEET_MARGIN there.
    card_left = (PAGE[0] - 7 * SQUARE) / 2
    card_inset = (CARD[1] - 4 * SQUARE) / 2
    grids = {
        "sheet": (1, (PAGE[0] - 160) / 2, 38, 160, 220),
        "card-1": (0, card_left, 55 + card_inset, 70, 40),
        "card-2": (0, card_left, 122 + card_inset, 70, 40),
    }
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(["pdftoppm", "-gray", "-r", str(25.4 * dots), TARGET, f"{folder}/page"], check=True)
        pages = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in sorted(Path(folder).iterdir())]
    for name, (page, left, top, width, height) in grids.items():
        x, y = round((left - margin) * dots), round((top - margin) * dots)
        picture = pages[page][y : y + (height + 2 * margin) * dots, x : x + (width + 2 * margin) * dots]
        cv2.imwrite(str(PICTURES / f"{name}.png"), picture)


if __name__ == "__main__":
    TARGET.write_bytes(make_pdf([card_page(), sheet_page()]))
    save_pictures()
    print(TARGET)
