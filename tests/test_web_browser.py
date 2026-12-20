"""Drives the real page in Chromium with a fake model and Chromium's fake camera."""

import contextlib
import base64
import json
import re
import threading
import time
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
playwright_api = pytest.importorskip("playwright.sync_api")

import uvicorn  # noqa: E402
from web_fakes import INFO, FakeEstimator, grid_picture, insert_pictures  # noqa: E402

from da3d.web.server import create_app  # noqa: E402

pytestmark = pytest.mark.browser
expect = playwright_api.expect
TEST_IMAGE = Path(__file__).parent / "data" / "test_image.jpg"
GRAPHICS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
CAMERA = ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"]


@pytest.fixture(scope="module")
def url():
    with served() as address:
        yield address


@contextlib.contextmanager
def served(**options):
    config = uvicorn.Config(create_app(FakeEstimator, INFO, **options), port=0, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        assert thread.is_alive(), "The web server did not start"
        time.sleep(0.05)
    yield f"http://localhost:{server.servers[0].sockets[0].getsockname()[1]}"
    server.should_exit = True
    thread.join(timeout=10)


@pytest.fixture(scope="module")
def browser():
    with playwright_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch(args=GRAPHICS + CAMERA)
        yield browser
        browser.close()


@pytest.fixture
def page(browser, url):
    context = browser.new_context(viewport={"width": 1280, "height": 900})
    page = context.new_page()
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
    page.goto(url)
    expect(page.locator("body[data-ready]")).to_be_attached()
    yield page
    context.close()
    assert problems == []


def begin(page, source):
    page.select_option("#source", source)
    page.click("#start")
    expect(page.locator("#stats")).to_contain_text("fps")


def choose_view(page, name):
    page.locator(f"label:has(> input[value={name}])").click()


def test_test_pattern_draws_a_3d_scene(page):
    blank = page.locator("#view").screenshot()
    begin(page, "pattern")

    expect(page.locator("#status")).to_be_empty()
    assert page.locator("#view").screenshot() != blank

    page.click("#stop")
    expect(page.locator("#start")).to_be_enabled()
    expect(page.locator("#stats")).to_be_empty()


def test_camera_is_listed_by_name_and_streams(page):
    page.select_option("#source", index=0)
    page.click("#start")

    expect(page.locator("#stats")).to_contain_text("fps")
    expect(page.locator("#source option").first).to_have_text(re.compile("fake", re.I))


def test_image_file_streams_at_its_own_shape(page):
    page.set_input_files("#file", TEST_IMAGE)

    expect(page.locator("#stats")).to_contain_text("480×270")
    expect(page.locator("#command")).to_contain_text("view3d 'test_image.jpg'")


def test_switching_to_metric_while_running(page):
    begin(page, "pattern")
    page.check("#metric")

    expect(page.locator("#stats")).to_contain_text("1.00 m – 3.00 m")
    expect(page.locator("#focal-row")).to_be_visible()
    expect(page.locator("#command")).to_contain_text("--metric --focal-length-x 470")


def test_views_and_settings_update_the_command(page):
    begin(page, "pattern")
    command = page.locator("#command")

    choose_view(page, "pointcloud")
    page.locator("#detail").fill("4")
    page.locator("#depth-scale").fill("1.2")
    expect(command).to_contain_text("--subsample 1 --display-mode pointcloud --depth-scale 1.2")

    choose_view(page, "depth")
    expect(page.locator("#depth-view")).to_be_visible()
    expect(page.locator("#view")).to_be_hidden()
    expect(command).to_contain_text("da3d webcam --camera-id 0")


def test_snapshot_downloads_an_image(page):
    begin(page, "pattern")
    with page.expect_download() as download:
        page.click("#snapshot")
    assert Path(download.value.path()).read_bytes().startswith(b"\x89PNG")


def test_second_tab_takes_over(page, browser, url):
    begin(page, "pattern")
    other = browser.new_page()
    other.goto(f"{url}/?source=pattern&autostart=1")

    expect(page.locator("#status")).to_contain_text("another tab")
    expect(other.locator("#stats")).to_contain_text("fps")
    other.close()


@pytest.mark.parametrize(
    ("error", "advice"),
    [
        ("NotAllowedError", "Camera access is blocked"),
        ("NotReadableError", "in use by another program"),
    ],
)
def test_camera_errors_explain_what_to_do(page, error, advice):
    page.evaluate(
        "name => { navigator.mediaDevices.getUserMedia = async () => {"
        " throw new DOMException('', name); }; }",
        error,
    )
    page.select_option("#source", index=0)
    page.click("#start")

    expect(page.locator("#status")).to_contain_text(advice)
    expect(page.locator("#start")).to_be_enabled()


# The fake metric model reports 1 m at the left edge of the frame and 3 m at the right.


def test_a_lithophane_is_previewed_and_saved(page, tmp_path):
    page.click("#lithophane-open")
    expect(page.locator("#status")).to_contain_text("Start a source or open a 3D photo")
    begin(page, "pattern")
    page.click("#lithophane-open")
    preview = page.locator("#lithophane-preview")
    expect(preview).to_be_visible(timeout=15000)
    before = preview.get_attribute("src")
    page.select_option("#lithophane-relief", "5")
    expect(preview).not_to_have_attribute("src", before)
    page.fill("#lithophane-cyan", "13")  # The card has 12 steps.
    page.click("#lithophane-save")
    expect(page.locator("#lithophane")).to_be_visible()
    page.fill("#lithophane-cyan", "7")
    page.select_option("#lithophane-size", "small")
    with page.expect_download() as saving:
        page.click("#lithophane-save")
    expect(page.locator("#lithophane")).to_be_hidden()
    assert re.fullmatch(r"da3d-lithophane-[\dT-]+\.zip", saving.value.suggested_filename)
    expect(page.locator("#status")).to_contain_text(saving.value.suggested_filename)
    saving.value.save_as(tmp_path / "files.zip")
    with zipfile.ZipFile(tmp_path / "files.zip") as files:
        guide = files.read("Read me.txt").decode()
    assert "72 x 54 mm" in guide and "cyan 7, magenta 10, yellow 10" in guide

    page.reload()  # The choices are remembered.
    expect(page.locator("#lithophane-cyan")).to_have_value("7")
    expect(page.locator("#lithophane-size")).to_have_value("small")
    expect(page.locator("#lithophane-last")).to_be_visible()


def begin_measuring(page):
    begin(page, "pattern")
    page.click("#measure")
    expect(page.locator("#stats")).to_contain_text("1.00 m – 3.00 m")


def drag(page, start, end=None):
    """Click or drag on the picture, in fractions of the frame."""
    place = """(svg, [x, y]) => {
        const { width, height } = svg.viewBox.baseVal;
        const p = new DOMPoint(x * width, y * height).matrixTransform(svg.getScreenCTM());
        return [p.x, p.y];
    }"""
    overlay = page.locator("#overlay")
    page.mouse.move(*overlay.evaluate(place, start))
    page.mouse.down()
    if end:
        page.mouse.move(*overlay.evaluate(place, end), steps=4)
    page.mouse.up()


def cells(page, row=0):
    return page.locator("#measurement-rows tr").nth(row).locator("td")


def test_clicking_records_distance(page):
    begin_measuring(page)
    drag(page, [0.5, 0.5])
    drag(page, [0.25, 0.5])

    expect(cells(page).nth(2)).to_have_text("2.00 m")
    expect(cells(page).nth(3)).to_have_text("2.00 m")
    expect(cells(page, 1).nth(2)).to_have_text("1.50 m")
    expect(page.locator("#overlay circle")).to_have_count(2)


def test_dragging_a_box_records_size(page):
    begin_measuring(page)
    drag(page, [0.75, 0.75], [0.25, 0.25])  # Backwards, to check direction does not matter.

    # 240 x 180 pixels at 2 m with a 470 pixel focal length.
    expect(cells(page).nth(2)).to_have_text("2.00 m")
    expect(cells(page).nth(4)).to_have_text("1.02 m × 767 mm")
    expect(cells(page).nth(5)).to_have_text("1.55 m – 2.45 m")


def test_calibration_corrects_every_reading_and_is_remembered(page):
    begin_measuring(page)
    drag(page, [0.5, 0.5])
    drag(page, [0.25, 0.25], [0.75, 0.75])
    page.get_by_role("button", name="Calibrate", exact=True).nth(1).click()
    page.fill("#calibrate-distance", "50 cm")
    page.fill("#calibrate-width", "320")
    page.get_by_role("button", name="Apply").click()

    expect(cells(page).nth(2)).to_have_text("500 mm")
    expect(cells(page, 1).nth(4)).to_have_text("320 mm × 240 mm")
    choose_view(page, "mesh")
    expect(page.locator("#command")).to_contain_text("--metric-depth-scale 0.25")

    page.reload()
    expect(cells(page).nth(2)).to_have_text("500 mm")
    page.get_by_role("button", name="Calibrate", exact=True).first.click()
    page.get_by_role("button", name="Remove calibration").click()
    expect(cells(page).nth(2)).to_have_text("2.00 m")


def test_an_object_of_known_size_calibrates_for_two_pictures(page):
    page.click("#object-open")
    expect(page.locator("#status")).to_contain_text("press Start")
    begin(page, "pattern")
    page.click("#object-open")
    page.get_by_role("button", name="Drag a box instead").click()
    expect(page.locator("#stats")).to_contain_text("1.00 m – 3.00 m")
    hint = page.locator("#surface-hint")
    expect(hint).to_contain_text("known size")
    drag(page, [0.5, 0.5])  # A click has no size.
    expect(page.locator("#status")).to_contain_text("Drag a box")
    expect(hint).to_be_visible()

    drag(page, [0.25, 0.25], [0.75, 0.75])
    expect(page.locator("#calibrate")).to_be_visible()
    expect(hint).to_be_hidden()
    page.fill("#calibrate-width", "240 mm")
    page.get_by_role("button", name="Apply").click()
    expect(page.locator("#calibrate-error")).to_contain_text("Enter the distance too")
    page.fill("#calibrate-distance", "500 mm")
    page.get_by_role("button", name="Apply").click()
    expect(page.locator("#status")).to_contain_text("Two pictures too")
    expect(page.locator("#calibrated")).to_be_visible()
    expect(page.locator("#focal-value")).to_have_text("500 px")  # 240 pixels wide, 240 mm at 500 mm.

    page.click("#pair-open")
    page.get_by_role("button", name="Take picture 1").click()
    expect(page.get_by_role("button", name="Retake picture 1")).to_be_visible()
    expect(page.locator("#pair-live")).to_be_enabled()

    # A width alone leans on the model's distance, so it is not good enough for that.
    page.click("#pair-close")
    page.get_by_role("button", name="Calibrate", exact=True).click()
    page.fill("#calibrate-width", "250 mm")
    page.get_by_role("button", name="Apply").click()
    expect(page.locator("#calibrated")).to_be_hidden()

    page.click("#object-open")
    page.get_by_role("button", name="Drag a box instead").click()
    page.keyboard.press("Escape")
    expect(hint).to_be_hidden()
    page.click("#surface-open")
    expect(hint).to_contain_text("zero height")


def test_a_card_is_found_and_calibrates_by_itself(page, tmp_path):
    from web_fakes import card_drawing, flat_picture

    cv2.imwrite(str(tmp_path / "card.png"), flat_picture(card_drawing(), (0.0856, 0.05398)))
    page.set_input_files("#file", tmp_path / "card.png")
    expect(page.locator("#stats")).to_contain_text("fps")
    page.click("#object-open")
    expect(page.locator("#object")).to_be_visible()
    expect(page.locator("#stats")).to_contain_text("1.00 m – 3.00 m")
    main, message = page.locator("#object-main"), page.locator("#object-message")
    main.click()
    expect(message).to_contain_text("Found it")
    expect(page.locator(".object-view .block")).to_be_visible()

    # Another choice is tried on the same picture.
    page.select_option("#object-kind", "other")
    expect(message).to_contain_text("Enter the width")
    page.fill("#object-width", "54 mm")
    page.fill("#object-height", "85.6 mm")
    page.fill("#object-distance", "200 mm")
    page.locator("#object-distance").blur()
    expect(message).to_contain_text("Found it, 200 mm")
    main.click()
    expect(page.locator("#object")).to_be_hidden()
    expect(page.locator("#status")).to_contain_text("Two pictures too")
    saved = page.evaluate("JSON.parse(localStorage.getItem('calibrations'))['card.png']")
    assert saved["focal"] == pytest.approx(609 * 480 / 640, rel=0.03)
    assert saved["scale"] == pytest.approx(0.1, rel=0.15)  # The stand-in model says about 2 m.
    assert saved["focalKnown"] and len(saved["normal"]) == 3
    expect(page.locator("#calibrated")).to_be_visible()


def test_two_pictures_beside_a_card_and_their_session(page, tmp_path):
    from web_fakes import card_scene

    page.evaluate("""() => localStorage.setItem('calibrations', JSON.stringify(
        Object.fromEntries(['a.png', 'b.png'].map((name) => [name, { scale: 1, focal: 456.75, focalKnown: true }]))))""")
    page.reload()
    expect(page.locator("body[data-ready]")).to_be_attached()
    (first, places), (second, _) = card_scene(), card_scene(0.085, tilt=7, seed=1)
    cv2.imwrite(str(tmp_path / "a.png"), first)
    cv2.imwrite(str(tmp_path / "b.png"), second)
    page.click("#pair-open")
    page.select_option("#pair-base", "card")
    expect(page.locator("#pair-message")).to_contain_text("Lay the card flat")
    for index, name in enumerate("ab", 1):
        page.set_input_files("#file", tmp_path / f"{name}.png")
        expect(page.locator("#stats")).to_contain_text("fps")
        page.get_by_role("button", name=f"Take picture {index}").click()
    expect(page.locator("#pair-ready")).to_contain_text("Measured from the card, 85.6 mm × 54.0 mm", timeout=20000)
    expect(page.locator("#pair-message")).to_contain_text("The card is 0 mm", timeout=20000)

    def click(place):
        x, y = page.locator(".pair-view svg").first.evaluate(
            """(svg, [x, y]) => { const p = new DOMPoint(x + 0.5, y + 0.5).matrixTransform(svg.getScreenCTM()); return [p.x, p.y]; }""",
            [float(value) for value in place])
        page.mouse.click(x, y)

    rows = page.locator("#pair-rows-body tr")
    click(places[0])
    expect(rows).to_have_count(1, timeout=20000)
    height = rows.first.locator("td").nth(2).text_content()
    assert float(height[1:-3]) == pytest.approx(30, abs=2.5)
    with page.expect_download() as saving:
        page.click("#pair-save")
    saving.value.save_as(tmp_path / "saved.json")

    # It opens again as it was, and leaves the chosen zero level alone.
    page.click("#session-new")
    page.select_option("#pair-base", "mat")
    page.set_input_files("#pair-file", tmp_path / "saved.json")
    expect(rows).to_have_count(1, timeout=20000)
    expect(page.locator("#pair-base")).to_have_value("card")
    again = rows.first.locator("td").nth(2).text_content()
    assert float(again[1:-3]) == pytest.approx(float(height[1:-3]), abs=0.3)
    page.click("#session-new")
    expect(page.locator("#pair-base")).to_have_value("mat")


def test_corners_of_an_unseen_object_can_be_marked(page, tmp_path):
    cv2.imwrite(str(tmp_path / "plain.png"), np.full((480, 640), 120, np.uint8))
    page.set_input_files("#file", tmp_path / "plain.png")
    expect(page.locator("#stats")).to_contain_text("fps")
    page.click("#object-open")
    page.click("#object-main")
    message = page.locator("#object-message")
    expect(message).to_contain_text("Could not find")
    box = page.locator(".object-view svg").bounding_box()
    for across, down in ((0.4, 0.3), (0.6, 0.32), (0.68, 0.7)):
        page.mouse.move(box["x"] + across * box["width"], box["y"] + down * box["height"])
        expect(page.locator("#loupe")).to_be_visible()
        page.mouse.down()
        page.mouse.up()
    expect(message).to_contain_text("1 to go")
    page.mouse.click(box["x"] + 0.32 * box["width"], box["y"] + 0.68 * box["height"])
    expect(page.locator(".object-view .block")).to_be_visible()


def test_calibration_rejects_impossible_numbers(page):
    begin_measuring(page)
    drag(page, [0.25, 0.25], [0.75, 0.75])
    page.get_by_role("button", name="Calibrate", exact=True).click()
    page.fill("#calibrate-width", "90000")
    page.get_by_role("button", name="Apply").click()

    expect(page.locator("#calibrate-error")).to_contain_text("does not fit")
    page.keyboard.press("Escape")
    expect(cells(page).nth(4)).to_have_text("1.02 m × 767 mm")


def test_measurements_can_be_renamed_exported_and_deleted(page):
    begin_measuring(page)
    drag(page, [0.5, 0.5])
    page.get_by_label("Name of measurement 1").fill('Desk, "front"')
    with page.expect_download() as download:
        page.click("#download-measurements")
    lines = Path(download.value.path()).read_text().splitlines()
    assert lines[0].startswith("name,type,source,time,unit,depth")
    assert lines[1].startswith('"Desk, ""front""",point,Test pattern,')
    unit, depth = lines[1].split(",")[-13:-11]
    assert unit == "mm"
    assert float(depth) == pytest.approx(2000, abs=10)

    page.get_by_role("button", name="Delete").click()
    expect(page.locator("#measurements")).to_be_hidden()


def test_a_stopped_frame_can_still_be_measured(page):
    begin_measuring(page)
    page.click("#stop")
    drag(page, [0.5, 0.5])

    expect(cells(page).nth(2)).to_have_text("2.00 m")


def test_relative_depth_is_not_shown_as_distance(page):
    begin(page, "pattern")
    choose_view(page, "camera")
    expect(page.locator("#measure-hint")).to_contain_text("Turn on Metric depth")
    drag(page, [0.5, 0.5])

    expect(cells(page).nth(2)).to_have_text("50% near")
    expect(page.get_by_role("button", name="Calibrate", exact=True)).to_be_hidden()


def test_lengths_can_be_typed_in_any_unit(page):
    parsed = page.evaluate(
        """async () => {
            const { parseLength } = await import('/units.js');
            return ['1in', '1 1/2"', '25.4 mm', '2.54cm', "1' 2 in", '11.5', '1 2 in', '-3', '5 kg', '1/0 in']
                .map((text) => parseLength(text, 'in'));
        }"""
    )
    expected = [0.0254, 0.0381, 0.0254, 0.0254, 0.3556, 0.2921]
    assert parsed[:6] == pytest.approx(expected)
    assert parsed[6:] == [None] * 4


def test_units_switch_converts_readings_and_is_remembered(page):
    begin_measuring(page)
    drag(page, [0.5, 0.5])
    page.locator("label:has(> input[value=in])").click()
    expect(cells(page).nth(2)).to_have_text(re.compile(r"^78\.[5-9] in$"))

    page.get_by_role("button", name="Calibrate", exact=True).click()
    page.fill("#calibrate-distance", "254mm")  # A typed unit wins over the switch.
    page.get_by_role("button", name="Apply").click()
    expect(cells(page).nth(2)).to_have_text("10.0 in")

    page.reload()
    expect(cells(page).nth(2)).to_have_text("10.0 in")


def test_heights_are_measured_from_the_surface(page):
    begin_measuring(page)
    page.click("#surface-open")
    drag(page, [0.5, 0.5])
    expect(page.locator("#surface-hint")).to_be_hidden()
    drag(page, [0.25, 0.5])  # 1.5 m away: nearer the camera, so above the surface.
    drag(page, [0.75, 0.25])  # 2.5 m away: below it.

    expect(cells(page).nth(7)).to_have_text("surface")
    expect(cells(page, 1).nth(7)).to_have_text(re.compile(r"^\+(49\d|50\d) mm$"))
    expect(cells(page, 2).nth(7)).to_have_text(re.compile(r"^−(49\d|50\d) mm$"))
    expect(cells(page, 1).nth(6)).to_have_text(re.compile(r"^−38\d mm"))
    expect(cells(page, 2).nth(6)).to_have_text(re.compile(r"^\+6\d\d mm, \+4\d\d mm$"))

    # One known height corrects the others, and leaves distances alone.
    cells(page, 1).get_by_role("button", name="Calibrate").click()
    page.fill("#calibrate-height", "10in")
    page.get_by_role("button", name="Apply").click()
    expect(cells(page, 1).nth(7)).to_have_text("+254 mm")
    expect(cells(page, 2).nth(7)).to_have_text(re.compile(r"^−2[56]\d mm$"))
    expect(cells(page, 1).nth(2)).to_have_text("1.50 m")

    cells(page, 1).get_by_role("button", name="Set as surface").click()
    expect(cells(page).nth(7)).to_have_text(re.compile("^−"))


def test_tilted_surface_has_no_false_height(page):
    """Points on one tilted plane must all be at zero height."""
    heights = page.evaluate(
        """async () => {
            const { fromSurface, planeNormal } = await import('/measure.js');
            const [a, b, c] = [0.001, -0.003, 3.5];
            const place = (x, y, lift = 0) => ({
                shape: { x, y, width: 0, height: 0 }, frame: [481, 361],
                depth: 1 / (a * x + b * y + c) - lift,
            });
            const camera = { focal: 450, normal: planeNormal([a, b, c], 450, 481, 361) };
            const zero = place(240, 180);
            return [place(20, 20), place(460, 340), place(240, 180, 0.01)]
                .map((point) => fromSurface(point, zero, camera).height);
        }"""
    )
    assert heights[:2] == pytest.approx([0, 0], abs=5e-5)
    assert 0.008 < heights[2] < 0.01


def test_calibrating_from_a_grid(page, tmp_path):
    picture, corners = grid_picture(focal=450, tilt=15, distance=0.3)
    cv2.imwrite(str(tmp_path / "mat.png"), picture)
    page.set_input_files("#file", tmp_path / "mat.png")
    expect(page.locator("#stats")).to_contain_text("fps")
    page.click("#measure")
    expect(page.locator("#stats")).to_contain_text("3.00 m")
    expect(page.locator("#calibrated")).to_be_hidden()
    page.click("#grid-open")
    place = """(svg, [x, y]) => {
        const p = new DOMPoint(x, y).matrixTransform(svg.getScreenCTM());
        return [p.x, p.y];
    }"""
    for corner in corners.tolist():
        page.mouse.click(*page.locator("#grid-overlay").evaluate(place, corner))
    page.fill("#grid-columns", "4")
    page.fill("#grid-rows", "3")
    page.fill("#grid-square", "1 in")
    page.click("#grid-submit")
    expect(page.locator("#grid-message")).to_contain_text("looks like 5 across and 3 down")

    page.fill("#grid-columns", "5")
    page.fill("#grid-distance", "300 mm")
    page.click("#grid-submit")
    expect(page.locator("#grid-message")).to_contain_text("300 mm from the lens")
    assert page.locator("#grid-overlay .found").count() > 30
    page.get_by_role("button", name="Apply").click()

    expect(page.locator("#grid-panel")).to_be_hidden()
    expect(page.locator("#status")).to_contain_text("Calibrated mat.png")
    expect(page.locator("#focal-value")).to_have_text(re.compile(r"^4[45]\d px$"))
    expect(page.locator("#calibrated")).to_be_visible()
    drag(page, [0.5, 0.5])
    expect(cells(page).nth(2)).to_have_text(re.compile(r"^(29|30)\d mm$"))


def test_heights_from_two_pictures(page, tmp_path):
    """Two views 100 mm apart recover heights that neither the model nor one view can."""
    marks = [(0.05, 0.03, 0.05), (0.09, 0.05, 0.012), (0.03, 0.06, 0.0)]
    pictures = {
        "one.png": grid_picture(609, 12, 0.3, (640, 480), move=(0.05, 0), marks=marks),
        "two.png": grid_picture(609, 5, 0.31, (640, 480), move=(-0.05, 0.01), marks=marks),
    }
    page.locator("label:has(> input[value=camera])").click()
    page.evaluate("document.querySelector('#metric').click()")
    for index, (name, (picture, places)) in enumerate(pictures.items()):
        cv2.imwrite(str(tmp_path / name), picture)
        page.evaluate(
            """name => {
                const saved = JSON.parse(localStorage.getItem('calibrations') ?? '{}');
                saved[name] = { scale: 1, focal: 456.75, normal: [0, 0, 1] };
                localStorage.setItem('calibrations', JSON.stringify(saved));
            }""",
            name,
        )
    page.reload()
    expect(page.locator("body[data-ready]")).to_be_attached()
    page.click("#measure")
    place = """(svg, [x, y]) => {
        const p = new DOMPoint(x + 0.5, y + 0.5).matrixTransform(svg.getScreenCTM());
        return [p.x, p.y];
    }"""

    def click(picture, at):
        page.mouse.click(*page.locator(".pair-view svg").nth(picture).evaluate(place, list(at)))

    page.set_viewport_size({"width": 860, "height": 1300})  # Tall: the pictures stack.
    page.click("#pair-open")
    first, second = (page.locator(".pair-view").nth(i).bounding_box() for i in range(2))
    assert second["y"] >= first["y"] + first["height"]
    for index, name in enumerate(pictures):
        page.set_input_files("#file", tmp_path / name)
        expect(page.locator("#stats")).to_contain_text("fps")
        page.get_by_role("button", name=f"Take picture {index + 1}").click()
        expect(page.get_by_role("button", name=f"Retake picture {index + 1}")).to_be_visible()
    for index, (_, places) in enumerate(pictures.values()):
        # Only the first corner has to be the same one.
        for corner in places[[0, 2, 1, 3] if index else [0, 1, 2, 3]].tolist():
            click(index, corner)
    page.fill("#pair-columns", "5")
    page.fill("#pair-rows", "3")
    page.click("#pair-submit")
    expect(page.locator("#pair-message")).to_contain_text("Grids matched")

    views = [places for _, places in pictures.values()]
    for mark in range(len(marks)):
        page.keyboard.down("Shift")  # By hand: these marks are not drawn in the pictures.
        click(0, views[0][4 + mark])
        page.keyboard.up("Shift")
        expect(page.locator(".pair-view .guide")).to_be_attached()
        click(1, views[1][4 + mark])
    rows = page.locator("#pair-rows-body tr")
    expect(rows).to_have_count(3)
    for row, (x, y, height) in zip(rows.all(), marks):
        text = row.locator("td").nth(2).inner_text().replace("−", "-")
        assert float(text.split()[0]) == pytest.approx(height * 1000, abs=1.5)
        seen = re.findall(r"[+-][\d.]+", row.locator("td").nth(6).inner_text().replace("−", "-"))
        assert [float(v) for v in seen] == pytest.approx([x * 1000, -y * 1000], abs=1.5)

    # The straight line between two points at different heights, and its length along the grid.
    page.click("#distance-open")
    click(0, views[0][4])
    expect(page.locator("#pair-message")).to_contain_text("From point 1")
    click(0, views[0][4])
    expect(page.locator("#pair-message")).to_contain_text("same point")
    click(0, views[0][5])
    line = page.locator("#distance-rows tr")
    expect(line).to_have_count(1)
    result, details = (line.locator("td").nth(i).inner_text() for i in (2, 6))
    values = [float(value) for value in re.findall(r"[\d.]+(?= mm)", f"{result} {details}")]
    across = np.subtract(marks[0], marks[1]) * 1000
    assert values == pytest.approx(
        [np.linalg.norm(across), np.hypot(*across[:2]), abs(across[2])], abs=1.5
    )
    expect(page.locator(".pair-view line.distance")).to_have_count(2)
    page.get_by_label("Distance 1 to 2 measured by hand").fill("60 mm")
    distance = line.locator("td").nth(2).inner_text()

    page.keyboard.down("Shift")
    click(0, views[0][4])
    page.keyboard.up("Shift")
    click(1, views[1][4] + [0, 40])
    expect(page.locator("#pair-message")).to_contain_text("does not match")
    expect(rows).to_have_count(3)

    # A saved example gives the same heights in a new page, without a camera or calibration.
    page.get_by_label("Name of height 1").fill("Block")
    page.get_by_label("Height 1 measured by hand").fill("2 in")
    expect(rows.first.locator("td").nth(5)).to_have_text(re.compile(r"^−[01]\.\d mm$"))
    heights = [row.locator("td").nth(2).inner_text() for row in rows.all()]
    with page.expect_download() as download:
        page.click("#pair-save")
    saved = tmp_path / "example.json"
    download.value.save_as(saved)
    page.evaluate("localStorage.clear()")
    page.reload()
    expect(page.locator("body[data-ready]")).to_be_attached()
    page.click("#pair-open")
    expect(page.locator("#pair-save")).to_be_disabled()
    page.set_input_files("#pair-file", saved)
    expect(page.locator("#pair-message")).to_contain_text("Grids matched")
    expect(rows).to_have_count(3)
    assert [row.locator("td").nth(2).inner_text() for row in rows.all()] == heights
    expect(page.get_by_label("Name of height 1")).to_have_value("Block")
    expect(page.get_by_label("Height 1 measured by hand")).to_have_value("50.8 mm")
    expect(line.locator("td").nth(2)).to_have_text(distance)
    expect(page.get_by_label("Distance 1 to 2 measured by hand")).to_have_value("60.0 mm")

    # A file without clicks still brings the pictures back, and a wrong file changes nothing.
    example = json.loads(saved.read_text())
    (tmp_path / "wrong.json").write_text(json.dumps({**example, "views": example["views"][:1]}))
    page.set_input_files("#pair-file", tmp_path / "wrong.json")
    expect(page.locator("#pair-message")).to_contain_text("wrong.json is not a saved")
    expect(rows).to_have_count(3)
    for view in example["views"]:
        view["clicks"] = []
    example.update(columns=None, rows=None, square=None, points=[], distances=[])
    (tmp_path / "pictures.json").write_text(json.dumps(example))
    page.set_input_files("#pair-file", tmp_path / "pictures.json")
    expect(page.locator("#pair-message")).to_contain_text("Picture 1: click the 4 outside corners")
    expect(rows).to_have_count(0)
    expect(page.locator("#pair-save")).to_be_enabled()


def save_speckled_example(tmp_path, focal=609):
    """An example file with a 30 mm high speckled square. Returns its pictures and pixels."""
    tops = [(0.03, 0.082, 0.045, 0.03)]
    marks = [(0.0525, 0.1045, 0.03)]
    shots = [
        grid_picture(609, 12, 0.3, (640, 480), move=(0.04, 0), marks=marks, tops=tops),
        grid_picture(609, 5, 0.31, (640, 480), move=(-0.04, 0.01), marks=marks, tops=tops),
    ]
    example = {
        "format": "da3d-heights", "version": 1, "columns": 5, "rows": 3, "square": 0.0254,
        "points": [], "views": [
            {
                "source": "test", "focal": focal, "clicks": places[:4].tolist(),
                "picture": "data:image/png;base64,"
                + base64.b64encode(cv2.imencode(".png", picture)[1]).decode(),
            }
            for picture, places in shots
        ],
    }
    (tmp_path / "example.json").write_text(json.dumps(example))
    return shots


def test_one_click_measures_a_height_from_two_pictures(page, tmp_path):
    """The page finds the matching spot itself, and says so when it cannot."""
    shots = save_speckled_example(tmp_path)
    page.click("#pair-open")
    expect(page.locator("#pair-steps [aria-current]")).to_have_text("Take 2 pictures")
    page.set_input_files("#pair-file", tmp_path / "example.json")
    message = page.locator("#pair-message")
    expect(message).to_contain_text("The grid is 0 mm", timeout=20000)
    expect(page.locator("#pair-steps [aria-current]")).to_have_text("Measure, or scan an object")
    assert page.locator(".pair-view").first.locator(".spot").count() > 20
    expect(page.locator("#pair-highest")).to_have_text(re.compile(r"^(29|3[0-3])\.\d mm$"))

    place = """(svg, [x, y]) => {
        const p = new DOMPoint(x + 0.5, y + 0.5).matrixTransform(svg.getScreenCTM());
        return [p.x, p.y];
    }"""
    first = page.locator(".pair-view svg").first

    page.mouse.click(*first.evaluate(place, shots[0][1][4].tolist()))
    rows = page.locator("#pair-rows-body tr")
    expect(rows).to_have_count(1)
    expect(rows.first.locator("td").nth(2)).to_have_text(re.compile(r"^\+(29|30)\.\d mm$"))

    # The middle of a plain square cannot be matched, so it is never given a height.
    plain = shots[0][1][0] * 0.5 + shots[0][1][2] * 0.5
    page.mouse.click(*first.evaluate(place, plain.tolist()))
    expect(message).to_contain_text("This area is plain")
    expect(page.locator(".pair-view .guide")).to_be_attached()
    expect(rows).to_have_count(1)
    page.keyboard.press("Escape")
    expect(message).to_contain_text("click a coloured point")

    # It can take the height of a point that the user says is level with it.
    page.mouse.click(*first.evaluate(place, plain.tolist()))
    expect(message).to_contain_text("This area is plain")
    page.mouse.click(*first.evaluate(place, shots[0][1][4].tolist()))
    expect(rows).to_have_count(2)
    heights = [row.locator("td").nth(2).inner_text() for row in rows.all()]
    assert heights[0] == heights[1]
    expect(rows.nth(1).locator("td").nth(3)).to_have_text("same as point 1")

    with page.expect_download() as download:
        page.click("#pair-download")
    lines = download.value.path().read_text().splitlines()
    assert lines[0].startswith("type,name,unit,value,") and lines[2].endswith("Height 1")
    with page.expect_download() as download:
        page.click("#pair-save")
    download.value.save_as(tmp_path / "again.json")
    page.reload()
    expect(page.locator("body[data-ready]")).to_be_attached()
    page.click("#pair-open")
    page.set_input_files("#pair-file", tmp_path / "again.json")
    expect(rows).to_have_count(2)
    assert [row.locator("td").nth(2).inner_text() for row in rows.all()] == heights
    expect(rows.nth(1).locator("td").nth(3)).to_have_text("same as point 1")
    expect(message).to_contain_text("The grid is 0 mm", timeout=20000)

    rows.first.get_by_role("button", name="Delete").click()
    expect(rows).to_have_count(0)
    expect(message).to_contain_text("1 that used its height")


def test_sessions_save_themselves_and_can_be_returned_to(page, tmp_path):
    shots = save_speckled_example(tmp_path)
    for index, (picture, _) in enumerate(shots):
        cv2.imwrite(str(tmp_path / f"{index}.png"), picture)
    page.evaluate(
        """localStorage.setItem('calibrations', JSON.stringify(
            { '0.png': { scale: 1, focal: 456.75, normal: [0, 0, 1] } }))"""
    )
    place = """(svg, [x, y]) => {
        const p = new DOMPoint(x + 0.5, y + 0.5).matrixTransform(svg.getScreenCTM());
        return [p.x, p.y];
    }"""
    message = page.locator("#pair-message")
    saved = page.locator("#session-saved")
    listed = page.locator("#session-list option")
    rows = page.locator("#pair-rows-body tr")
    name = page.locator("#session-name")

    def reload():
        page.reload()
        expect(page.locator("body[data-ready]")).to_be_attached()
        page.click("#pair-open")

    def choose(text):
        option = listed.filter(has_text=text)
        page.select_option("#session-list", option.get_attribute("value"))

    reload()
    expect(listed).to_have_text(["None yet"])
    page.set_input_files("#pair-file", tmp_path / "example.json")
    expect(message).to_contain_text("The grid is 0 mm", timeout=20000)
    spot = page.locator(".pair-view svg").first.evaluate(place, shots[0][1][4].tolist())
    page.mouse.click(*spot)
    expect(rows).to_have_count(1)
    name.fill("Shoe insert")
    page.get_by_label("Name of height 1").fill("Arch")
    page.get_by_label("Height 1 measured by hand").fill("30 mm")
    expect(listed.filter(has_text="Shoe insert")).to_contain_text("1 height)")
    expect(saved).to_contain_text("Saved in this browser")
    height = rows.first.locator("td").nth(2).inner_text()
    page.wait_for_timeout(500)

    def check_insert():
        expect(rows).to_have_count(1, timeout=20000)
        expect(name).to_have_value("Shoe insert")
        expect(page.get_by_label(re.compile("Name of height"))).to_have_value("Arch")
        expect(page.get_by_label(re.compile("measured by hand"))).to_have_value("30.0 mm")
        expect(rows.first.locator("td").nth(2)).to_have_text(height)
        expect(page.locator("#session-list option:checked")).to_contain_text("Shoe insert")

    # A reload loses nothing.
    reload()
    expect(rows).to_have_count(0)
    choose("Shoe insert")
    check_insert()

    # Changing the grid, or taking a new picture, leaves measured heights in their session.
    expect(page.locator("#pair-columns")).to_be_hidden()  # Folded away once it is done.
    expect(page.locator("#pair-ready")).to_contain_text("5 × 3 squares of 25.4 mm")
    page.click("#setup-open")
    page.fill("#pair-columns", "4")
    expect(message).to_contain_text("saved as “Shoe insert”")
    expect(rows).to_have_count(0)
    expect(name).to_have_value("Shoe insert (2)")
    expect(listed).to_have_count(3)
    choose("1 height)")
    check_insert()
    expect(page.locator("#pair-columns")).to_have_value("5")
    page.set_input_files("#file", tmp_path / "0.png")
    expect(page.locator("#stats")).to_contain_text("fps")
    page.get_by_role("button", name="Retake picture 1").click()
    expect(page.get_by_role("button", name="Take picture 2", exact=True)).to_be_visible()
    expect(message).to_contain_text("saved as “Shoe insert”")
    expect(name).to_have_value(re.compile("^Session "))

    # A session that cannot be worked out again, such as with the server down, is not overwritten.
    # The reply about the picture just taken comes late, and must not hide the reason.
    page.route("**/api/grid*", lambda route: route.fulfill(status=200, json={"error": "No grid."}))
    choose("1 height)")
    expect(message).to_contain_text("“Shoe insert” is unchanged")
    page.wait_for_timeout(600)
    page.unroute("**/api/grid*")
    reload()
    expect(listed.filter(has_text="1 height)")).to_have_count(1)
    choose("1 height)")
    check_insert()

    # New session clears the page; deleting asks first and removes only the open session.
    page.click("#session-new")
    expect(page.get_by_role("button", name="Take picture 1", exact=True)).to_be_visible()
    expect(page.locator("#session-delete")).to_be_disabled()
    choose("1 height)")
    check_insert()
    page.click("#session-delete")  # Playwright answers no.
    expect(listed).to_have_count(3)
    page.once("dialog", lambda dialog: dialog.accept())
    page.click("#session-delete")
    expect(listed).to_have_count(2)
    expect(rows).to_have_count(0)
    page.wait_for_timeout(600)
    reload()
    expect(listed.filter(has_text="1 height)")).to_have_count(0)


def test_an_object_is_scanned_by_a_click_or_a_traced_outline(page, tmp_path):
    pictures, _, at, _ = insert_pictures()
    corners = [grid_picture(660, tilt, 0.45, (640, 480), move=(x, 0))[1] for tilt, x in ((8, 0.05), (4, -0.05))]
    (tmp_path / "insert.json").write_text(json.dumps({
        "format": "da3d-heights", "version": 1, "columns": 5, "rows": 3, "square": 0.0254, "points": [],
        "name": "Insert", "views": [
            {
                "source": "test", "focal": 660, "clicks": places[:4].tolist(),
                "picture": "data:image/png;base64,"
                + base64.b64encode(cv2.imencode(".png", picture)[1]).decode(),
            }
            for picture, places in zip(pictures, corners)
        ],
    }))
    place = """(svg, [x, y]) => {
        const p = new DOMPoint(x + 0.5, y + 0.5).matrixTransform(svg.getScreenCTM());
        return [p.x, p.y];
    }"""
    first = page.locator(".pair-view svg").first
    message = page.locator("#pair-message")
    summary = page.locator("#scan-summary")
    here = page.locator("#pair-under")

    def point(pixel):
        return first.evaluate(place, [float(value) for value in pixel])

    page.click("#pair-open")
    expect(page.locator("#scan-pick")).to_be_disabled()
    page.set_input_files("#pair-file", tmp_path / "insert.json")
    expect(message).to_contain_text("The grid is 0 mm", timeout=20000)

    page.click("#scan-pick")
    expect(page.locator("#scan-pick")).to_have_attribute("aria-pressed", "true")
    page.mouse.click(*point([20, 460]))  # Bare mat.
    expect(message).to_contain_text("Nothing raised", timeout=20000)
    page.click("#scan-pick")
    page.mouse.click(*point(at))
    sizes = r"1(0[4-9]|1[0-4]) mm long, (5[5-9]|6[0-4])\.\d mm wide"
    expect(summary).to_have_text(re.compile(sizes), timeout=20000)
    expect(page.locator(".pair-view image")).to_have_count(1)
    expect(page.locator(".pair-view .spot")).to_have_count(0)
    page.mouse.move(*point(at))
    expect(here).to_have_text(re.compile(r"^Here: \+(7|8)\.\d mm"))
    expect(page.locator("#loupe")).to_be_hidden()
    url = page.locator(".pair-view image").get_attribute("href")
    painted = cv2.imdecode(
        np.frombuffer(base64.b64decode(url.split(",")[1]), np.uint8), cv2.IMREAD_UNCHANGED
    )
    rows, columns = painted.shape[:2]
    low, high = painted[rows // 2, columns // 2], painted[rows // 2, 6]
    assert low[1] > low[2] and high[2] > low[2]  # Green or blue in the hollow, redder on the rim.
    assert painted[0, 0, 3] == 0
    with page.expect_download() as download:
        page.get_by_role("button", name="Points").click()
    lines = download.value.path().read_text().splitlines()
    assert lines[0] == "x_mm,y_mm,height_mm,measured"
    rows = [[float(value) for value in line.split(",")] for line in lines[1:]]
    assert len(rows) > 5000
    assert max(row[0] for row in rows) - min(row[0] for row in rows) == pytest.approx(60, abs=5)

    # Both ends can be anywhere on the scan. The exact answer here is 76.2 mm.
    page.click("#distance-open")
    page.mouse.click(*point(np.add(at, [0, -60])))
    expect(message).to_contain_text("From point")
    page.mouse.click(*point(np.add(at, [0, 60])))
    expect(page.locator("#distance-rows tr")).to_have_count(1)
    expect(page.locator("#distance-rows td").nth(2)).to_have_text(re.compile(r"^7[4-8]\.\d mm"))
    page.locator("#pair-rows-body tr").first.get_by_role("button", name="Delete").click()
    expect(page.locator("#distance-rows tr")).to_have_count(0)
    page.locator("#pair-rows-body tr").first.get_by_role("button", name="Delete").click()

    # It comes back with its session, without choosing the object again.
    expect(page.locator("#session-list option:checked")).to_contain_text("0 heights, scan)")
    page.wait_for_timeout(500)
    page.reload()
    expect(page.locator("body[data-ready]")).to_be_attached()
    page.click("#pair-open")
    option = page.locator("#session-list option").filter(has_text="Insert")
    page.select_option("#session-list", option.get_attribute("value"))
    expect(summary).to_have_text(re.compile(sizes), timeout=20000)

    # Everything goes into one file, and the choices are kept until it is done.
    page.click("#export-open")
    expect(page.locator("#export-smoothing")).to_have_value("light")
    page.locator("#export-form input[name=photo]").uncheck()
    with page.expect_download() as download:
        page.click("#export-save")
    assert download.value.suggested_filename == "Insert.zip"
    with zipfile.ZipFile(download.value.path()) as bundle:
        assert set(bundle.namelist()) == {
            "height_map.png", "normal_map.png", "outline.svg", "outline.dxf", "model.stl",
            "measurements.csv", "README.txt",
        }
        assert bundle.read("measurements.csv").decode().splitlines()[1].startswith("length,Scan,mm,1")
    expect(page.locator("#export")).to_be_hidden()

    page.click("#scan-all")
    expect(summary).to_have_text(re.compile(r"^(3\d\d|4[0-3]\d) mm long"), timeout=20000)

    page.locator("#scan-rows").get_by_role("button", name="Remove").click()
    expect(page.locator("#export-open")).to_be_disabled()
    expect(summary).to_be_hidden()
    expect(page.locator(".pair-view .spot").first).to_be_attached()
    page.click("#scan-trace")
    x, y = at
    for corner in [(x - 20, y - 30), (x + 20, y - 30), (x + 20, y + 30), (x, y), (x - 20, y + 30)]:
        page.mouse.click(*point(corner))
    expect(message).to_contain_text("double-click")
    page.keyboard.press("Backspace")
    page.keyboard.press("Backspace")
    page.mouse.click(*point((x - 20, y + 30)))
    page.mouse.click(*point((x - 19, y - 29)))  # Close to the first point.
    expect(page.locator("#loupe")).to_be_hidden()
    expect(summary).to_have_text(re.compile(r"(3[89]|4[0-3])\.\d mm long, 2[6-9]\.\d mm wide"), timeout=20000)
    page.keyboard.press("Escape")
    page.click("#scan-trace")
    page.keyboard.press("Escape")
    expect(page.locator("#scan-trace")).to_have_attribute("aria-pressed", "false")
    expect(summary).to_be_visible()


def test_the_grid_is_recognised_in_new_pictures(page, tmp_path):
    """After the corners are clicked once, new pictures need no clicks on the grid."""
    # Print on the mat, so that it can be told from any other grid.
    print_ = [(-0.08, -0.06, 0.04, 0), (0.14, 0.01, 0.03, 0), (0.0, 0.085, 0.035, 0), (0.09, -0.05, 0.03, 0)]
    block = [(0.03, 0.082, 0.045, 0.03)]
    shots = [
        grid_picture(609, 12, 0.3, (640, 480), move=(0.04, 0), tops=print_),
        grid_picture(609, 5, 0.31, (640, 480), move=(-0.04, 0.01), tops=print_),
        grid_picture(609, 8, 0.32, (640, 480), move=(0.05, 0.01), tops=print_[:2] + print_[3:] + block),
        grid_picture(609, 10, 0.3, (640, 480), move=(-0.03, 0), tops=print_[:2] + print_[3:] + block),
    ]
    for index, (picture, _) in enumerate(shots):
        cv2.imwrite(str(tmp_path / f"{index}.png"), picture)
    page.evaluate(
        """localStorage.setItem('calibrations', JSON.stringify(Object.fromEntries([0, 1, 2, 3].map(
            (i) => [`${i}.png`, { scale: 1, focal: 456.75, normal: [0, 0, 1] }]))))"""
    )
    page.reload()
    expect(page.locator("body[data-ready]")).to_be_attached()
    page.click("#measure")
    page.click("#pair-open")
    message = page.locator("#pair-message")

    def take(index, shot):
        page.set_input_files("#file", tmp_path / f"{shot}.png")
        expect(page.locator("#stats")).to_contain_text("fps")
        page.wait_for_timeout(300)
        page.get_by_role("button", name=f"ake picture {index + 1}").click()

    take(0, 0)
    take(1, 1)
    expect(message).to_contain_text("Picture 1: click")
    place = """(svg, [x, y]) => {
        const p = new DOMPoint(x + 0.5, y + 0.5).matrixTransform(svg.getScreenCTM());
        return [p.x, p.y];
    }"""
    page.fill("#pair-columns", "5")
    page.fill("#pair-rows", "3")
    for corner in shots[0][1][:4].tolist():
        page.mouse.click(*page.locator(".pair-view svg").first.evaluate(place, corner))
    expect(message).to_contain_text("Grids matched", timeout=20000)  # Picture 2 needed no clicks.

    page.reload()
    expect(page.locator("body[data-ready]")).to_be_attached()
    page.click("#pair-open")
    take(0, 2)
    take(1, 3)
    expect(message).to_contain_text("The grid is 0 mm", timeout=20000)
    expect(page.locator("#pair-columns")).to_have_value("5")
    for index in range(2):
        points = page.locator(".pair-view .block").nth(index).get_attribute("points")
        corners = [[float(v) - 0.5 for v in point.split(",")] for point in points.split()]
        assert corners == pytest.approx(shots[2 + index][1][:4], abs=2.5)

    page.click("#setup-open")
    page.click("#pair-restart")
    expect(message).to_contain_text("Picture 1: click")


def test_the_live_camera_can_be_the_second_picture(page, tmp_path):
    """Heights follow the camera as it moves, and a kept picture works like any other pair."""
    print_ = [(-0.08, -0.06, 0.04, 0), (0.14, 0.01, 0.03, 0), (0.0, 0.085, 0.035, 0)]
    tops = [*print_, (0.03, 0.082, 0.045, 0.03)]
    marks = [(0.0525, 0.1045, 0.03), (0.14, 0.01, 0.0)]
    shots = [
        grid_picture(609, tilt, 0.3, (640, 480), move=(x, 0), tops=tops, marks=marks)
        for tilt, x in ((10, 0.04), (9, 0.03), (7, -0.02), (6, -0.04))
    ]
    for index, (picture, _) in enumerate(shots):
        cv2.imwrite(str(tmp_path / f"{index}.png"), picture)
    blank = np.full((480, 640), 128, np.uint8)
    cv2.imwrite(str(tmp_path / "4.png"), blank)
    page.evaluate(
        """localStorage.setItem('calibrations', JSON.stringify(Object.fromEntries([0, 1, 2, 3, 4].map(
            (i) => [`${i}.png`, { scale: 1, focal: 456.75, normal: [0, 0, 1] }]))))"""
    )
    page.reload()
    expect(page.locator("body[data-ready]")).to_be_attached()
    page.click("#measure")
    page.click("#pair-open")
    message, hint = page.locator("#pair-message"), page.locator("#live-moved output")
    live, rows = page.locator("#pair-live"), page.locator("#pair-rows-body tr")
    sides = page.locator(".pair-view svg")
    place = """(svg, [x, y]) => {
        const p = new DOMPoint(x + 0.5, y + 0.5).matrixTransform(svg.getScreenCTM());
        return [p.x, p.y];
    }"""

    def point_camera(shot):
        page.set_input_files("#file", tmp_path / f"{shot}.png")
        expect(page.locator("#stats")).to_contain_text("fps")

    def click(pixel):
        page.mouse.click(*sides.first.evaluate(place, list(pixel)))

    expect(live).to_be_disabled()
    point_camera(0)
    page.wait_for_timeout(300)
    page.get_by_role("button", name="Take picture 1").click()
    live.click()
    page.fill("#pair-columns", "5")
    page.fill("#pair-rows", "3")
    for corner in shots[0][1][:4]:
        click(corner)
    page.click("#pair-submit")
    expect(message).to_contain_text("slide the camera sideways", timeout=20000)
    expect(page.locator("#height-open")).to_have_attribute("title", "Slide the camera sideways first.")
    point_camera(1)
    expect(hint).to_contain_text(re.compile(r"^1\d\.\d mm of .*Slide further"), timeout=20000)

    point_camera(2)
    expect(hint).to_contain_text("Measuring", timeout=20000)
    for count, pixel in enumerate(shots[0][1][4:], 1):
        click(pixel)
        expect(rows).to_have_count(count)
    height = rows.first.locator("td").nth(2)
    expect(height).to_have_text(re.compile(r"^\+(29|30)\.\d mm$"))
    expect(rows.nth(1).locator("td").nth(2)).to_have_text(re.compile(r"^[+−]?0\.\d mm$"))
    error = rows.first.locator("td").nth(3)
    before = error.inner_text()

    # Typing is not interrupted while the numbers follow the camera.
    known = page.get_by_label("Height 1 measured by hand")
    known.press_sequentially("30")
    point_camera(3)
    expect(error).not_to_have_text(before, timeout=20000)
    known.press_sequentially(" mm")
    expect(known).to_have_value("30 mm")
    expect(rows.first.locator("td").nth(5)).to_have_text(re.compile(r"^[+−]?\d\.\d mm$"))
    expect(height).to_have_text(re.compile(r"^\+(29|30)\.\d mm$"))

    # A hand in the way changes nothing, and the last good picture is the one that is kept.
    point_camera(4)
    expect(hint).to_contain_text("Cannot see the grid", timeout=20000)
    expect(sides.nth(1).locator("*")).to_have_count(0)
    last = height.inner_text()
    page.get_by_role("button", name="Keep this picture").click()
    expect(message).to_contain_text("The grid is 0 mm", timeout=20000)
    expect(height).to_have_text(last)
    assert page.locator(".pair-view .spot").count() > 20
    seen = sides.nth(1).locator(".block").get_attribute("points")
    corners = [[float(v) - 0.5 for v in point.split(",")] for point in seen.split()]
    assert corners == pytest.approx(shots[3][1][:4], abs=2.5)
    expect(page.locator("#session-saved")).to_contain_text("Saved in this browser")

    # It is an ordinary session from here on.
    name = page.locator("#session-list option").nth(1).get_attribute("value")
    page.reload()
    expect(page.locator("body[data-ready]")).to_be_attached()
    page.click("#pair-open")
    page.select_option("#session-list", name)
    expect(rows).to_have_count(2, timeout=20000)
    expect(height).to_have_text(last)
    expect(message).to_contain_text("The grid is 0 mm", timeout=20000)

    # Carrying on live leaves the saved session as it was, and scanning keeps the picture.
    point_camera(2)
    live.click()
    expect(message).to_contain_text("Your earlier heights are saved")
    expect(hint).to_contain_text("Measuring", timeout=20000)
    expect(rows).to_have_count(2)
    page.click("#scan-pick")
    expect(message).to_contain_text("click the middle of the object")
    expect(page.locator("#live-moved")).to_be_hidden()
    expect(page.locator("#session-list option")).to_have_count(3)

    # Restarting the camera does not end live mode, but stopping it does.
    page.keyboard.press("Escape")
    live.click()
    for _ in range(5):
        point_camera(2)
    expect(hint).to_contain_text("Measuring", timeout=20000)
    page.evaluate("document.getElementById('stop').click()")
    expect(message).to_contain_text("Press Start first")
    expect(live).to_be_visible()


def test_a_known_height_corrects_the_focal_length(page, tmp_path):
    shots = save_speckled_example(tmp_path, focal=570)
    page.evaluate(
        """localStorage.setItem('calibrations', JSON.stringify(
            { test: { scale: 2, focal: 427.5, normal: [0, 0.1, 0.995] } }))"""
    )
    page.reload()
    expect(page.locator("body[data-ready]")).to_be_attached()
    page.click("#pair-open")
    page.set_input_files("#pair-file", tmp_path / "example.json")
    message = page.locator("#pair-message")
    expect(message).to_contain_text("The grid is 0 mm", timeout=20000)
    place = """(svg, [x, y]) => {
        const p = new DOMPoint(x + 0.5, y + 0.5).matrixTransform(svg.getScreenCTM());
        return [p.x, p.y];
    }"""
    first = page.locator(".pair-view svg").first
    page.mouse.click(*first.evaluate(place, shots[0][1][4].tolist()))
    rows = page.locator("#pair-rows-body tr")
    expect(rows.first.locator("td").nth(2)).to_have_text(re.compile(r"^\+2[789]\.\d mm$"))

    calibrate = rows.first.get_by_role("button", name="Calibrate")
    known = page.get_by_label("Height 1 measured by hand")
    known.fill("5 mm")
    expect(calibrate).to_be_disabled()
    known.fill("80 mm")
    calibrate.click()
    expect(message).to_contain_text("No sensible focal length")
    known.fill("30 mm")
    calibrate.click()
    expect(message).to_contain_text("saved for this camera")
    expect(rows.first.locator("td").nth(2)).to_have_text("+30.0 mm")
    expect(page.locator("#pair-under")).to_have_text(re.compile(r"points found|\+30"), timeout=20000)
    page.set_viewport_size({"width": 1240, "height": 1290})
    table = page.locator("#pair-results")
    assert table.evaluate("box => box.scrollWidth <= box.clientWidth")  # No button is cut off.
    saved = page.evaluate("JSON.parse(localStorage.getItem('calibrations')).test")
    assert saved["focal"] == pytest.approx(456.75, rel=0.025)
    assert saved["scale"] == pytest.approx(2 * saved["focal"] / 427.5)


def test_switching_source_mid_frame_keeps_working(page, monkeypatch):
    """The old connection can vanish while its last frame is still being processed."""
    infer = FakeEstimator.infer_depth
    monkeypatch.setattr(
        FakeEstimator, "infer_depth", lambda self, image: time.sleep(0.06) or infer(self, image)
    )
    begin(page, "pattern")
    for _ in range(6):
        page.set_input_files("#file", TEST_IMAGE)
        page.wait_for_timeout(150)
        expect(page.locator("#status")).not_to_contain_text("Lost the connection")
    expect(page.locator("#stats")).to_contain_text("fps")


def test_the_toolbox_enables_the_tools_of_the_mode(page):
    estimate = ["#measure", "#surface-open", "#grid-open", "#object-open"]
    exact = ["#height-open", "#distance-open", "#scan-pick", "#scan-trace", "#scan-all", "#export-open"]
    expect(page.locator("#pair-close")).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#measure")).to_be_enabled()
    for tool in exact + estimate[1:3]:
        expect(page.locator(tool)).to_be_disabled()
        assert page.locator(tool).get_attribute("title")  # Says why.
    page.click("#measure")
    for tool in estimate:
        expect(page.locator(tool)).to_be_enabled()
    page.click("#pair-open")
    for tool in estimate + exact:
        expect(page.locator(tool)).to_be_disabled()
    expect(page.locator("#height-open")).to_have_attribute(
        "title", "Take two pictures and match the grid first."
    )
    page.click("#pair-close")
    expect(page.locator("#measure")).to_be_enabled()


def test_two_pictures_need_a_calibrated_camera(page):
    begin(page, "pattern")
    page.click("#measure")
    page.click("#pair-open")
    page.get_by_role("button", name="Take picture 1").click()
    expect(page.locator("#pair-message")).to_contain_text("Calibrate from grid")
    page.get_by_role("button", name="Live view").click()
    expect(page.locator("#overlay")).to_be_visible()


def test_the_camera_shows_where_the_next_picture_goes(page):
    canvases = page.locator(".pair-view canvas")
    look = """(canvas) => {
        const { data } = canvas.getContext('2d').getImageData(0, 0, canvas.width, canvas.height);
        return data.some(Boolean) ? canvas.toDataURL() : '';
    }"""

    def is_moving(index):
        before = canvases.nth(index).evaluate(look)
        page.wait_for_timeout(400)
        after = canvases.nth(index).evaluate(look)
        return bool(before and after) and before != after

    def is_blank(index):
        return canvases.nth(index).evaluate(look) == ""

    # It starts as soon as the camera does, and needs no calibration.
    page.click("#pair-open")
    assert is_blank(0)
    begin(page, "pattern")
    assert is_moving(0) and is_blank(1)
    page.get_by_role("button", name="Take picture 1").click()
    expect(page.locator("#pair-message")).to_contain_text("Calibrate from grid")
    assert is_moving(0)

    page.click("#stop")
    page.wait_for_timeout(200)
    assert is_blank(0)

    page.evaluate("""localStorage.setItem('calibrations', JSON.stringify(
        { pattern: { scale: 1, focal: 450, normal: [0, 0, 1] }, 'Test pattern': { scale: 1, focal: 450, normal: [0, 0, 1] } }))""")
    page.reload()
    expect(page.locator("body[data-ready]")).to_be_attached()
    begin(page, "pattern")
    page.click("#pair-open")
    page.get_by_role("button", name="Take picture 1").click()
    page.wait_for_timeout(200)
    assert not is_moving(0) and is_moving(1)
    page.click("#pair-live")
    assert is_moving(1)
    page.get_by_role("button", name="Take picture 2").click()
    page.wait_for_timeout(200)
    assert not is_moving(0) and not is_moving(1)
