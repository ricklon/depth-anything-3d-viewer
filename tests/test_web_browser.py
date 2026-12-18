"""Drives the real page in Chromium with a fake model and Chromium's fake camera."""

import re
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
playwright_api = pytest.importorskip("playwright.sync_api")

import uvicorn  # noqa: E402
from web_fakes import INFO, FakeEstimator  # noqa: E402

from da3d.web.server import create_app  # noqa: E402

pytestmark = pytest.mark.browser
expect = playwright_api.expect
TEST_IMAGE = Path(__file__).parent / "data" / "test_image.jpg"
GRAPHICS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
CAMERA = ["--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream"]


@pytest.fixture(scope="module")
def url():
    config = uvicorn.Config(create_app(FakeEstimator, INFO), port=0, log_level="warning")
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

    expect(page.locator("#stats")).to_contain_text("1.0–3.0 m")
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


def begin_measuring(page):
    begin(page, "pattern")
    page.click("#measure")
    expect(page.locator("#stats")).to_contain_text("1.0–3.0 m")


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
    expect(cells(page).nth(4)).to_have_text("1.02 m × 77 cm")
    expect(cells(page).nth(5)).to_have_text("1.55 m – 2.45 m")


def test_calibration_corrects_every_reading_and_is_remembered(page):
    begin_measuring(page)
    drag(page, [0.5, 0.5])
    drag(page, [0.25, 0.25], [0.75, 0.75])
    page.get_by_role("button", name="Calibrate").nth(1).click()
    page.fill("#calibrate-distance", "50")
    page.fill("#calibrate-width", "32")
    page.get_by_role("button", name="Apply").click()

    expect(cells(page).nth(2)).to_have_text("50 cm")
    expect(cells(page, 1).nth(4)).to_have_text("32 cm × 24 cm")
    choose_view(page, "mesh")
    expect(page.locator("#command")).to_contain_text("--metric-depth-scale 0.25")

    page.reload()
    expect(cells(page).nth(2)).to_have_text("50 cm")
    page.get_by_role("button", name="Calibrate").first.click()
    page.get_by_role("button", name="Remove calibration").click()
    expect(cells(page).nth(2)).to_have_text("2.00 m")


def test_calibration_rejects_impossible_numbers(page):
    begin_measuring(page)
    drag(page, [0.25, 0.25], [0.75, 0.75])
    page.get_by_role("button", name="Calibrate").click()
    page.fill("#calibrate-width", "90000")
    page.get_by_role("button", name="Apply").click()

    expect(page.locator("#calibrate-error")).to_contain_text("does not fit")
    page.keyboard.press("Escape")
    expect(cells(page).nth(4)).to_have_text("1.02 m × 77 cm")


def test_measurements_can_be_renamed_exported_and_deleted(page):
    begin_measuring(page)
    drag(page, [0.5, 0.5])
    page.get_by_label("Name of measurement 1").fill('Desk, "front"')
    with page.expect_download() as download:
        page.click("#download-measurements")
    lines = Path(download.value.path()).read_text().splitlines()
    assert lines[0].startswith("name,type,source,time,unit,depth")
    assert lines[1].startswith('"Desk, ""front""",point,Test pattern,')
    unit, depth = lines[1].split(",")[-10:-8]
    assert unit == "m"
    assert float(depth) == pytest.approx(2.0, abs=0.01)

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
    expect(page.get_by_role("button", name="Calibrate")).to_be_hidden()
