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
    page = browser.new_page(viewport={"width": 1280, "height": 900})
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
    page.goto(url)
    expect(page.locator("body[data-ready]")).to_be_attached()
    yield page
    page.close()
    assert problems == []


def begin(page, source):
    page.select_option("#source", source)
    page.click("#start")
    expect(page.locator("#stats")).to_contain_text("fps")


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

    page.get_by_text("Points", exact=True).click()
    page.locator("#detail").fill("4")
    page.locator("#depth-scale").fill("1.2")
    expect(command).to_contain_text("--subsample 1 --display-mode pointcloud --depth-scale 1.2")

    page.get_by_text("2D depth", exact=True).click()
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
