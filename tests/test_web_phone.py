"""Measures with the phone layout in Chromium, using real touch events."""

import base64
import json
import re
import shutil
import threading
import time
import zipfile

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
playwright_api = pytest.importorskip("playwright.sync_api")

from test_web_browser import browser, served, url  # noqa: E402, F401
from web_fakes import grid_picture  # noqa: E402

from da3d.web import server  # noqa: E402
from da3d.web.match import Abandoned, is_abandoned  # noqa: E402

pytestmark = pytest.mark.browser
expect = playwright_api.expect
PHONE = {
    "viewport": {"width": 393, "height": 760}, "device_scale_factor": 2, "is_mobile": True,
    "has_touch": True,
}
# Printing that makes the mat recognisable, and a 30 mm high block.
TOPS = [(-0.08, -0.06, 0.04, 0), (0.14, 0.01, 0.03, 0), (0.0, 0.085, 0.035, 0), (0.03, 0.082, 0.045, 0.03)]
MARKS = [(0.0525, 0.1045, 0.03), (0.14, 0.01, 0.0)]


# Playwright's own way to wait is blocked by the page's security policy.
PAGE_IS_KEPT = """() => new Promise((done) => {
    const check = () => (navigator.serviceWorker.controller?.state === 'activated' ? done() : setTimeout(check, 50));
    check();
})"""


def shot(tilt, x, tops=TOPS):
    return grid_picture(609, tilt, 0.3, (640, 480), move=(x, 0), tops=tops, marks=MARKS)


@pytest.fixture
def phone(browser, url):  # noqa: F811
    context = browser.new_context(**PHONE)
    context.add_init_script("localStorage.timer ??= 'off'")  # Its own tests turn it on.
    page = context.new_page()
    problems = []
    page.on("pageerror", lambda error: problems.append(str(error)))
    page.on("console", lambda m: problems.append(m.text) if m.type == "error" else None)
    page.goto(url)
    expect(page.locator("body[data-ready]")).to_be_attached()
    yield page
    context.close()
    assert problems == []


class Finger:
    def __init__(self, page):
        self.page = page
        self.session = page.context.new_cdp_session(page)

    def send(self, kind, *points):
        touches = [{"x": x, "y": y, "id": index} for index, (x, y) in enumerate(points)]
        self.session.send("Input.dispatchTouchEvent", {"type": kind, "touchPoints": touches})

    def at(self, pixel):
        """Where a pixel of the shown picture is on the screen."""
        return self.page.locator(".pair-view.shown svg").evaluate(
            """(svg, [x, y]) => {
                const p = new DOMPoint(x + 0.5, y + 0.5).matrixTransform(svg.getScreenCTM());
                return [p.x, p.y];
            }""",
            [float(value) for value in pixel],
        )

    def place(self, pixel, start=(25, 18)):
        """Touch beside a pixel, drag to it, then lift."""
        x, y = self.at(pixel)
        self.send("touchStart", (x + start[0], y + start[1]))
        self.send("touchMove", (x + start[0] / 2, y + start[1] / 2))
        self.send("touchMove", (x, y))
        expect(self.page.locator("#loupe")).to_be_visible()
        self.send("touchEnd")
        expect(self.page.locator("#loupe")).to_be_hidden()
        self.page.wait_for_timeout(150)  # Chromium drops a tap that comes sooner than any finger could.


def camera(page, folder, picture):
    """Point the camera at a picture. It keeps its name, so it is the same camera."""
    folder.mkdir(exist_ok=True)
    cv2.imwrite(str(folder / "camera.png"), picture)
    key = page.locator("#bar-main")
    # The old picture stays until the camera restarts, and the key says so for a moment then.
    key.evaluate(
        """(key) => { window.restarted = new Promise((done) => {
            new MutationObserver((_, watcher) => {
                if (key.textContent === 'Start camera') { watcher.disconnect(); done(); }
            }).observe(key, { childList: true });
        }); }"""
    )
    page.set_input_files("#file", folder / "camera.png")
    page.evaluate("window.restarted")
    expect(key).not_to_have_text("Start camera")


def fits(page):
    """Nothing is cut off, and every key is big enough to touch."""
    sizes = page.evaluate(
        """() => ({
            wide: document.documentElement.scrollWidth - innerWidth,
            tall: document.documentElement.scrollHeight - innerHeight,
            small: [...document.querySelectorAll('button, select, input:not([type=radio], [type=checkbox])')]
                .filter((key) => key.checkVisibility() && key.getBoundingClientRect().height < 44)
                .map((key) => key.id || key.textContent),
        })"""
    )
    assert sizes == {"wide": 0, "tall": 0, "small": []}


def test_a_new_phone_is_set_up_and_then_measures_by_sliding(phone, tmp_path):
    finger = Finger(phone)
    title, text = phone.locator("#guide-title"), phone.locator("#pair-message")
    main, side = phone.locator("#bar-main"), phone.locator("#bar-side")
    rows = phone.locator("#pair-rows-body tr")
    expect(title).to_have_text("Start the camera")
    fits(phone)

    # First one tilted picture of the mat, to learn the focal length.
    tilted, corners = shot(35, 0, TOPS[:3])
    camera(phone, tmp_path / "tilted", tilted)
    expect(title).to_have_text("Set up this camera")
    fits(phone)
    main.tap()
    expect(title).to_have_text("Mark the mat")
    expect(main).to_have_text("0 of 4 corners")
    expect(main).to_be_disabled()
    finger.place(corners[0])
    finger.place(corners[1])
    expect(main).to_have_text("2 of 4 corners")
    finger.place(corners[0] + [0, 60])
    side.tap()
    expect(main).to_have_text("2 of 4 corners")
    finger.place(corners[2])
    finger.place(corners[3])
    expect(title).to_have_text("Check the squares")
    expect(phone.locator("#pair-columns")).to_have_value("5")  # Counted by itself.
    expect(phone.locator("#pair-rows")).to_have_value("3")
    fits(phone)
    main.tap()
    expect(text).to_contain_text("This camera is set up")
    saved = phone.evaluate("JSON.parse(localStorage.getItem('calibrations'))['camera.png']")
    assert saved["focal"] == pytest.approx(609 * 480 / 640, rel=0.03)

    # Then picture 1. The mat is found without touching its corners again.
    pictures = [shot(tilt, x) for tilt, x in ((10, 0.04), (9, 0.025), (6, -0.07))]
    camera(phone, tmp_path / "first", pictures[0][0])
    expect(title).to_have_text("Camera is ready ✓")
    main.tap()
    expect(title).to_have_text("Slide sideways", timeout=20000)
    expect(phone.locator("#guide-pictures button").nth(1)).to_have_attribute("aria-pressed", "true")
    expect(main).to_have_text("Keep this picture")
    expect(main).to_be_disabled()

    # Not far enough, so it waits. Further on it takes picture 2 without a touch.
    camera(phone, tmp_path / "near", pictures[1][0])
    expect(phone.locator("#live-moved output")).to_contain_text("Slide further", timeout=20000)
    fits(phone)
    camera(phone, tmp_path / "far", pictures[2][0])
    expect(title).to_have_text("Measure", timeout=30000)
    expect(phone.locator("#flash.on")).to_be_attached()
    expect(text).to_contain_text("Got it. Touch a corner or mark", timeout=20000)
    expect(phone.locator("#guide-pictures button").first).to_have_attribute("aria-pressed", "true")
    expect(side).to_have_text("Keep sliding")
    fits(phone)

    for count, pixel in enumerate(pictures[0][1][4:], 1):
        finger.place(pixel)
        expect(rows).to_have_count(count, timeout=20000)
    expect(text).to_contain_text(re.compile(r"^Height 2: [+−]?\d\.\d mm, ± "))
    assert float(rows.first.locator("td").nth(2).text_content()[1:-3]) == pytest.approx(30, abs=1.5)

    # A known height makes the focal length exact, from the results sheet.
    side.tap()
    expect(phone.locator("#results")).to_be_visible()
    fits(phone)
    phone.get_by_label("Height 1 measured by hand").fill("30")
    rows.first.get_by_role("button", name="Calibrate").tap()
    expect(rows.first.locator("td").nth(2)).to_have_text("+30.0 mm", timeout=20000)
    phone.locator("#results .closes").first.tap()
    expect(text).to_contain_text("saved for this camera")
    again = phone.evaluate("JSON.parse(localStorage.getItem('calibrations'))['camera.png']")
    assert again["focal"] == pytest.approx(609 * 480 / 640, rel=0.015)

    # Carrying on does not keep a picture by itself, and the points stay.
    phone.locator("#bar-more").tap()
    fits(phone)
    phone.get_by_role("button", name="Use live camera").tap()
    expect(phone.locator("#more")).to_be_hidden()
    expect(phone.locator("#live-moved output")).to_contain_text("Measuring", timeout=20000)
    phone.wait_for_timeout(2500)
    expect(title).to_have_text("Slide sideways")
    expect(side).to_have_text("Results (2)")
    main.tap()
    expect(title).to_have_text("Measure")


def test_the_live_picture_moves_while_the_computer_is_slow(phone):
    """With a mat or card found, but each answer taking seconds."""
    from web_fakes import card_scene

    phone.evaluate("""() => {
        localStorage.setItem('zeroLevel', 'card');
        localStorage.setItem('calibrations', JSON.stringify({'camera.png': {scale: 1, focal: 456.75, focalKnown: true}}));
    }""")
    phone.reload()
    expect(phone.locator("body[data-ready]")).to_be_attached()
    phone.route("**/api/live", lambda route: None)  # It never answers.
    phone.set_input_files("#file", {"name": "camera.png", "mimeType": "image/png", "buffer": cv2.imencode(".png", card_scene()[0])[1].tobytes()})
    phone.locator("#bar-main").tap()
    expect(phone.locator("#guide-title")).to_have_text("Slide sideways", timeout=20000)
    expect(phone.locator(".pair-view.shown .badge")).to_have_text("Live camera")
    count = """() => new Promise((done) => {
        const { prototype } = CanvasRenderingContext2D, { drawImage } = prototype, shown = document.querySelector('.pair-view.shown canvas');
        let frames = 0;
        prototype.drawImage = function (...all) { if (this.canvas === shown) frames += 1; return drawImage.apply(this, all); };
        setTimeout(() => { prototype.drawImage = drawImage; done(frames); }, 1500);
    })"""
    assert phone.evaluate(count) >= 5


def test_touches_aim_before_they_place(phone, tmp_path):
    """Lifting places a point; a second finger, or leaving the picture, does not."""
    finger = Finger(phone)
    main = phone.locator("#bar-main")
    picture, corners = shot(35, 0)
    camera(phone, tmp_path / "shot", picture)
    main.tap()
    expect(main).to_have_text("0 of 4 corners")
    x, y = finger.at(corners[0])

    finger.send("touchStart", (x, y))
    expect(phone.locator("#loupe")).to_be_visible()
    box = phone.locator("#loupe").bounding_box()
    assert box["y"] + box["height"] < y - 20  # Not under the finger.
    expect(main).to_have_text("0 of 4 corners")
    finger.send("touchStart", (x, y), (x + 60, y))
    expect(phone.locator("#loupe")).to_be_hidden()
    finger.send("touchEnd")
    finger.send("touchStart", (x, y))
    finger.send("touchMove", (x, 5))
    finger.send("touchEnd")
    phone.wait_for_timeout(200)
    expect(main).to_have_text("0 of 4 corners")
    finger.place(corners[0])
    expect(main).to_have_text("1 of 4 corners")
    phone.locator("#bar-side").tap()
    expect(main).to_have_text("0 of 4 corners")
    phone.locator("#bar-side").tap()
    expect(phone.locator("#guide-title")).to_have_text("Set up this camera")


def test_two_fingers_zoom_the_picture(phone, tmp_path):
    """Then the same place on the picture is further from its neighbours, and still gets the point."""
    finger = Finger(phone)
    main, whole = phone.locator("#bar-main"), phone.locator(".pair-view.shown .whole")
    picture, corners = shot(35, 0)
    camera(phone, tmp_path / "shot", picture)
    main.tap()
    expect(main).to_have_text("0 of 4 corners")
    expect(whole).to_be_hidden()
    x, y = finger.at(corners[0])
    before = finger.at(corners[0] + [10, 0])[0] - x
    finger.send("touchStart", (x - 20, y))
    finger.send("touchStart", (x - 20, y), (x + 20, y))
    for spread in (30, 45, 60):
        finger.send("touchMove", (x - spread, y), (x + spread, y))
    finger.send("touchEnd")
    expect(whole).to_be_visible()
    expect(main).to_have_text("0 of 4 corners")
    assert finger.at(corners[0]) == pytest.approx([x, y], abs=2)  # It stays under the fingers.
    assert finger.at(corners[0] + [10, 0])[0] - x == pytest.approx(3 * before, rel=0.1)
    fits(phone)
    phone.wait_for_timeout(150)
    finger.place(corners[0], start=(15, 12))
    expect(main).to_have_text("1 of 4 corners")
    mark = phone.locator(".pair-view.shown path.corner").first.get_attribute("d")
    assert [float(value) for value in re.findall(r"M([\d.]+) ([\d.]+)v", mark)[0]][0] == pytest.approx(corners[0][0] + 0.5, abs=1)
    whole.tap()
    expect(whole).to_be_hidden()
    assert finger.at(corners[0]) == pytest.approx([x, y], abs=1)


def test_the_printed_sheet_needs_no_touching(phone, tmp_path):
    from test_web_known import sheet_picture

    camera(phone, tmp_path / "sheet", sheet_picture())
    phone.locator("#bar-main").tap()
    expect(phone.locator("#pair-message")).to_contain_text("This camera is set up", timeout=20000)
    expect(phone.locator("#guide-title")).to_have_text("Camera is ready ✓")
    saved = phone.evaluate("JSON.parse(localStorage.getItem('calibrations'))['camera.png']")
    assert saved["focal"] == pytest.approx(609 * 480 / 640, rel=0.03)


def test_a_card_sets_up_the_phone(phone, tmp_path):
    from web_fakes import card_drawing, flat_picture

    camera(phone, tmp_path / "card", flat_picture(card_drawing(), (0.0856, 0.05398)))
    phone.get_by_role("button", name="Use a card").tap()
    expect(phone.locator("#object")).to_be_visible()
    fits(phone)
    phone.locator("#object-main").tap()
    expect(phone.locator("#object-message")).to_contain_text("Found it")
    fits(phone)
    phone.locator("#object-main").tap()
    expect(phone.locator("#guide-title")).to_have_text("Camera is ready ✓")
    phone.select_option("#pair-base", "card", force=True)  # Already so, and the message stays.
    expect(phone.locator("#guide-title")).to_have_text("Camera is ready ✓")
    expect(phone.locator("#bar-main")).to_have_text("Take picture 1")
    saved = phone.evaluate("JSON.parse(localStorage.getItem('calibrations'))['camera.png']")
    assert saved["focal"] == pytest.approx(609 * 480 / 640, rel=0.03)

    # From here on the card replaces the mat.
    measures_beside_a_card(phone, tmp_path)


def measures_beside_a_card(phone, folder):
    from web_fakes import card_scene

    finger = Finger(phone)
    title, main = phone.locator("#guide-title"), phone.locator("#bar-main")
    rows = phone.locator("#pair-rows-body tr")
    (first, places), (second, _) = card_scene(), card_scene(0.085, tilt=7, seed=1)
    camera(phone, folder / "first", first)
    expect(title).to_have_text(re.compile("^(Take picture 1|Camera is ready ✓)$"))
    expect(phone.locator(".pair-view.shown .badge")).to_have_text("Live camera")
    fits(phone)
    main.tap()
    expect(title).to_have_text("Slide sideways", timeout=20000)
    expect(phone.locator("#pair-message")).to_contain_text("Keep the card in view")
    badge, tabs = phone.locator(".pair-view.shown .badge"), phone.locator("#guide-pictures button")
    expect(badge).to_have_text("Live camera")
    expect(tabs.nth(1)).to_have_text("Live")
    fits(phone)
    camera(phone, folder / "second", second)
    expect(title).to_have_text("Picture 2 saved", timeout=30000)
    expect(badge).to_have_text("Picture 2 saved")
    expect(tabs.nth(1)).to_have_attribute("aria-pressed", "true")
    expect(badge).to_have_text("Picture 1")  # By itself, after a moment.
    expect(tabs.nth(1)).to_have_text("2")
    expect(title).to_have_text("Measure", timeout=30000)
    expect(phone.locator("body")).not_to_contain_text("Match the mat")
    for count, place in enumerate(places, 1):
        finger.place(place)
        expect(rows).to_have_count(count, timeout=20000)
    found = [float(row.locator("td").nth(2).text_content()[1:-3]) for row in rows.all()]
    assert found == pytest.approx([30, 12], abs=2.5)


def test_a_phone_that_is_set_up_can_do_without_a_mat(phone, tmp_path):
    phone.evaluate("localStorage.setItem('calibrations', JSON.stringify({'camera.png': {scale: 1, focal: 456.75, focalKnown: true}}))")
    phone.reload()
    expect(phone.locator("body[data-ready]")).to_be_attached()
    from web_fakes import card_scene

    # Picture 1 is already taken when the page asks for a mat.
    camera(phone, tmp_path / "early", card_scene()[0])
    phone.locator("#bar-main").tap()
    expect(phone.locator("#guide-title")).to_have_text("Mark the mat", timeout=20000)
    phone.get_by_role("button", name="No mat?").tap()
    expect(phone.locator("#base")).to_be_visible()
    fits(phone)
    phone.select_option("#pair-base", "card")
    phone.get_by_role("button", name="Done").tap()
    expect(phone.locator("#guide-title")).to_have_text("Slide sideways", timeout=20000)
    phone.locator("#bar-side").tap()  # Start again.
    measures_beside_a_card(phone, tmp_path)

    # The choice is kept, and can be taken back.
    phone.reload()
    expect(phone.locator("body[data-ready]")).to_be_attached()
    expect(phone.locator("#pair-base")).to_have_value("card")
    phone.evaluate("document.querySelector('#base').showModal()")
    phone.select_option("#pair-base", "mat")
    phone.get_by_role("button", name="Done").tap()
    assert phone.evaluate("localStorage.getItem('zeroLevel')") == "mat"


@pytest.mark.parametrize("tilt", [1, 12])
def test_a_straight_on_picture_cannot_set_up_the_camera(phone, tmp_path, tilt):
    finger = Finger(phone)
    picture, corners = shot(tilt, 0)
    camera(phone, tmp_path / "shot", picture)
    phone.locator("#bar-main").tap()
    for corner in corners[:4]:
        finger.place(corner)
    expect(phone.locator("#pair-columns")).to_have_value("5")
    phone.locator("#bar-main").tap()
    expect(phone.locator("#pair-message")).to_contain_text("Tilt the phone more")
    expect(phone.locator("#guide-title")).to_have_text("Set up this camera")
    assert phone.evaluate("localStorage.getItem('calibrations')") is None


def test_what_a_mouse_and_keyboard_do_has_keys(phone, tmp_path):
    """Matching by hand, cancelling, tracing and removing a point work without Shift or Esc."""
    from test_web_browser import save_speckled_example

    finger = Finger(phone)
    shots = save_speckled_example(tmp_path)
    main, side = phone.locator("#bar-main"), phone.locator("#bar-side")
    title, rows = phone.locator("#guide-title"), phone.locator("#pair-rows-body tr")
    phone.set_input_files("#pair-file", tmp_path / "example.json")
    expect(main).to_have_text("Scan object", timeout=20000)

    def choose(name):
        phone.locator("#bar-more").tap()
        phone.locator("#more").get_by_role("button", name=name, exact=True).tap()
        expect(phone.locator("#more")).to_be_hidden()

    choose("Match by hand")
    finger.place(shots[0][1][4])
    main.tap()  # Find it in picture 2.
    expect(phone.locator(".pair-view.shown .guide")).to_be_visible()
    finger.place(shots[1][1][4])
    expect(rows).to_have_count(1)
    assert float(rows.first.locator("td").nth(2).text_content()[1:-3]) == pytest.approx(30, abs=1.5)
    expect(phone.locator("#guide-pictures button").first).to_have_attribute("aria-pressed", "true")

    choose("Height")
    plain = (shots[0][1][0] + shots[0][1][2]) / 2
    finger.place(plain)
    expect(title).to_have_text("Nothing to match here", timeout=20000)
    expect(phone.locator("#pair-message")).not_to_contain_text("Esc")
    side.tap()
    expect(title).to_have_text("Measure")

    choose("Trace object")
    places = [shots[0][1][4] + offset for offset in ([-40, -40], [40, -40], [40, 40], [-40, 40])]
    for count, place in enumerate(places[:3]):
        expect(main).to_be_disabled()
        finger.place(place)
    expect(main).to_be_enabled()
    side.tap()
    expect(main).to_be_disabled()
    for place in places[2:]:
        finger.place(place)
    main.tap()
    expect(main).to_have_text("Export", timeout=30000)
    fits(phone)


def test_3d_photo_tab_and_turning_the_phone(phone):
    """The camera stays on between the tabs, and both ways up fit the screen."""
    phone.select_option("#source", "pattern", force=True)
    main = phone.locator("#bar-main")
    main.tap()
    expect(phone.locator("#guide-title")).to_have_text("Set up this camera")
    expect(phone.locator("#stats")).to_be_empty()
    phone.locator("#pair-close").tap()
    expect(main).to_have_text("Take 3D photo")
    expect(phone.locator("#camera-view")).to_be_visible()
    expect(phone.locator("#bar-side")).to_have_text("Stop")
    fits(phone)
    phone.get_by_role("button", name="Two pictures").tap()
    expect(phone.locator("#stats")).to_be_empty()
    phone.set_viewport_size({"width": 760, "height": 393})
    fits(phone)
    view, keys = (phone.locator(name).bounding_box() for name in (".pair-view.shown", "#bar"))
    assert view["height"] == pytest.approx(393, abs=2) and keys["x"] >= view["width"] - 2
    phone.set_viewport_size({"width": 1200, "height": 800})  # As on a computer.
    expect(phone.locator("#bar")).to_be_hidden()
    expect(phone.locator("#toolbox #scan-pick")).to_be_visible()
    expect(phone.locator("header #start")).to_be_visible()
    phone.locator("#pair-close").click()  # Now it is Live view.
    expect(phone.locator("#stats")).to_contain_text("fps")


def test_the_camera_is_offered_when_the_browser_hides_it(browser, url):  # noqa: F811
    """Some phones list no cameras until access is allowed, which must not stop us from asking."""
    context = browser.new_context(**PHONE)
    context.add_init_script(
        """const { mediaDevices } = navigator;
        const [list, open] = [mediaDevices.enumerateDevices, mediaDevices.getUserMedia].map((f) => f.bind(mediaDevices));
        let allowed = false;
        mediaDevices.enumerateDevices = async () => (allowed ? list() : []);
        mediaDevices.getUserMedia = async (wanted) => {
            window.asked = JSON.stringify(wanted);
            const stream = await open(wanted);
            allowed = true;
            return stream;
        };"""
    )
    page = context.new_page()
    page.goto(url)
    expect(page.locator("body[data-ready]")).to_be_attached()
    assert "press Start" in page.locator("#source option").first.text_content()
    page.locator("#bar-main").tap()
    expect(page.locator("#guide-title")).to_have_text("Set up this camera")
    expect(page.locator("#source option").first).to_have_text(re.compile("fake", re.I))
    assert json.loads(page.evaluate("window.asked"))["video"]["facingMode"] == {"ideal": "environment"}
    context.close()


def test_the_page_is_small_and_opens_without_a_connection(browser, url):  # noqa: F811
    context = browser.new_context(**PHONE)
    page = context.new_page()
    got = []
    page.on("requestfinished", lambda r: got.append((r.url, r.sizes()["responseBodySize"])))
    page.goto(url)
    expect(page.locator("body[data-ready]")).to_be_attached()
    assert not any("/three/" in name for name, _ in got)
    assert sum(size for _, size in got) < 250_000

    page.evaluate(PAGE_IS_KEPT)
    context.set_offline(True)
    page.reload()
    expect(page.locator("#guide-title")).to_have_text("Start the camera")
    assert page.locator("#source").input_value().startswith("camera:")
    expect(page.locator("#status")).to_contain_text("cannot reach the computer")
    context.close()


def test_3d_photos_fetch_the_3d_library(phone):
    with phone.expect_response("**/three/three.module.js") as reply:
        phone.locator("#phone-tabs").get_by_role("button", name="3D photo").tap()
    assert reply.value.ok


def test_a_page_that_did_not_fully_arrive_says_so(browser, url):  # noqa: F811
    context = browser.new_context(**PHONE)
    page = context.new_page()
    page.route("**/pair.js", lambda route: None)  # It never arrives.
    page.goto(url, wait_until="commit")
    expect(page.locator("#status")).to_contain_text("Reload it")
    context.close()


def test_a_blocked_camera_explains_where_to_allow_it(phone):
    phone.evaluate(
        """() => { navigator.mediaDevices.getUserMedia = async () => {
            throw new DOMException('', 'NotAllowedError');
        }; }"""
    )
    phone.locator("#bar-main").tap()
    expect(phone.locator("#status")).to_contain_text("The camera is blocked. Allow it for this page")
    expect(phone.locator("#bar-main")).to_have_text("Start camera")


def test_a_phone_that_kept_the_page_moves_to_a_new_version(browser, tmp_path, monkeypatch):  # noqa: F811
    copy = tmp_path / "static"
    shutil.copytree(server.STATIC_DIR, copy)
    monkeypatch.setattr(server, "STATIC_DIR", copy)
    with served() as address:
        context = browser.new_context(**PHONE)
        page = context.new_page()
        page.goto(address)
        title = page.locator("#guide-title")
        expect(title).to_have_text("Start the camera")
        page.evaluate(PAGE_IS_KEPT)
        guide = copy / "guide.js"
        guide.write_text(guide.read_text().replace("Start the camera", "Begin here"))
        page.reload()
        expect(title).to_have_text("Begin here", timeout=15000)
        context.close()


def wait_for_line(page, lines, *words):
    for _ in range(100):
        if any(all(word in line for word in words) for line in lines):
            return
        page.wait_for_timeout(100)
    raise AssertionError(f"No line with {words} in {lines}")


def test_problems_on_a_phone_are_reported_to_the_computer(browser):  # noqa: F811
    lines = []
    with served(log=lines.append) as address:
        context = browser.new_context(**PHONE)
        page = context.new_page()
        page.route("**/units.js", lambda route: route.abort())
        page.goto(address)
        wait_for_line(page, lines, "Did not arrive", "app.js")
        page.unroute("**/units.js")
        page.goto(address)
        expect(page.locator("body[data-ready]")).to_be_attached()
        wait_for_line(page, lines, "SAYS Ready", "phone layout")
        context.close()
    assert any("GET /app.js 200" in line for line in lines)


def test_a_search_that_nobody_waits_for_is_stopped(phone, monkeypatch):
    began, stopped = threading.Event(), threading.Event()

    def search(*_):
        began.set()
        for _ in range(100):
            if is_abandoned.get()():
                stopped.set()
                raise Abandoned
            time.sleep(0.1)

    monkeypatch.setattr(server, "find_spots", search)
    picture = base64.b64encode(cv2.imencode(".jpg", shot(10, 0)[0])[1]).decode()
    camera = {
        "focal": 600, "middle": [320, 240], "position": [0, 0, 0.3],
        "rotation": np.diag([1, -1, -1]).tolist(),
    }
    phone.evaluate(
        """(body) => {
            window.search = new AbortController();
            fetch('/api/match', { method: 'POST', body, signal: window.search.signal }).catch(() => {});
        }""",
        json.dumps({"pictures": [picture] * 2, "cameras": [camera] * 2}),
    )
    assert began.wait(5)
    assert not stopped.wait(1)
    phone.evaluate("window.search.abort()")
    assert stopped.wait(3)


def test_a_3d_photo_turns_the_camera_off_and_can_be_turned(phone, monkeypatch):
    phone.evaluate(
        """() => {
            const open = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
            navigator.mediaDevices.getUserMedia = async (wanted) => (window.stream = await open(wanted));
        }"""
    )
    sent, infer = [], server.DepthService.infer
    monkeypatch.setattr(server.DepthService, "infer", lambda *args: (sent.append(1), infer(*args))[1])
    main, status = phone.locator("#bar-main"), phone.locator("#status")
    phone.locator("#phone-tabs").get_by_role("button", name="3D photo").tap()
    main.tap()
    expect(main).to_have_text("Take 3D photo", timeout=15000)
    phone.wait_for_timeout(1000)  # Long enough for video to have been sent.
    main.tap()
    expect(main).to_have_text("New 3D photo", timeout=15000)
    expect(status).to_have_text("Your 3D photo. Drag to turn it, pinch to zoom.")
    assert len(sent) == 1  # One picture, and no video.
    assert phone.evaluate("window.stream.getTracks().map((track) => track.readyState)") == ["ended"]
    fits(phone)

    view, finger = phone.locator("#view"), Finger(phone)
    phone.wait_for_timeout(1000)  # The flash is over.
    before = view.screenshot()
    box = view.bounding_box()
    x, y = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    finger.send("touchStart", (x, y))
    for step in range(1, 7):
        finger.send("touchMove", (x + 15 * step, y + 5 * step))
        phone.wait_for_timeout(20)
    finger.send("touchEnd")
    phone.wait_for_timeout(200)
    turned = view.screenshot()
    assert turned != before
    phone.locator("#reset-view").tap()
    phone.wait_for_timeout(200)
    assert view.screenshot() == before
    main.tap()
    expect(main).to_have_text("Take 3D photo", timeout=15000)
    phone.locator("#bar-side").tap()
    expect(main).to_have_text("Start camera")


def test_a_photo_waits_for_the_big_screen(phone, browser, url):  # noqa: F811
    screen = browser.new_page()
    screen.goto(url)
    screen.select_option("#source", "pattern")
    screen.click("#start")
    expect(screen.locator("#stats")).to_contain_text("fps")
    main, status = phone.locator("#bar-main"), phone.locator("#status")
    phone.locator("#phone-tabs").get_by_role("button", name="3D photo").tap()
    main.tap()
    expect(status).to_contain_text("The computer is showing live 3D", timeout=15000)
    expect(main).to_have_text("Take 3D photo")
    main.tap()
    expect(main).to_have_text("Try again", timeout=15000)
    expect(status).to_contain_text("The computer is showing live 3D")
    assert "fps" in screen.locator("#stats").text_content()
    expect(screen.locator("#status")).to_have_text("A phone wants to take a 3D photo. Press Stop to let it.")
    expect(screen.locator("#stop")).to_be_enabled()
    screen.click("#stop")
    main.tap()
    expect(main).to_have_text("New 3D photo", timeout=15000)  # The same picture, not a new one.
    screen.close()


def test_advice_for_sliding(phone):
    say = """async ([position, turn, moved, thing, edge]) => {
        const { coach } = await import('/coach.js');
        const [c, s] = [Math.cos(turn * Math.PI / 180), Math.sin(turn * Math.PI / 180)];
        const look = (rotation, at) => ({ rotation, position: at });
        const first = look([[1, 0, 0], [0, -1, 0], [0, 0, -1]], [0, 0, 0.4]);
        return coach({ first, now: position && look([[c, 0, s], [0, -1, 0], [s, 0, -c]], position), moved, thing, edge });
    }"""
    for case, words in [
        (([0.03, 0, 0.4], 5, 0.4, "card", ""), ""),
        (([0.01, 0, 0.4], 25, 0.1, "card", ""), "Do not turn"),
        (([0.12, 0, 0.4], 20, 0.9, "", ""), ""),  # It still aims at the objects.
        (([0.02, 0, 0.5], 0, 0.9, "", ""), "not up"),
        (([0.02, 0, 0.3], 0, 0.9, "", ""), "not down"),
        (([0.03, 0, 0.4], 25, 0.4, "card", "left"), "almost out of the picture (left)"),
        (([0.09, 0, 0.4], 25, 1.1, "card", "left"), ""),  # Far enough, so it is too late for advice.
        ((None, 0, 0.4, "card", "right"), "left the picture (right)"),
        ((None, 0, 0.4, "", ""), ""),
    ]:
        said = phone.evaluate(say, list(case))
        assert words in said if words else said == "", case
    edge = "async (corners) => (await import('/coach.js')).nearEdge(corners, { width: 480, height: 640 })"
    assert phone.evaluate(edge, [[100, 100], [200, 100], [200, 200], [100, 200]]) == ""
    assert phone.evaluate(edge, [[8, 100], [100, 100], [100, 200], [8, 200]]) == "left"
    assert phone.evaluate(edge, [[100, 500], [200, 500], [200, 630], [100, 630]]) == "bottom"


def test_a_finger_gets_the_nearest_point(phone, tmp_path):
    from test_web_browser import save_speckled_example

    finger = Finger(phone)
    save_speckled_example(tmp_path)
    phone.set_input_files("#pair-file", tmp_path / "example.json")
    expect(phone.locator("#bar-main")).to_have_text("Scan object", timeout=20000)
    expect(phone.locator(".pair-view.shown .spot").first).to_be_visible(timeout=20000)
    dots = phone.locator(".pair-view.shown .spot").evaluate_all("(all) => all.map((dot) => [+dot.getAttribute('cx') - 0.5, +dot.getAttribute('cy') - 0.5])")
    # One without close neighbours, missed by a little.
    far = lambda dot: min(np.hypot(dot[0] - other[0], dot[1] - other[1]) for other in dots if other != dot)  # noqa: E731
    dot = max((dot for dot in dots if 80 < dot[0] < 400 and 120 < dot[1] < 260), key=far)
    x, y = finger.at(dot)
    finger.send("touchStart", (x + 6, y))
    expect(phone.locator("#loupe.snapped")).to_be_visible()
    finger.send("touchEnd")
    rows = phone.locator("#pair-rows-body tr")
    expect(rows).to_have_count(1)
    d = phone.locator(".pair-view.shown path.point").first.get_attribute("d")
    at = [float(value) for value in re.findall(r"M([\d.]+) ([\d.]+)v", d)[0]]
    assert at[0] == pytest.approx(dot[0] + 0.5, abs=0.1)


def test_a_photo_survives_a_lost_connection(phone):
    phone.route_web_socket("**/ws?photo=1", lambda socket: socket.close())
    main = phone.locator("#bar-main")
    phone.locator("#pair-close").tap()
    main.tap()
    expect(main).to_have_text("Take 3D photo", timeout=15000)
    main.tap()
    expect(main).to_have_text("Try again", timeout=15000)
    expect(phone.locator("#status")).to_contain_text("Lost the connection")
    expect(phone.locator("#camera-view")).to_be_visible()
    phone.route_web_socket("**/ws?photo=1", lambda socket: socket.connect_to_server())
    main.tap()
    expect(main).to_have_text("New 3D photo", timeout=15000)

    # Another model quality makes the same photo again.
    phone.locator("#bar-more").tap()
    phone.select_option("#input-size", "280")
    phone.locator("#more .sheet-head button").tap()
    expect(phone.locator("#status")).to_contain_text("Your 3D photo")
    expect(main).to_have_text("New 3D photo", timeout=15000)


def take_photo(phone):
    main = phone.locator("#bar-main")
    phone.locator("#pair-close").tap()
    main.tap()
    expect(main).to_have_text("Take 3D photo", timeout=15000)
    main.tap()
    expect(main).to_have_text("New 3D photo", timeout=15000)
    phone.wait_for_timeout(1000)  # The flash is over.


def test_a_3d_photo_is_saved_and_opened_again(phone, tmp_path):
    trimesh = pytest.importorskip("trimesh")
    take_photo(phone)
    view, side = phone.locator("#view"), phone.locator("#bar-side")
    before = view.screenshot()
    with phone.expect_download() as saving:
        side.tap()
    path = tmp_path / saving.value.suggested_filename
    saving.value.save_as(path)
    expect(phone.locator("#status")).to_contain_text(path.name)
    own_focal = phone.locator("#focal").input_value()
    path.write_bytes(path.read_bytes().replace(b'"focal":' + own_focal.encode(), b'"focal":777'))

    # Another program reads the same shape and picture.
    (mesh,) = trimesh.load(path).geometry.values()
    assert len(mesh.vertices) > 10_000 and len(mesh.faces) > 10_000
    (left, bottom, back), (right, top, front) = mesh.bounds
    assert -1 <= left < -0.7 and 0.7 < right <= 1 and -1 <= bottom < top <= 1
    assert -0.5 <= back < front <= 0
    across, up, away = mesh.face_normals.mean(axis=0)
    assert away > 0.5  # The triangles face the camera.
    texture = mesh.visual.material.baseColorTexture
    assert max(texture.size) > 480  # Sharper than what the model was given.

    phone.reload()
    phone.locator("#pair-close").tap()
    expect(side).to_have_text("Open")
    with phone.expect_file_chooser() as choosing:
        side.tap()
    choosing.value.set_files(path)
    expect(phone.locator("#status")).to_contain_text("Your 3D photo")
    expect(side).to_have_text("Save")
    expect(phone.locator("#focal")).to_have_value("777")
    phone.wait_for_timeout(300)
    seen, then = (cv2.imdecode(np.frombuffer(image, np.uint8), 1).astype(int) for image in (view.screenshot(), before))
    assert np.abs(seen - then).mean() < 2  # The picture was compressed.

    phone.locator("#bar-main").tap()  # The camera has its own focal length.
    expect(phone.locator("#bar-main")).to_have_text("Take 3D photo", timeout=15000)
    expect(phone.locator("#focal")).to_have_value(own_focal)


def test_a_lithophane_is_made_on_the_phone_for_the_computer(phone, browser, url, tmp_path):  # noqa: F811
    take_photo(phone)
    # All the keys over the picture can be reached.
    for key in ("#reset-view", "#snapshot", "#lithophane-open"):
        box = phone.locator(key).bounding_box()
        assert box["x"] >= 0 and box["x"] + box["width"] <= PHONE["viewport"]["width"]
    phone.locator("#lithophane-open").tap()
    expect(phone.locator("#lithophane-preview")).to_be_visible(timeout=15000)
    phone.locator("#lithophane-size").select_option("small")
    with phone.expect_download() as saving:
        phone.locator("#lithophane-save").tap()
    expect(phone.locator("#lithophane")).to_be_hidden()
    expect(phone.locator("#status")).to_contain_text("open this page on your computer")
    expect(phone.locator("#lithophane-last")).to_be_hidden()
    saving.value.save_as(tmp_path / "phone.zip")

    context = browser.new_context(viewport={"width": 1280, "height": 900})
    computer = context.new_page()
    computer.goto(url)
    with computer.expect_download() as fetching:
        computer.locator("#lithophane-last").click()
    assert fetching.value.suggested_filename == "da3d-lithophane.zip"
    fetching.value.save_as(tmp_path / "computer.zip")
    context.close()
    assert (tmp_path / "phone.zip").read_bytes() == (tmp_path / "computer.zip").read_bytes()
    with zipfile.ZipFile(tmp_path / "phone.zip") as files:
        assert "1 White panel.3mf" in files.namelist()


def test_other_files_are_not_3d_photos(phone, tmp_path):
    phone.locator("#pair-close").tap()
    for name, content in {"a.glb": b"glTF" + bytes(60), "b.txt": b"hello", "c.glb": b""}.items():
        (tmp_path / name).write_bytes(content)
        phone.set_input_files("#photo-file", tmp_path / name)
        expect(phone.locator("#status")).to_have_text("That is not a 3D photo saved by this page.")
        phone.locator("#bar-main").tap()
        expect(phone.locator("#bar-main")).to_have_text("Take 3D photo", timeout=15000)
        phone.locator("#bar-side").tap()


def test_a_saved_photo_is_in_metres_with_metric_depth(phone, tmp_path):
    trimesh = pytest.importorskip("trimesh")
    phone.locator("#metric").evaluate("(box) => box.click()")
    take_photo(phone)
    with phone.expect_download() as saving:
        phone.locator("#bar-side").tap()
    saving.value.save_as(tmp_path / "photo.glb")
    (mesh,) = trimesh.load(tmp_path / "photo.glb").geometry.values()
    assert mesh.bounds[1][2] < -0.1  # All of it is in front of the camera.


def test_a_grid_can_be_printed_from_more(phone):
    link = phone.locator("#print-grid a")
    expect(link).to_be_hidden()
    phone.locator("#bar-more").tap()
    expect(link).to_be_visible()
    reply = phone.request.get(link.evaluate("(link) => link.href"))
    assert reply.headers["content-type"] == "application/pdf" and reply.body().startswith(b"%PDF")


def find_with_timer(phone):
    """Show the camera's picture, ready to take a 3D photo after a countdown."""
    phone.locator("#pair-close").tap()
    phone.locator("#bar-main").tap()
    expect(phone.locator("#bar-main")).to_have_text("Take 3D photo", timeout=15000)
    phone.locator("#timer").tap()
    expect(phone.locator("#timer")).to_have_text("Timer: 3 s")


def test_timer_leaves_time_to_move_a_hand_away(phone):
    main, side, count = (phone.locator(name) for name in ("#bar-main", "#bar-side", "#countdown"))
    expect(phone.locator("#timer")).to_be_hidden()  # There is no picture to take yet.
    find_with_timer(phone)

    main.tap()
    expect(count).to_have_text("3")
    expect(phone.locator("#timer")).to_be_hidden()
    side.tap()
    expect(count).to_be_hidden()
    expect(main).to_have_text("Take 3D photo")

    began = time.monotonic()
    main.tap()
    for left in "321":
        expect(count).to_have_text(left)
    expect(count).to_be_hidden()
    assert 2.5 < time.monotonic() - began < 6
    expect(main).to_have_text("New 3D photo", timeout=15000)

    main.tap()  # Stopping the camera ends the count.
    expect(main).to_have_text("Take 3D photo", timeout=15000)
    main.tap()
    expect(count).to_be_visible()
    phone.locator("#pair-open").tap()
    expect(count).to_be_hidden()
    phone.wait_for_timeout(3500)
    expect(phone.locator("#bar-side")).not_to_have_text("Save")


def test_timer_is_on_until_turned_off(browser, url):  # noqa: F811
    context = browser.new_context(**PHONE)
    page = context.new_page()
    page.goto(url)
    page.locator("#bar-main").tap()
    main, timer = page.locator("#bar-main"), page.locator("#timer")
    expect(main).to_have_text("Take setup picture", timeout=15000)
    expect(timer).to_have_text("Timer: 3 s")
    main.tap()
    expect(main).to_have_text("Hands away… 3")
    expect(page.locator("#guide-title")).to_have_text("Mark the mat", timeout=15000)

    page.locator("#bar-side").tap()  # Start again.
    timer.tap()
    expect(timer).to_have_text("Timer: off")
    page.reload()
    page.locator("#bar-main").tap()
    expect(timer).to_have_text("Timer: off", timeout=15000)
    context.close()


@pytest.mark.parametrize("key", ["Enter", "Space", "AudioVolumeUp"])
def test_a_shutter_key_takes_the_picture_at_once(phone, key):
    find_with_timer(phone)
    main = phone.locator("#bar-main")

    if key == "AudioVolumeUp":
        phone.evaluate("key => document.body.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true }))", key)
    else:
        phone.keyboard.press(key)
    expect(phone.locator("#countdown")).to_be_hidden()
    expect(main).to_have_text("New 3D photo", timeout=15000)

    phone.keyboard.press("Tab")  # Someone using only the keyboard still presses the chosen key.
    phone.locator("#bar-more").focus()
    phone.keyboard.press("Enter")
    expect(phone.locator("#more")).to_be_visible()
