"""Loopback-only web server that turns browser camera frames into depth."""

import asyncio
import base64
import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Callable, Sequence
from urllib.parse import urlsplit

import cv2
import numpy as np
from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Request,
    Response,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import MutableHeaders
from starlette.middleware.gzip import GZipMiddleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import HTTPConnection

from da3d.web.base import follow_base, measure_base
from da3d.web.export import PARTS, SMOOTHING, export_scan
from da3d.web.grid import MAX_SQUARES, GridError, measure_grid, suggest_count
from da3d.web.known import find_sheet, measure_object, measure_sheet
from da3d.web.lithophane import MOST_STEPS, NOZZLES, RELIEFS, SIZES, Lithophane, make_files, preview_jpeg
from da3d.web.live import follow
from da3d.web.locate import locate_block
from da3d.web.match import Abandoned, View, find_spots, is_abandoned
from da3d.web.protocol import encode_depth
from da3d.web.scan import ScanError, scan_object

STATIC_DIR = Path(__file__).parent / "static"
MAX_MESSAGE_BYTES = 4 * 1024 * 1024
MAX_FRAME_SIDE = 1920
INPUT_SIZES = (280, 392, 518)
MAX_OUTLINE = 5000
MAX_TRACKED = 40  # Points followed in a live picture; more would make it lag.
CLOSE_REPLACED = 4001
CLOSE_FORBIDDEN = 4003

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; "
        "frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-cache",
}


class DepthService:
    """Owns the single loaded model. Calls block, so run them off the event loop."""

    def __init__(self, load_estimator: Callable[[bool], object]) -> None:
        self._load_estimator = load_estimator
        self._lock = threading.Lock()
        self._estimator = None
        self._metric = None
        self._photo_lock = threading.Lock()
        self._photo = None  # Another model, for single pictures: (metric, estimator).

    def start(self, metric: bool, input_size: int) -> None:
        """Load the requested model if needed and forget any earlier video."""
        with self._lock:
            if self._estimator is None or self._metric != metric:
                self._estimator = None  # Release GPU memory before loading another model.
                self._estimator = self._load_estimator(metric)
                self._metric = metric
            self._estimator.input_size = input_size
            self._estimator.reset()

    def infer(self, jpeg: bytes, sequence: int) -> bytes:
        frame = cv2.cvtColor(_decode_frame(jpeg), cv2.COLOR_BGR2RGB)
        with self._lock:
            if self._estimator is None:
                raise ValueError("Send a start message before frames")
            began = time.perf_counter()
            prediction = self._estimator.infer_depth(frame)
            infer_ms = (time.perf_counter() - began) * 1000
        return encode_depth(prediction, infer_ms, sequence)

    def start_photo(self, metric: bool) -> None:
        """Load the photo model if needed. It leaves the live one alone."""
        with self._photo_lock:
            if self._photo is None or self._photo[0] != metric:
                self._photo = None
                self._photo = (metric, self._load_estimator(metric))

    def infer_photo(self, jpeg: bytes, metric: bool, input_size: int) -> bytes:
        frame = cv2.cvtColor(_decode_frame(jpeg), cv2.COLOR_BGR2RGB)
        with self._photo_lock:
            if self._photo is None or self._photo[0] != metric:
                raise ValueError("Send a start message before frames")
            estimator = self._photo[1]
            estimator.input_size = input_size
            estimator.reset()  # A photo is not part of a video.
            began = time.perf_counter()
            prediction = estimator.infer_depth(frame)
            infer_ms = (time.perf_counter() - began) * 1000
        return encode_depth(prediction, infer_ms, 0)


def _parse_start(text: str) -> tuple[bool, int]:
    try:
        message = json.loads(text)
        metric, input_size = message["metric"], message["inputSize"]
    except (ValueError, KeyError, TypeError) as error:
        raise ValueError("Malformed start message") from error
    if message.get("type") != "start" or not isinstance(metric, bool):
        raise ValueError("Malformed start message")
    if input_size not in INPUT_SIZES:
        raise ValueError(f"inputSize must be one of {INPUT_SIZES}")
    return metric, input_size


def _same_origin(connection: HTTPConnection) -> bool:
    """Reject other websites; browsers let them open WebSockets and send simple POSTs."""
    origin = connection.headers.get("origin")
    return origin is None or urlsplit(origin).netloc == connection.headers.get("host")


def _decode_frame(data: bytes) -> np.ndarray:
    frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) if data else None
    if frame is None:
        raise ValueError("The frame is not a readable image")
    if not 16 <= min(frame.shape[:2]) <= max(frame.shape[:2]) <= MAX_FRAME_SIDE:
        raise ValueError(f"Frame sides must be between 16 and {MAX_FRAME_SIDE} pixels")
    return frame


def _parse_pair(body: bytes) -> tuple[dict, list[np.ndarray], list[View]]:
    """Two pictures and their cameras, and the rest of the request."""
    data = json.loads(body)
    frames = [_decode_frame(base64.b64decode(text)) for text in data["pictures"]]
    views = [View.from_dict(camera) for camera in data["cameras"]]
    if len(frames) != 2 or len(views) != 2:
        raise ValueError("Two pictures are needed")
    return data, frames, views


def _parse_pixels(values, count: int, frame: np.ndarray) -> np.ndarray:
    pixels = np.array(values, float).reshape(count, 2)
    if not (pixels >= -0.5).all() or not (pixels < frame.shape[1::-1]).all():
        raise ValueError("A pixel is outside the picture")
    return pixels


def _parse_block(data: dict, picture: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Corners around a block of squares in picture, and its squares across and down."""
    corners = np.array(data["corners"], float).reshape(4, 2)
    if not (corners >= 0).all() or not (corners < picture.shape[1::-1]).all():
        raise ValueError("The corners are outside the picture")
    if cv2.contourArea(corners.astype(np.float32)) < 100:
        raise ValueError("The corners do not form a block")
    columns, rows = int(data["columns"]), int(data["rows"])
    if not (1 <= columns <= MAX_SQUARES and 1 <= rows <= MAX_SQUARES):
        raise ValueError("Too many squares")
    return corners, columns, rows


def _parse_size(values) -> list[float]:
    """The two sides of a rectangle, in metres."""
    size = [float(side) for side in values]
    if len(size) != 2 or not all(0.001 <= side <= 100 for side in size):
        raise ValueError("Not a size")
    return size


def _parse_export(body: bytes) -> dict:
    """What export_scan needs, from a scan that was returned earlier."""
    data = json.loads(body)
    picture = _decode_frame(base64.b64decode(data["picture"]))
    view = View.from_dict(data["camera"])
    heights = np.frombuffer(base64.b64decode(data["heights"]), "<f4")
    heights = heights.reshape(-1, int(data["width"]))
    left, top = [int(value) for value in data["corner"]]
    rows, width = heights.shape
    if min(left, top) < 0 or left + width > picture.shape[1] or top + rows > picture.shape[0]:
        raise ValueError("The scan is outside the picture")
    known = heights[~np.isnan(heights)]
    if len(known) < 16 or not (np.abs(known) < 0.9 * view.position[2]).all():
        raise ValueError("Not a height map")
    outline = data["outline"]
    if not 3 <= len(outline) <= MAX_OUTLINE:
        raise ValueError("Not an outline")
    parts, smoothing, measurements = data["parts"], data["smoothing"], data.get("measurements", "")
    if not parts or not set(parts) <= set(PARTS) or smoothing not in SMOOTHING:
        raise ValueError("Unknown export")
    if not isinstance(measurements, str):
        raise ValueError("Measurements must be text")
    return {
        "picture": picture, "view": view, "corner": (left, top), "heights": heights,
        "outline": _parse_pixels(outline, len(outline), picture),
        "parts": parts, "smoothing": smoothing, "measurements": measurements,
    }


def _parse_lithophane(body: bytes) -> dict:
    """A picture, its depth and the choices for a lithophane."""
    data = json.loads(body)
    picture = _decode_frame(base64.b64decode(data["picture"]))
    near = np.frombuffer(base64.b64decode(data["near"]), "<u2").reshape(-1, int(data["width"]))
    if not 16 <= min(near.shape) <= max(near.shape) <= MAX_FRAME_SIDE:
        raise ValueError("Not a depth map")
    size, nozzle, relief, steps = data["size"], data["nozzle"], data["relief"], data["steps"]
    if size not in SIZES or nozzle not in NOZZLES or relief not in RELIEFS:
        raise ValueError("Unknown choice")
    if len(steps) != 3 or not all(type(step) is int and 1 <= step <= MOST_STEPS for step in steps):
        raise ValueError("Unknown number of layers")
    return {
        "picture": picture, "near": near.astype(np.float32) / 65535,
        "size": size, "nozzle": nozzle, "relief": relief, "steps": steps,
    }


async def _read_body(request: Request, limit: int) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > limit:
            raise HTTPException(413)
    return bytes(body)


def _plain(text: str, limit: int) -> str:
    """Text from another device, made safe to print on one line."""
    return "".join(c if c.isprintable() else " " for c in text[:limit])


def _describe_device(request: Request) -> str:
    """Which device asked: the address that a proxy passes on, and its browser."""
    address = request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")
    agent = request.headers.get("user-agent", "")
    browsers = {"Firefox/": "Firefox", "Edg/": "Edge", "Chrome/": "Chrome", "Safari/": "Safari"}
    browser = next((name for mark, name in browsers.items() if mark in agent), "other")
    systems = ("Android", "iPhone", "iPad", "Windows", "Macintosh", "Linux")
    system = next((name for name in systems if name in agent), "other")
    return f"{_plain(address, 60)} {browser}/{system}"


class HeadersAndLog:
    """Adds the security headers, and logs each request.

    Not an @app.middleware function: inside one, is_disconnected() never becomes true.
    """

    def __init__(self, app, log: Callable[[str], None] | None) -> None:
        self.app = app
        self.log = log

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def send_more(message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message).update(SECURITY_HEADERS)
                if self.log and scope["path"] != "/api/report":
                    request = Request(scope)
                    host = _plain(request.headers.get("host", ""), 80)
                    asked = f"{request.method} {_plain(scope['path'], 80)}"
                    self.log(f"{_describe_device(request)} {host} {asked} {message['status']}")
            await send(message)

        await self.app(scope, receive, send_more)


def _service_worker() -> str:
    """The script that keeps a copy of the page on a phone, and the files it keeps.

    Any change to a file changes the script, which is how browsers notice a new version.
    """
    files = {
        path.relative_to(STATIC_DIR).as_posix(): path.read_bytes()
        for path in sorted(STATIC_DIR.rglob("*")) if path.is_file()
    }
    version = hashlib.sha256()
    for name, content in files.items():
        version.update(f"{name} {len(content)} ".encode() + content)
    # The 3D library is large, and measuring does without it.
    kept = [
        "/" if name == "index.html" else f"/{name}" for name in files
        if not name.startswith("three/") and name not in ("scene.js", "sw.js") and not name.endswith(".txt")
    ]
    return (
        f"const VERSION = {json.dumps(version.hexdigest()[:16])};\n"
        f"const FILES = {json.dumps(kept)};\n" + files["sw.js"].decode()
    )


async def _run_for(request: Request, work: Callable, *args):
    """Run slow work for a page, and stop it if the page goes away or changes its mind."""
    gone = threading.Event()

    async def watch() -> None:
        while not await request.is_disconnected():
            await asyncio.sleep(0.2)
        gone.set()

    watching = asyncio.create_task(watch())
    is_abandoned.set(gone.is_set)  # Threads see the values of the request that starts them.
    try:
        return await run_in_threadpool(work, *args)
    except Abandoned as error:
        raise HTTPException(499, "The page stopped waiting") from error
    finally:
        watching.cancel()


def host_name(text: str) -> str:
    """Check a name to answer to. Wildcards would let any website reach the app."""
    name = text.strip().lower()
    if not re.fullmatch(r"[a-z0-9-]+(\.[a-z0-9-]+)*", name):
        raise ValueError(f"Not a host name: {text}")
    return name


def create_app(
    load_estimator: Callable[[bool], object], info: dict, allow_hosts: Sequence[str] = (),
    log: Callable[[str], None] | None = None,
) -> FastAPI:
    """Build the app. load_estimator(metric) returns a streaming depth estimator.

    allow_hosts are extra names to answer to, for a private proxy such as Tailscale Serve.
    log is given a line for each request, and for each problem that a page reports.
    """
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    # Checking Host stops a remote site from reaching us by rebinding its DNS name.
    hosts = ["localhost", "127.0.0.1", *map(host_name, allow_hosts)]
    app.add_middleware(GZipMiddleware, minimum_size=1000, compresslevel=6)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosts, www_redirect=False)
    service = DepthService(load_estimator)
    active: WebSocket | None = None
    scanning = asyncio.Lock()
    made: bytes | None = None  # The last lithophane, kept until the app stops.

    app.add_middleware(HeadersAndLog, log=log)

    @app.get("/sw.js")
    def get_service_worker() -> Response:
        return Response(_service_worker(), media_type="text/javascript")

    @app.post("/api/report", status_code=204)
    async def report(request: Request) -> None:
        if not _same_origin(request):
            raise HTTPException(403)
        text = (await _read_body(request, 4000)).decode(errors="replace")
        if log:
            log(f"{_describe_device(request)} SAYS {_plain(text, 1000)}")

    @app.get("/api/info")
    def get_info() -> dict:
        return info | {"lithophane": made is not None}

    @app.post("/api/grid")
    async def post_grid(
        request: Request,
        corners: str,
        columns: int = Query(ge=1, le=MAX_SQUARES),
        rows: int = Query(ge=1, le=MAX_SQUARES),
        square: float = Query(gt=0, le=10, allow_inf_nan=False),
        focal: float = Query(ge=50, le=10000, allow_inf_nan=False),
        distance: float | None = Query(None, gt=0, le=100, allow_inf_nan=False),
        exact: bool = False,
    ) -> dict:
        """Measure a square grid in the posted picture. Expected failures return an error."""
        if not _same_origin(request):
            raise HTTPException(403)
        body = await _read_body(request, MAX_MESSAGE_BYTES)
        try:
            points = np.array([float(value) for value in corners.split(",")]).reshape(4, 2)
            frame = _decode_frame(body)
        except ValueError as error:
            raise HTTPException(400, "Malformed grid request") from error
        try:
            return await run_in_threadpool(
                measure_grid, frame, points, columns, rows, square, focal, distance, exact
            )
        except GridError as error:
            count = await run_in_threadpool(suggest_count, frame, points, focal)
            if count and set(count) != {columns, rows}:
                return {
                    "error": f"You clicked around a block that looks like {count[0]} across and "
                    f"{count[1]} down, not {columns} and {rows}. Change the numbers and try again."
                }
            return {"error": str(error)}

    @app.post("/api/count")
    async def post_count(request: Request) -> dict:
        """Guess how many squares across and down are inside four corners, or null."""
        if not _same_origin(request):
            raise HTTPException(403)
        body = await _read_body(request, 2 * MAX_MESSAGE_BYTES)
        try:
            data = json.loads(body)
            picture = _decode_frame(base64.b64decode(data["picture"]))
            corners = _parse_pixels(data["corners"], 4, picture)
            focal = float(data["focal"])
            if not 50 <= focal <= 10000:
                raise ValueError("Not a focal length")
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            raise HTTPException(400, "Malformed count request") from error
        return {"count": await run_in_threadpool(suggest_count, picture, corners, focal)}

    @app.post("/api/locate")
    async def post_locate(request: Request) -> dict:
        """Find a block of squares from the first posted picture in the second, or null."""
        if not _same_origin(request):
            raise HTTPException(403)
        body = await _read_body(request, 3 * MAX_MESSAGE_BYTES)
        try:
            data = json.loads(body)
            known, picture = [_decode_frame(base64.b64decode(text)) for text in data["pictures"]]
            block = _parse_block(data, known)
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            raise HTTPException(400, "Malformed locate request") from error
        found = await run_in_threadpool(locate_block, known, *block, picture)
        return {"corners": None if found is None else found.tolist()}

    @app.post("/api/sheet")
    async def post_sheet(request: Request) -> dict:
        """Recognise the app's own printed grid, and say which of its squares are in the picture."""
        if not _same_origin(request):
            raise HTTPException(403)
        body = await _read_body(request, 2 * MAX_MESSAGE_BYTES)
        try:
            picture = _decode_frame(base64.b64decode(json.loads(body)["picture"]))
        except (ValueError, TypeError, KeyError) as error:
            raise HTTPException(400, "Malformed sheet request") from error
        return await run_in_threadpool(find_sheet, picture) or {"corners": None}

    @app.post("/api/object")
    async def post_object(request: Request) -> dict:
        """Work out the focal length from an object of known size. Expected failures return an error."""
        if not _same_origin(request):
            raise HTTPException(403)
        body = await _read_body(request, 2 * MAX_MESSAGE_BYTES)
        try:
            data = json.loads(body)
            picture = _decode_frame(base64.b64decode(data["picture"]))
            size, distance, corners = data["size"], data["distance"], data["corners"]
            lengths = [float(side) for side in size or ()] + ([] if distance is None else [float(distance)])
            if len(size or (0, 0)) != 2 or not all(0.001 <= length <= 100 for length in lengths):
                raise ValueError("Not a length")
            if corners is not None:
                corners = _parse_pixels(corners, 4, picture)
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            raise HTTPException(400, "Malformed object request") from error
        try:
            if size is None:
                return await run_in_threadpool(measure_sheet, picture)
            return await run_in_threadpool(measure_object, picture, size, distance, corners)
        except GridError as error:
            return {"error": str(error)}

    @app.post("/api/base")
    async def post_base(request: Request) -> dict:
        """Find the cameras of one or two pictures from a rectangle that replaces the mat."""
        if not _same_origin(request):
            raise HTTPException(403)
        body = await _read_body(request, 3 * MAX_MESSAGE_BYTES)
        try:
            data = json.loads(body)
            pictures = [_decode_frame(base64.b64decode(text)) for text in data["pictures"]]
            focals = [float(focal) for focal in data["focals"]]
            size, corners = _parse_size(data["size"]), data["corners"]
            if not 1 <= len(pictures) <= 2 or not len(pictures) == len(focals) == len(corners):
                raise ValueError("One or two pictures are needed")
            if not all(50 <= focal <= 10000 for focal in focals):
                raise ValueError("Not a focal length")
            corners = [
                None if around is None else _parse_pixels(around, 4, picture)
                for around, picture in zip(corners, pictures)
            ]
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            raise HTTPException(400, "Malformed base request") from error
        try:
            return {"replies": await run_in_threadpool(measure_base, pictures, size, focals, corners)}
        except GridError as error:
            return {"error": str(error)}

    @app.post("/api/live")
    async def post_live(request: Request) -> dict:
        """Find the live camera from the mat, and points of the first picture in its picture."""
        if not _same_origin(request):
            raise HTTPException(403)
        body = await _read_body(request, 3 * MAX_MESSAGE_BYTES)
        try:
            data = json.loads(body)
            known, picture = [_decode_frame(base64.b64decode(text)) for text in data["pictures"]]
            block = _parse_block(data, known)
            square, focal = float(data["square"]), float(data["focal"])
            if not 0 < square <= 10 or not 50 <= focal <= 10000:
                raise ValueError("Not a square or focal length")
            view = View.from_dict(data["camera"])
            size = _parse_size(data["size"]) if data.get("size") else None
            if len(data["points"]) > MAX_TRACKED:
                raise ValueError("Too many points")
            points = _parse_pixels(data["points"], len(data["points"]), known)
        except (ValueError, TypeError, KeyError, OverflowError, AttributeError) as error:
            raise HTTPException(400, "Malformed live request") from error
        if size:
            return await run_in_threadpool(follow_base, known, block[0], size, focal, view, points, picture)
        return await run_in_threadpool(follow, known, *block, square, focal, view, points, picture)

    @app.post("/api/match")
    async def post_match(request: Request) -> dict:
        """Find spots seen in both posted pictures, or the one nearest to a click."""
        if not _same_origin(request):
            raise HTTPException(403)
        body = await _read_body(request, 3 * MAX_MESSAGE_BYTES)
        try:
            data, frames, views = _parse_pair(body)
            near = data.get("near")
            if near is not None:
                near = np.maximum(_parse_pixels(near, 1, frames[0])[0], 0)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
            raise HTTPException(400, "Malformed match request") from error
        return {"spots": await _run_for(request, find_spots, frames, views, near)}

    @app.post("/api/scan")
    async def post_scan(request: Request) -> dict:
        """Height map of the object at a click or inside an outline. Failures return an error."""
        if not _same_origin(request):
            raise HTTPException(403)
        body = await _read_body(request, 3 * MAX_MESSAGE_BYTES)
        try:
            data, frames, views = _parse_pair(body)
            near, outline = data.get("near"), data.get("outline")
            if outline is not None:
                if not 3 <= len(outline) <= MAX_OUTLINE:
                    raise ValueError("Not an outline")
                outline = _parse_pixels(outline, len(outline), frames[0])
            else:
                near = np.maximum(_parse_pixels(near, 1, frames[0])[0], 0)
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as error:
            raise HTTPException(400, "Malformed scan request") from error
        try:
            async with scanning:  # Each scan needs a few hundred megabytes.
                scan = await _run_for(request, scan_object, frames, views, near, outline)
        except ScanError as error:
            return {"error": str(error)}
        rows, width = scan["heights"].shape
        heights, measured = scan["heights"].astype("<f4"), scan["measured"].astype(np.uint8)
        return scan | {
            "rows": rows,
            "width": width,
            "heights": base64.b64encode(heights.tobytes()).decode(),
            "measured": base64.b64encode(measured.tobytes()).decode(),
        }

    @app.post("/api/export")
    async def post_export(request: Request) -> Response:
        """A zip of maps, a photo, an outline and a 3D model of a scanned object."""
        if not _same_origin(request):
            raise HTTPException(403)
        body = await _read_body(request, 5 * MAX_MESSAGE_BYTES)
        try:
            wanted = _parse_export(body)
            async with scanning:
                bundle = await run_in_threadpool(export_scan, **wanted)
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
            raise HTTPException(400, "Malformed export request") from error
        return Response(bundle, media_type="application/zip")

    @app.post("/api/lithophane")
    async def post_lithophane(request: Request, preview: bool = False) -> Response:
        """Files to print a 3D photo as a lithophane, or a picture of how it should look."""
        nonlocal made
        if not _same_origin(request):
            raise HTTPException(403)
        body = await _read_body(request, 2 * MAX_MESSAGE_BYTES)
        try:
            wanted = _parse_lithophane(body)
            async with scanning:
                if preview:
                    picture = await run_in_threadpool(lambda: preview_jpeg(Lithophane(**wanted)))
                    return Response(picture, media_type="image/jpeg")
                made = await run_in_threadpool(lambda: make_files(**wanted))
        except (ValueError, TypeError, KeyError, IndexError, OverflowError) as error:
            raise HTTPException(400, "Malformed lithophane request") from error
        return Response(made, media_type="application/zip")

    @app.get("/api/lithophane")
    def get_lithophane() -> Response:
        """The last files made, so that a phone can make them and the computer can print them."""
        if made is None:
            return Response(status_code=204)
        return Response(made, media_type="application/zip", headers={
            "Content-Disposition": 'attachment; filename="da3d-lithophane.zip"',
        })

    async def photo_socket(websocket: WebSocket) -> None:
        """Each picture on its own, with a model of its own, so that photos and a live view can share the computer."""
        metric, input_size = False, 0
        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect":
                    break
                try:
                    if message.get("text") is not None:
                        metric, input_size = _parse_start(message["text"])
                        await asyncio.to_thread(service.start_photo, metric)
                        await websocket.send_json({"type": "ready"})
                    else:
                        result = await asyncio.to_thread(service.infer_photo, message["bytes"], metric, input_size)
                        await websocket.send_bytes(result)
                except (WebSocketDisconnect, RuntimeError):
                    break
                except Exception as error:
                    await websocket.send_json({"type": "error", "message": str(error)})
        except (WebSocketDisconnect, RuntimeError):
            pass  # The page closed while a reply was on its way.

    @app.websocket("/ws")
    async def depth_socket(websocket: WebSocket, photo: bool = False) -> None:
        """photo is for a page that wants the depth of one picture at a time. It does not stop a live view."""
        nonlocal active
        await websocket.accept()
        if not _same_origin(websocket):
            await websocket.close(CLOSE_FORBIDDEN)
            return

        if photo:
            return await photo_socket(websocket)

        # The model keeps a history of one video, so only one page can use it.
        previous, active = active, websocket
        if previous is not None:
            try:
                await previous.close(CLOSE_REPLACED)
            except (RuntimeError, WebSocketDisconnect):
                pass  # It was already closing, or its page had gone.

        sequence = 0
        try:
            while True:
                message = await websocket.receive()
                if message["type"] == "websocket.disconnect" or active is not websocket:
                    break
                try:
                    if message.get("text") is not None:
                        metric, input_size = _parse_start(message["text"])
                        await asyncio.to_thread(service.start, metric, input_size)
                        sequence = 0
                        await websocket.send_json({"type": "ready"})
                    else:
                        result = await asyncio.to_thread(
                            service.infer, message["bytes"], sequence
                        )
                        sequence += 1
                        if active is websocket:
                            await websocket.send_bytes(result)
                except (WebSocketDisconnect, RuntimeError) as error:
                    if active is not websocket or isinstance(error, WebSocketDisconnect):
                        break
                    await websocket.send_json({"type": "error", "message": str(error)})
                except Exception as error:
                    await websocket.send_json({"type": "error", "message": str(error)})
        except (WebSocketDisconnect, RuntimeError):
            pass  # The page closed while a reply was on its way.
        finally:
            if active is websocket:
                active = None

    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
    return app


def run(
    encoder: str, checkpoints_dir: Path, port: int, device: str, allow_hosts: Sequence[str] = (),
    log: bool = False,
) -> None:
    """Serve the interface on this computer until interrupted."""
    import uvicorn

    from da3d.estimators.vda_estimator import VDAEstimator

    def checkpoint(metric: bool) -> Path:
        prefix = "metric_video_depth_anything" if metric else "video_depth_anything"
        return checkpoints_dir / f"{prefix}_{encoder}.pth"

    def load_estimator(metric: bool) -> VDAEstimator:
        path = checkpoint(metric)
        if not path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {path}. See MODELS.md.")
        estimator = VDAEstimator(device=device, streaming=True)
        estimator.load_model(
            {"encoder": encoder, "checkpoint_path": str(path), "metric": metric}
        )
        return estimator

    def print_line(text: str) -> None:
        print(time.strftime("%H:%M:%S"), text, flush=True)

    info = {
        "encoder": encoder,
        "device": device,
        "relative": checkpoint(False).exists(),
        "metric": checkpoint(True).exists(),
    }
    print(f"\nOpen http://localhost:{port} in your browser. Press Ctrl+C to stop.")
    if allow_hosts:
        print(f"Also answers to {', '.join(allow_hosts)}, through a proxy on this computer.")
        print("There is no login: anyone who can reach that address can use it.\n")
    else:
        print("Only this computer can reach it.\n")
    uvicorn.run(
        create_app(load_estimator, info, allow_hosts, print_line if log else None),
        host="127.0.0.1",
        port=port,
        ws_max_size=MAX_MESSAGE_BYTES,
        log_level="warning",
    )
