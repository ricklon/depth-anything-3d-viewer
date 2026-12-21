import base64
import json
import re
import shutil

import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402
from web_fakes import INFO, FakeEstimator, grid_picture  # noqa: E402

from da3d.estimators import DepthPrediction, DepthSemantics  # noqa: E402
from da3d.web import server  # noqa: E402
from da3d.web.protocol import FLAG_METRIC, HEADER, encode_depth  # noqa: E402
from da3d.web.server import CLOSE_FORBIDDEN, CLOSE_REPLACED, create_app, host_name  # noqa: E402


@pytest.fixture
def loaded():
    return []


@pytest.fixture
def client(loaded):
    def load(metric):
        loaded.append(FakeEstimator(metric))
        return loaded[-1]

    with TestClient(create_app(load, INFO), base_url="http://localhost") as client:
        yield client


def connect(client, **headers):
    return client.websocket_connect("ws://localhost/ws", headers=headers)


def start(socket, metric=False, input_size=518):
    socket.send_json({"type": "start", "metric": metric, "inputSize": input_size})
    return socket.receive_json()


def jpeg(width=64, height=48):
    return cv2.imencode(".jpg", np.full((height, width, 3), 128, np.uint8))[1].tobytes()


def decode(message):
    _, width, height, low, high, _, _, flags, sequence = HEADER.unpack_from(message)
    raw = np.frombuffer(message, "<u2", offset=HEADER.size).reshape(height, width)
    values = low + (raw.astype(float) - 1) / 65534 * (high - low)
    return np.where(raw == 0, np.nan, values), flags, sequence


def test_encoded_depth_round_trips_and_marks_invalid_pixels():
    depth = np.array([[0.5, 2.0], [np.nan, 9.0]], dtype=np.float32)
    valid = np.array([[True, True], [True, False]])
    prediction = DepthPrediction(depth, DepthSemantics.METRIC, valid_mask=valid)

    values, flags, sequence = decode(encode_depth(prediction, 12.0, 7))

    np.testing.assert_allclose(values, [[0.5, 2.0], [np.nan, np.nan]], atol=1e-4)
    assert (flags, sequence) == (FLAG_METRIC, 7)


@pytest.mark.parametrize("value", [0.0, 4.0])
def test_encoding_handles_flat_and_fully_invalid_depth(value):
    depth = np.full((2, 3), value, dtype=np.float32)
    prediction = DepthPrediction(depth, DepthSemantics.INVERSE, valid_mask=depth > 0)

    values, _, _ = decode(encode_depth(prediction, 0.0, 0))

    assert np.isnan(values).all() if value == 0 else (values == 4.0).all()


def test_page_is_served_with_security_headers(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "default-src 'self'" in response.headers["content-security-policy"]
    for asset in ("app.js", "three/three.module.js", "three/three.core.js"):
        assert client.get(f"/{asset}").status_code == 200, asset


def test_frames_return_depth_in_order(client, loaded):
    with connect(client, origin="http://localhost") as socket:
        assert start(socket, input_size=280) == {"type": "ready"}
        for expected in range(2):
            socket.send_bytes(jpeg())
            values, flags, sequence = decode(socket.receive_bytes())
            assert values.shape == (48, 64)
            assert (flags, sequence) == (0, expected)
    assert loaded[0].input_size == 280


def test_restart_clears_history_and_reloads_only_for_another_model(client, loaded):
    with connect(client) as socket:
        start(socket)
        start(socket, input_size=392)
        assert [(model.metric, model.resets) for model in loaded] == [(False, 2)]
        start(socket, metric=True)
        assert [model.metric for model in loaded] == [False, True]


@pytest.mark.parametrize(
    ("message", "reason"),
    [
        ("not json", "Malformed"),
        ('{"type": "start", "metric": "yes", "inputSize": 518}', "Malformed"),
        ('{"type": "start", "metric": false, "inputSize": 99999}', "inputSize"),
        (b"not an image", "not a readable image"),
        (jpeg(width=2000), "Frame sides"),
        (jpeg(), "start message"),
    ],
)
def test_bad_messages_are_reported_without_dropping_the_connection(client, message, reason):
    with connect(client) as socket:
        (socket.send_bytes if isinstance(message, bytes) else socket.send_text)(message)
        assert reason in socket.receive_json()["message"]
        assert start(socket) == {"type": "ready"}


def test_missing_model_is_reported(loaded):
    def load(metric):
        raise FileNotFoundError("Model checkpoint not found")

    with TestClient(create_app(load, INFO), base_url="http://localhost") as client:
        with connect(client) as socket:
            assert start(socket)["message"] == "Model checkpoint not found"


def test_other_websites_cannot_use_the_model(client, loaded):
    with connect(client, origin="https://evil.test") as socket:
        with pytest.raises(WebSocketDisconnect) as closed:
            socket.receive_json()
    assert closed.value.code == CLOSE_FORBIDDEN
    assert loaded == []


def test_unknown_host_names_are_rejected(client):
    assert client.get("/", headers={"host": "evil.test"}).status_code == 400


def test_an_allowed_host_name_works_over_https():
    name = "mypc.example.ts.net"
    app = create_app(lambda metric: FakeEstimator(metric), INFO, [name.upper()])
    with TestClient(app, base_url=f"https://{name}") as client:
        assert client.get("/api/info").status_code == 200
        assert client.get("/", headers={"host": "other.example.ts.net"}).status_code == 400
        # Other websites still cannot use it.
        evil = {"origin": "https://evil.test"}
        assert client.post("/api/live", headers=evil).status_code == 403
        own = {"origin": f"https://{name}", "host": name}
        with client.websocket_connect(f"wss://{name}/ws", headers=own) as socket:
            socket.send_text('{"type": "start", "metric": false, "inputSize": 518}')
            assert socket.receive_json() == {"type": "ready"}


@pytest.mark.parametrize("name", ["*", "*.ts.net", "https://mypc.ts.net", "mypc.ts.net:443", ""])
def test_wildcards_and_addresses_are_not_host_names(name):
    with pytest.raises(ValueError):
        host_name(name)


def test_newest_page_takes_over(client):
    with connect(client) as first:
        start(first)
        with connect(client) as second:
            with pytest.raises(WebSocketDisconnect) as closed:
                first.receive_json()
            assert closed.value.code == CLOSE_REPLACED
            assert start(second) == {"type": "ready"}


def test_photos_and_a_live_view_share_the_computer(client, loaded):
    photo_at = "ws://localhost/ws?photo=1"
    with connect(client) as live:
        start(live)
        live.send_bytes(jpeg())
        assert decode(live.receive_bytes())[2] == 0
        with client.websocket_connect(photo_at) as photo, client.websocket_connect(photo_at) as another:
            for socket in (photo, another):
                assert start(socket, input_size=280) == {"type": "ready"}
                socket.send_bytes(jpeg())
                assert decode(socket.receive_bytes())[0].shape == (48, 64)
            assert start(another, metric=True) == {"type": "ready"}  # The other kind of model.
            another.send_bytes(jpeg())
            assert decode(another.receive_bytes())[1]
        live.send_bytes(jpeg())  # Its video goes on, and was not started again.
        assert decode(live.receive_bytes())[2] == 1
        assert loaded[0].resets == 1 and loaded[0].input_size == 518
    assert len(loaded) == 3  # The live one, then one for each kind of photo.


def grid_request(client, picture, corners, headers=None, **changes):
    params = {"columns": 5, "rows": 3, "square": 0.0254, "focal": 470} | changes
    params["corners"] = ",".join(str(value) for value in np.ravel(corners))
    body = picture if isinstance(picture, bytes) else cv2.imencode(".png", picture)[1].tobytes()
    return client.post("/api/grid", params=params, content=body, headers=headers)


def test_grid_endpoint_measures_and_explains_failures(client):
    picture, corners = grid_picture()

    assert grid_request(client, picture, corners).json()["focal"] == pytest.approx(450, rel=0.03)
    error = grid_request(client, picture, corners, columns=4).json()["error"]
    assert "5 across and 3 down, not 4 and 3" in error


def test_grid_endpoint_rejects_other_sites_and_bad_requests(client):
    picture, corners = grid_picture()
    evil = {"origin": "http://evil.example"}

    assert grid_request(client, picture, corners, headers=evil).status_code == 403
    assert grid_request(client, picture, corners, columns=1000).status_code == 422
    assert grid_request(client, picture, corners, square="nan").status_code == 422
    assert grid_request(client, picture, corners[:3]).status_code == 400
    assert grid_request(client, b"not a picture", corners).status_code == 400
    assert grid_request(client, b"x" * (4 * 1024 * 1024 + 1), corners).status_code == 413


@pytest.mark.parametrize("tilt", [2, 40])
def test_squares_are_counted_for_the_user_to_check(client, tilt):
    picture, corners = grid_picture(tilt=tilt)
    body = {
        "picture": base64.b64encode(cv2.imencode(".png", picture)[1]).decode(),
        "corners": corners.tolist(), "focal": 470,
    }
    assert client.post("/api/count", json=body).json() == {"count": [5, 3]}
    assert client.post("/api/count", json=body, headers={"origin": "http://evil.example"}).status_code == 403
    for bad in ({"corners": [[0, 0]]}, {"focal": 1}, {"picture": "x"}):
        assert client.post("/api/count", json={**body, **bad}).status_code == 400


def test_files_are_compressed_for_slow_connections(client):
    reply = client.get("/app.js", headers={"accept-encoding": "gzip"})
    assert reply.headers["content-encoding"] == "gzip"


def test_a_phone_is_told_to_keep_every_file_the_page_needs(client):
    script = client.get("/sw.js")
    assert script.headers["content-type"].startswith("text/javascript")
    files = json.loads(re.search(r"const FILES = (.*);", script.text)[1])
    assert {"/", "/app.js", "/phone.css", "/manifest.json", "/brand/cr.css"} <= set(files)
    assert not any("three" in name for name in files)
    for name in files:
        assert client.get(name).status_code == 200


def test_a_changed_file_makes_a_new_version(client, tmp_path, monkeypatch):
    before = client.get("/sw.js").text
    copy = tmp_path / "static"
    shutil.copytree(server.STATIC_DIR, copy)
    monkeypatch.setattr(server, "STATIC_DIR", copy)
    assert client.get("/sw.js").text == before
    (copy / "guide.js").write_text("// Changed.")
    assert client.get("/sw.js").text != before


def test_the_page_can_be_installed(client):
    manifest = client.get("/manifest.json").json()
    for icon in manifest["icons"]:
        picture = cv2.imdecode(np.frombuffer(client.get(f"/{icon['src']}").content, np.uint8), 1)
        assert f"{picture.shape[1]}x{picture.shape[0]}" == icon["sizes"]


def test_the_log_names_the_device_and_stays_on_one_line():
    lines = []
    app = create_app(lambda metric: FakeEstimator(metric), INFO, log=lines.append)
    phone = {"user-agent": "Mozilla/5.0 (Android 17; Mobile) Firefox/162.0", "x-forwarded-for": "100.64.0.9"}
    with TestClient(app, base_url="http://localhost") as client:
        client.get("/app.js", headers=phone)
        assert client.post("/api/report", content="Broken\n12:00:00 made up", headers=phone).status_code == 204
        assert client.post("/api/report", content="x", headers={"origin": "https://evil.test"}).status_code == 403
        assert client.post("/api/report", content="x" * 5000).status_code == 413
    assert lines == [
        "100.64.0.9 Firefox/Android localhost GET /app.js 200",
        "100.64.0.9 Firefox/Android SAYS Broken 12:00:00 made up",
    ]
