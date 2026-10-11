"""
tests/test_studio_server.py

studio §14 step 1: the server skeleton, GET /api/capabilities, the /api/ 418,
the non-API fallback, the error shape, --dev CORS, and the socket.

`integration`: needs Flask, from the `studio` extra (pytest marker definition in
pyproject.toml). The launcher's own behaviour needs no Flask and lives in
tests/test_studio_cli.py.
"""

import errno
import socket
import threading
import time
import json
import urllib.request

import pytest

from emendo.capabilities import Capabilities
from emendo.studio import bind, create_app, serve
from emendo.studio import _serve
from emendo.studio._errors import ERRORS, ErrorCode

from emendo.studio import _app, _serve
from emendo.studio._bare import BARE_CONTENT_TYPE

pytestmark = pytest.mark.integration

LOOPBACK = "http://localhost:4200"


@pytest.fixture(autouse = True)
def no_bundle(tmp_path, monkeypatch):
    """Every test starts with NO bundle, whatever sits in the real client/
    (git-ignored, copied in by hand: studio §16.6). Tests that want one ask
    for `bundle`."""
    monkeypatch.setattr(_app, "CLIENT_DIR", tmp_path / "absent")


@pytest.fixture
def workspace(tmp_path):
    """An empty workspace: the server reads and writes documents only here."""
    root = tmp_path / "workspace"
    root.mkdir()
    return root


@pytest.fixture
def client(workspace):
    return create_app(workspace = workspace).test_client()


@pytest.fixture
def dev_client(workspace):
    return create_app(workspace = workspace, dev = True).test_client()


# ─── GET /api/capabilities (studio §4.3) ───────────────────────────────────────

def test_capabilities_is_describe_plus_two_null_keys(client):
    response = client.get("/api/capabilities")
    assert response.status_code == 200
    assert response.mimetype == "application/json"
    body = response.get_json()
    assert body.pop("channels") is None           # studio §5 item 9, not landed
    assert body.pop("studio_version") is None     # studio §16.6, not settled
    # FLAT: nothing else added. Compared after a JSON round trip, because
    # generators()["kinematic"][...]["minimum_keyframes"] is keyed by int
    # spline order, and JSON object keys are always strings.
    assert body == json.loads(json.dumps(Capabilities.describe_all()))


def test_head_on_a_get_endpoint_is_automatic(client):
    """Ruling: HEAD is GET without the body, so it is not a wrong method."""
    response = client.head("/api/capabilities")
    assert response.status_code == 200
    assert response.data == b""


# ─── 418 under /api/ (studio §3.5, §4.8) ───────────────────────────────────────

@pytest.mark.parametrize("method,path", [
    ("GET",     "/api/"),
    ("GET",     "/api/nope"),
    ("POST",    "/api/nope"),
    ("GET",     "/api/generator/abc/sample"),     # not built yet: 418 until then
    # A known path with the wrong method names no endpoint (ruling).
    ("POST",    "/api/capabilities"),
    ("PUT",     "/api/capabilities"),
    ("PATCH",   "/api/capabilities"),
    ("DELETE",  "/api/capabilities"),
    ("OPTIONS", "/api/capabilities"),             # automatic OPTIONS is off
    ("TRACE",   "/api/capabilities"),             # a method no rule lists
])
def test_unknown_endpoint_is_418_in_the_one_error_shape(client, method, path):
    response = client.open(path, method = method)
    assert response.status_code == 418
    assert response.get_json() == {
        "error": "unknown_endpoint",
        "message": ERRORS[ErrorCode.UNKNOWN_ENDPOINT][1],
        "detail": {"method": method, "path": path},
    }


# ─── Outside /api/ ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("path", [
    "/", "/editor", "/editor/keyframes", "/api", "/main-abc123.js", "/favicon.ico",
])
def test_non_api_get_is_a_bare_404(client, path):
    """Until the placeholder discussion (ruling). `/api` has no slash, so it is
    not under the prefix: once the bundle ships it is an Angular route."""
    response = client.get(path)
    assert response.status_code == 404
    assert response.data == b""
    assert response.content_type == BARE_CONTENT_TYPE


@pytest.mark.parametrize("method,path", [
    ("POST", "/editor"), ("DELETE", "/"), ("OPTIONS", "/editor"), ("PUT", "/api"),
])
def test_non_api_other_methods_are_a_bare_405(client, method, path):
    """Ruling: not API paths, so studio §4.8's table does not govern them. Bare
    (no HTML, ruling), but Allow survives: HTTP requires it on a 405."""
    response = client.open(path, method = method)
    assert response.status_code == 405
    assert response.data == b""
    assert response.content_type == BARE_CONTENT_TYPE
    assert {m.strip() for m in response.headers["Allow"].split(",")} == {"GET", "HEAD"}


# ─── 500 (studio §4.8) ─────────────────────────────────────────────────────────

def test_unhandled_exception_is_500_with_type_and_message(client, monkeypatch,
                                                          caplog):
    def explode():
        raise RuntimeError("probe")

    monkeypatch.setattr(Capabilities, "describe_all", staticmethod(explode))
    response = client.get("/api/capabilities")
    assert response.status_code == 500
    assert response.get_json() == {
        "error": "internal_error",
        "message": ERRORS[ErrorCode.INTERNAL_ERROR][1],
        "detail": {"type": "RuntimeError", "message": "probe"},
    }
    assert "RuntimeError: probe" in caplog.text    # traceback on the console


def test_error_registry_statuses():
    """One code per meaning; 409 has three, each a different conflict."""
    assert sorted(status for status, _ in ERRORS.values()) == \
        [400, 403, 404, 409, 409, 409, 418, 422, 500]


# ─── --dev CORS (studio §3.5) ──────────────────────────────────────────────────

def test_no_cors_headers_without_dev(client):
    response = client.get("/api/capabilities", headers = {"Origin": LOOPBACK})
    assert "Access-Control-Allow-Origin" not in response.headers


@pytest.mark.parametrize("origin", [
    "http://localhost:4200", "http://127.0.0.1:4200", "http://localhost",
])
def test_dev_echoes_a_loopback_origin(dev_client, origin):
    response = dev_client.get("/api/capabilities", headers = {"Origin": origin})
    assert response.headers["Access-Control-Allow-Origin"] == origin
    assert "Origin" in response.vary
    assert "Access-Control-Allow-Credentials" not in response.headers


@pytest.mark.parametrize("origin", [
    "http://evil.example", "http://localhost.evil.com", "http://127.0.0.1.nip.io",
    "https://localhost:4200", "null",
])
def test_dev_refuses_any_other_origin(dev_client, origin):
    response = dev_client.get("/api/capabilities", headers = {"Origin": origin})
    assert "Access-Control-Allow-Origin" not in response.headers


def test_dev_preflight_is_204(dev_client):
    response = dev_client.options("/api/capabilities", headers = {
        "Origin": LOOPBACK,
        "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type",
    })
    assert response.status_code == 204
    assert response.content_type == BARE_CONTENT_TYPE
    assert response.headers["Access-Control-Allow-Origin"] == LOOPBACK
    assert response.headers["Access-Control-Allow-Methods"] == "GET, POST, PUT, DELETE"
    assert response.headers["Access-Control-Allow-Headers"] == "Content-Type"


def test_dev_preflight_from_a_foreign_origin_is_418(dev_client):
    response = dev_client.options("/api/capabilities", headers = {
        "Origin": "http://evil.example", "Access-Control-Request-Method": "POST",
    })
    assert response.status_code == 418


def test_dev_bare_options_is_not_a_preflight(dev_client):
    """No Access-Control-Request-Method: an ordinary wrong method."""
    response = dev_client.options("/api/capabilities",
                                  headers = {"Origin": LOOPBACK})
    assert response.status_code == 418


@pytest.mark.parametrize("method,path,status", [
    ("GET", "/api/nope", 418), ("POST", "/api/capabilities", 418),
])
def test_dev_error_responses_carry_cors(dev_client, method, path, status):
    """So the dev client reads studio's error instead of a network failure."""
    response = dev_client.open(path, method = method,
                               headers = {"Origin": LOOPBACK})
    assert response.status_code == status
    assert response.headers["Access-Control-Allow-Origin"] == LOOPBACK


def test_dev_leaves_non_api_paths_alone(dev_client):
    response = dev_client.get("/editor", headers = {"Origin": LOOPBACK})
    assert "Access-Control-Allow-Origin" not in response.headers


# ─── The Angular bundle (studio §3.5) ─────────────────────────────────────────

INDEX = b"<!doctype html><title>emendo studio</title><app-root></app-root>"
SCRIPT = b"console.log('main');"


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    """A stand-in for the browser/ folder of an Angular build, beside a file
    that must never be reachable from it."""
    root = tmp_path / "client"
    (root / "media").mkdir(parents = True)
    (root / "index.html").write_bytes(INDEX)
    (root / "main-ABC123.js").write_bytes(SCRIPT)
    (root / "media" / "logo.svg").write_bytes(b"<svg/>")
    (tmp_path / "secret.txt").write_bytes(b"SECRET")
    monkeypatch.setattr(_app, "CLIENT_DIR", root)
    return root


@pytest.mark.parametrize("path", ["/", "/editor", "/editor/keyframes", "/api"])
def test_extensionless_paths_are_index_html(client, bundle, path):
    """pushState routes survive a refresh; `/api` without the slash is one."""
    response = client.get(path)
    assert response.status_code == 200
    assert response.data == INDEX                   # served exactly as built
    assert response.mimetype == "text/html"
    assert response.headers["Cache-Control"] == "no-cache"


def test_index_html_by_name_is_not_cached_either(client, bundle):
    assert client.get("/index.html").headers["Cache-Control"] == "no-cache"


@pytest.mark.parametrize("path,body", [
    ("/main-ABC123.js", SCRIPT), ("/media/logo.svg", b"<svg/>"),
])
def test_bundle_files_are_served_as_they_are(client, bundle, path, body):
    response = client.get(path)
    assert response.status_code == 200
    assert response.data == body


def test_a_script_gets_a_javascript_type(client, bundle):
    """Module scripts are refused by browsers under any other type."""
    assert "javascript" in client.get("/main-ABC123.js").mimetype


@pytest.mark.parametrize("path", ["/missing.js", "/media/missing.png"])
def test_a_missing_file_is_a_bare_404_not_index_html(client, bundle, path):
    response = client.get(path)
    assert response.status_code == 404
    assert response.data == b""
    assert response.content_type == BARE_CONTENT_TYPE


@pytest.mark.parametrize("path", [
    "/../secret.txt", "/%2e%2e/secret.txt", "/media/../../secret.txt",
    "/..%2fsecret.txt", "/media/..%2f..%2fsecret.txt",
])
def test_nothing_outside_the_bundle_is_reachable(client, bundle, path):
    response = client.get(path)
    assert b"SECRET" not in response.data


def test_the_api_is_unchanged_with_a_bundle(client, bundle):
    assert client.get("/api/capabilities").status_code == 200
    assert client.get("/api/nope").status_code == 418
    assert client.get("/api/").status_code == 418


def test_other_methods_stay_a_bare_405_with_a_bundle(client, bundle):
    response = client.post("/editor")
    assert response.status_code == 405
    assert response.data == b""




# ─── No HTML, ever (ruling) ────────────────────────────────────────────────────

_SWEEP = [
    ("GET", "/api/capabilities"), ("HEAD", "/api/capabilities"),
    ("GET", "/api/nope"), ("POST", "/api/capabilities"), ("OPTIONS", "/api/x"),
    ("GET", "/"), ("GET", "/editor"), ("GET", "/api"), ("GET", "/a.js"),
    ("POST", "/editor"), ("DELETE", "/"), ("TRACE", "/editor"),
]


@pytest.mark.parametrize("dev", [False, True])
@pytest.mark.parametrize("method,path", _SWEEP)
def test_no_response_is_html(method, path, dev, workspace):
    response = create_app(workspace = workspace, dev = dev).test_client().open(
        path, method = method, headers = {"Origin": LOOPBACK})
    assert "html" not in response.content_type
    assert b"<" not in response.data


def _explode(*args, **kwargs):
    raise ValueError("this handler is broken too")


def test_a_failing_500_handler_still_answers_bare(monkeypatch, workspace):
    """_internal_error raising sends Flask to its InternalServerError fallback,
    which _http_error turns bare."""
    monkeypatch.setattr(_app, "_internal_error", _explode)
    monkeypatch.setattr(Capabilities, "describe", staticmethod(_explode))
    response = create_app(workspace = workspace).test_client().get("/api/capabilities")
    assert response.status_code == 500
    assert response.data == b""
    assert response.content_type == BARE_CONTENT_TYPE


def test_every_handler_failing_still_answers_bare(monkeypatch, caplog, workspace):
    """Both handlers raising: the exception escapes Flask and _no_html_guard is
    the only thing between it and werkzeug's HTML 500."""
    monkeypatch.setattr(_app, "_internal_error", _explode)
    monkeypatch.setattr(_app, "_http_error", _explode)
    monkeypatch.setattr(Capabilities, "describe", staticmethod(_explode))
    response = create_app(workspace = workspace).test_client().get("/api/capabilities")
    assert response.status_code == 500
    assert response.data == b""
    assert response.content_type == BARE_CONTENT_TYPE
    assert "error handling failed" in caplog.text


@pytest.fixture
def live_port(monkeypatch, workspace):
    """A real server on a real socket, torn down after the test."""
    captured = {}
    real = _serve.make_server

    def capture(*args, **kwargs):
        captured["server"] = real(*args, **kwargs)
        return captured["server"]

    monkeypatch.setattr(_serve, "make_server", capture)
    sock = bind(0)
    port = sock.getsockname()[1]
    thread = threading.Thread(target = serve, args = (sock,),
                              kwargs = {"workspace": workspace, "launch": False,
                                        "dev": False},
                              daemon = True)
    thread.start()
    deadline = time.monotonic() + 5
    while "server" not in captured and time.monotonic() < deadline:
        time.sleep(0.01)
    yield port
    captured["server"].shutdown()
    thread.join(timeout = 5)


def _raw(port: int, data: bytes) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout = 5) as conn:
        conn.sendall(data)
        out = b""
        while chunk := conn.recv(65536):
            out += chunk
    return out


@pytest.mark.parametrize("request_bytes", [
    b"NONSENSE\r\n\r\n",                                    # garbage request line
    b"GET / HTTP/9.9\r\nHost: x\r\n\r\n",                      # unknown version
    b"GET /" + b"a" * 70000 + b" HTTP/1.1\r\nHost: x\r\n\r\n",   # URL over 64 KB
], ids = ["garbage", "http-9.9", "long-url"])
def test_malformed_http_gets_no_html_from_the_server_layer(live_port, request_bytes):
    """Below Flask: Python's HTTP server answers these itself (_PlainErrors)."""
    response = _raw(live_port, request_bytes)
    head, _, body = response.partition(b"\r\n\r\n")
    assert b"html" not in head.lower()
    assert body == b""


def test_long_url_is_414_labelled_plain(live_port):
    head = _raw(live_port, b"GET /" + b"a" * 70000 + b" HTTP/1.1\r\nHost: x\r\n\r\n")
    assert head.startswith(b"HTTP/1.1 414")
    assert BARE_CONTENT_TYPE.encode() in head


# ─── The socket (studio §3.4) ──────────────────────────────────────────────────

def test_bind_is_loopback_only():
    sock = bind(0)
    try:
        assert sock.getsockname()[0] == "127.0.0.1"
    finally:
        sock.close()


def test_bind_on_a_busy_port_raises_eaddrinuse():
    busy = bind(0)
    try:
        with pytest.raises(OSError) as raised:
            bind(busy.getsockname()[1])
        assert raised.value.errno == errno.EADDRINUSE
    finally:
        busy.close()


class _InterruptedServer:
    """Stands in for werkzeug's server: Ctrl-C arrives at once."""

    def serve_forever(self):
        raise KeyboardInterrupt

    def server_close(self):
        pass


@pytest.mark.parametrize("launch", [True, False])
def test_browser_opens_only_when_asked_and_after_bind(monkeypatch, capsys, launch,
                                                     workspace):
    opened = []
    monkeypatch.setattr(_serve, "make_server", lambda *a, **k: _InterruptedServer())
    monkeypatch.setattr(_serve.webbrowser, "open", opened.append)
    sock = bind(0)
    url = f"http://127.0.0.1:{sock.getsockname()[1]}/"

    assert serve(sock, workspace = workspace, launch = launch,
                 dev = False) == 0                           # Ctrl-C -> 0
    assert opened == ([url] if launch else [])
    assert url in capsys.readouterr().out


def test_serve_answers_on_the_socket_it_was_given(monkeypatch, workspace):
    """End to end over a real socket: bind, hand over by fd, serve, shut down."""
    captured = {}
    real = _serve.make_server

    def capture(*args, **kwargs):
        captured["server"] = real(*args, **kwargs)
        return captured["server"]

    monkeypatch.setattr(_serve, "make_server", capture)
    sock = bind(0)
    port = sock.getsockname()[1]
    thread = threading.Thread(target = serve, args = (sock,),
                              kwargs = {"workspace": workspace, "launch": False,
                                        "dev": False},
                              daemon = True)
    thread.start()
    try:
        deadline = time.monotonic() + 5
        while "server" not in captured and time.monotonic() < deadline:
            time.sleep(0.01)
        with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/capabilities", timeout = 5) as reply:
            assert reply.status == 200
    finally:
        captured["server"].shutdown()
        thread.join(timeout = 5)
    assert not thread.is_alive()