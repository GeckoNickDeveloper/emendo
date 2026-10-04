"""
Bind, launch, serve (studio §3.4).

LOOPBACK ONLY. HOST is 127.0.0.1 and there is no --host: the bind IS the
security model (studio §3.4), not a default somebody can widen.

THE SOCKET IS BOUND HERE, then handed to werkzeug (fd=). werkzeug's own bind
failure prints its own advice and raises SystemExit [VERIFIED: probed]. Binding
first turns a busy port into a plain OSError the launcher words, keeps that
failure separate from anything that goes wrong while serving, and guarantees the
browser opens only once something is listening.

SO_REUSEADDR ON POSIX. Without it, restarting right after Ctrl-C fails with
EADDRINUSE while the previous run's connections sit in TIME_WAIT, and the
launcher would report a port "in use" by a process that no longer exists. On
Linux it still refuses a port with a LIVE listener, so a genuinely busy port is
still detected [VERIFIED: probed]. Not set elsewhere: on Windows SO_REUSEADDR
lets a second socket take over a port that is in use [UNSOURCED — not probed].

NO HTML AT THE SERVER LAYER EITHER (ruling). A malformed request — a garbage
request line, an unknown HTTP version, a URL over 64 KB — is answered by
Python's HTTP server before Flask runs, with an HTML error page by default
[VERIFIED: probed]. _PlainErrors empties that page and labels it text/plain.
For a request line too broken to carry a version, what arrives depends on the
Python release: up to 3.13.14 http.server answers as for HTTP/0.9, so with an
empty body nothing at all is sent; from 3.13.15 it sends a status line and
headers (text/plain, Content-Length: 0) [VERIFIED: probed, and CPython source
diff v3.13.14 -> v3.13.15]. Either way, no HTML.

REQUEST LOG: errors only by default, every request with --dev (ruling). A
keyframe drag fires many requests; a line each would bury the one that matters.
"""

# Imports
import logging
import os
import socket
import webbrowser

from werkzeug.serving import WSGIRequestHandler, make_server

from ._app import create_app
from ._bare import BARE_CONTENT_TYPE

# Implementation
HOST = "127.0.0.1"


class _PlainErrors(WSGIRequestHandler):
    """http.server's send_error, with an empty body instead of an HTML page.
    werkzeug does not override send_error [VERIFIED: probed], so these two
    attributes are all it reads."""

    error_content_type = BARE_CONTENT_TYPE
    error_message_format = ""


def bind(port: int) -> socket.socket:
    """
    A listening socket on HOST:port. Raises OSError (EADDRINUSE for a busy port).

    Port 0 is accepted here, for tests; the CLI refuses it (argument policy).
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if os.name == "posix":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((HOST, port))
        sock.listen()
    except OSError:
        sock.close()
        raise
    return sock


def serve(sock: socket.socket, *, workspace, launch: bool, dev: bool) -> int:
    """
    Serve on `sock` until Ctrl-C, then shut down cleanly. Returns 0.

    `launch` opens the default browser after the socket is listening; the
    launcher already folds --dev into it (--dev implies --no-launch).
    """
    logging.getLogger("werkzeug").setLevel(logging.INFO if dev else logging.WARNING)

    port = sock.getsockname()[1]
    try:
        server = make_server(HOST, port,
                             create_app(workspace = workspace, dev = dev),
                             threaded = True, request_handler = _PlainErrors,
                             fd = sock.fileno())
    finally:
        sock.close()        # werkzeug holds its own duplicate of the descriptor

    url = f"http://{HOST}:{port}/"
    print(f"emendo studio: {url}")
    print(f"workspace: {workspace}")
    if dev:
        print("dev mode: CORS open to loopback origins; request log on")
    if launch:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0