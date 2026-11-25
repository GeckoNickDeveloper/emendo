"""
The WSGI application (studio §3.4, §3.5; api v2 §1).

WHAT THIS MODULE IS, AFTER v2. Construction, errors, the Angular bundle and
CORS. The endpoints themselves live beside it:

    _api              the plumbing every endpoint shares
    _api_documents    the shared per-kind set (api v2 §4), bound twice
    _api_scenario     the narrow edits, the trajectory and the report (§6, §9)
    _api_profile      the whole-document profile PUT (§5)

ROUTING:

    /api/capabilities   the reflection surface
    /api/scenario...    the active scenario: list, template, preview, delete,
                        load, new, read, edit, trajectory, report, save
    /api/profile...     the active profile: list, template, preview, delete,
                        load, new, read, replace, save
    /api/<anything>     418 unknown_endpoint (studio §3.5, §4.8)
    everything else     the Angular bundle in client/ (studio §3.5), GET only;
                        any other method -> bare 405

THE BUNDLE (studio §3.5). The contents of the Angular build's browser/ folder,
copied into client/ (not committed yet: studio §16.6). A path naming a file is
that file, or a bare 404 if absent; an extensionless path is index.html, so
Angular's pushState routes survive a refresh. With no bundle present the API
still works and non-API paths are a bare 404 (ruling): under --dev the client
runs under ng serve and needs none.

index.html is served exactly as built, and must never be cached stale: the other
files carry content hashes in their names, index.html does not, and a stale copy
after an upgrade would request files that no longer exist. Flask's defaults
already send Cache-Control: no-cache with an ETag on every file, so the browser
revalidates and gets a 304 when nothing changed [VERIFIED: probed]; a test pins
it for index.html, the one file where it matters.

NO HTML, EVER (ruling). The server is API only, except for the Angular bundle.
Under /api/ every error is the JSON shape (_errors); everywhere else it is bare
(_bare). Three layers each default to HTML and each is overridden:

    Flask/werkzeug errors   _http_error: every HTTPException not otherwise
                            handled becomes bare, keeping protocol headers
                            (Allow on 405)
    a failing error handler _no_html_guard around the WSGI app: if every
                            handler raises, werkzeug's server would emit its
                            own HTML 500 [VERIFIED: probed]
    malformed HTTP          below Flask entirely; _serve's request handler

WRONG METHOD ON A KNOWN /api/ PATH IS 418, NOT 405 (api v2 §3). An endpoint is a
method plus a path, as v2 §4 lists them, so POST /api/capabilities names an
endpoint that does not exist. werkzeug reports it as 405; one handler turns that
into 418 under /api/ and lets it through elsewhere. That single funnel covers
every method, including ones no rule lists (TRACE).

AUTOMATIC OPTIONS IS OFF ON EVERY RULE, the catch-alls included (see
_api.route).

400 IS STRUCTURE, 422 IS MEANING (api v2 §1). pydantic checks that a body has
the right keys and types; emendo alone decides whether a document is valid.
"""

# Imports
import sys
from pathlib import Path

from flask import Flask, current_app, jsonify, request, send_from_directory
from pydantic import ValidationError
from werkzeug.exceptions import HTTPException, MethodNotAllowed

from ..capabilities import Capabilities
from . import _api as api
from . import _api_documents, _api_profile, _api_scenario, _cors
from ._bare import BARE_CONTENT_TYPE, bare
from ._errors import ErrorCode, error_response
from ._files import Workspace
from ._store import KINDS, Store

# Implementation
API_PREFIX = api.API_PREFIX
CLIENT_DIR = Path(__file__).parent / "client"


def create_app(*, workspace: Path, dev: bool = False) -> Flask:
    """
    The application, serving documents from `workspace`. `dev` installs CORS for
    loopback origins (studio §3.5).

    The store hangs off the app (app.extensions), not off the module, so two
    apps — two tests — never share state.

    No static folder: Flask's default /static route would be a second file
    server beside the bundle's, answering /static/... on its own terms.
    """
    app = Flask(__name__, static_folder = None)
    app.extensions["studio"] = Store(Workspace(workspace))

    api.route(app, "/api/capabilities", _capabilities)

    for kind in KINDS:
        _api_documents.register(app, kind)
    _api_scenario.register(app)
    _api_profile.register(app)

    api.route(app, "/api/<path:rest>", _unknown_endpoint)
    api.route(app, "/", _client)
    api.route(app, "/<path:rest>", _client, endpoint = "client_path")

    app.register_error_handler(ValidationError, _malformed)
    app.register_error_handler(api.Refused, lambda refused: refused.response)
    app.register_error_handler(HTTPException, _http_error)
    app.register_error_handler(Exception, _internal_error)

    if dev:
        _cors.install(app, prefix = API_PREFIX)

    app.wsgi_app = _no_html_guard(app.wsgi_app, app.logger)
    return app


# ── Endpoints ─────────────────────────────────────────────────────────────────

def _capabilities():
    """
    studio §4.3, api v2 §10. FLAT: describe_all()'s keys at the top level, plus
    two the server supplies (ruling).

    `channels` is null until Capabilities.channels() exists (studio §5 item 9).
    setdefault, not assignment: when channels() lands inside describe_all(), this
    line stops doing anything and the response keeps its shape.

    `studio_version` is null until version stamping is settled (studio §16.6).
    It is the one field the server adds on its own account (studio §4.3).
    """
    api.no_query()
    body = Capabilities.describe_all()
    body.setdefault("channels", None)
    body["studio_version"] = None
    return jsonify(body)


# ── Fallbacks ─────────────────────────────────────────────────────────────────

def _unknown_endpoint(rest: str = ""):
    return _teapot()


def _client(rest: str = ""):
    """
    The bundle (see module docstring).

    `/api/` itself also lands here: the path converter needs a non-empty
    segment, so /api/<path:rest> does not match it. It is under the prefix, so
    it is a teapot. It is NOT given a rule of its own: a rule for /api/ makes
    werkzeug redirect /api to it (308) [VERIFIED: probed], and /api without the
    slash belongs to Angular (ruling).

    send_from_directory refuses paths that escape CLIENT_DIR and raises
    NotFound for a missing file; _http_error makes that a bare 404.
    """
    if request.path.startswith(API_PREFIX):
        return _teapot()
    if "." in rest.rsplit("/", 1)[-1]:
        return send_from_directory(CLIENT_DIR, rest)
    if not (CLIENT_DIR / "index.html").is_file():
        return bare(404)
    return send_from_directory(CLIENT_DIR, "index.html")


# ── Error handlers ────────────────────────────────────────────────────────────

def _teapot():
    return error_response(ErrorCode.UNKNOWN_ENDPOINT,
                          detail = {"method": request.method, "path": request.path})


def _malformed(error: ValidationError):
    """A body that failed its DTO: 400, naming each offending field."""
    detail = [{"path": ".".join(str(part) for part in item["loc"]),
               "message": item["msg"]} for item in error.errors()]
    return error_response(ErrorCode.MALFORMED_REQUEST, detail = detail)


def _http_error(error: HTTPException):
    """
    Every HTTPException, from routing or from Flask's own fallback.

    A wrong method under /api/ is the teapot (api v2 §3). Anything else is bare,
    keeping the protocol headers werkzeug attached (Allow on a 405) and
    dropping its text/html label. This includes Flask's InternalServerError,
    which is what arrives here when _internal_error itself raises.
    """
    if isinstance(error, MethodNotAllowed) and request.path.startswith(API_PREFIX):
        return _teapot()
    headers = [(key, value) for key, value in error.get_headers()
               if key.lower() != "content-type"]
    return bare(error.code, headers)


def _internal_error(error: Exception):
    """
    500 for anything unhandled that is not an HTTPException (those go to
    _http_error): type and message in the body, the traceback on the server's
    console.
    """
    current_app.logger.exception("unhandled exception")
    return error_response(ErrorCode.INTERNAL_ERROR,
                          detail = {"type": type(error).__name__,
                                    "message": str(error)})


def _no_html_guard(wsgi_app, logger):
    """
    The last line: an exception escaping Flask altogether — every error handler
    having raised — would reach werkzeug's server, which answers with its own
    HTML 500 [VERIFIED: probed]. Answer bare instead, and log what escaped.

    exc_info is passed to start_response only if Flask had already called it:
    PEP 3333 requires it for a second call, and werkzeug's test client re-raises
    whenever it is given [VERIFIED: probed], so passing it unconditionally would
    make this path untestable.
    """
    def guarded(environ, start_response):
        started = False

        def tracking(status, headers, exc_info = None):
            nonlocal started
            started = True
            return start_response(status, headers, exc_info)

        try:
            return wsgi_app(environ, tracking)
        except Exception:
            logger.exception("error handling failed")
            start_response("500 INTERNAL SERVER ERROR",
                           [("Content-Type", BARE_CONTENT_TYPE),
                            ("Content-Length", "0")],
                           sys.exc_info() if started else None)
            return [b""]
    return guarded