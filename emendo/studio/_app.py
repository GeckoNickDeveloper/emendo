"""
The WSGI application (studio §3.4, §3.5).

ROUTING, IN THREE PARTS:

    /api/capabilities   the reflection surface
    /api/files          the workspace's scenarios and profiles
    /api/scenario...    the open scenario: new, load, read, edit, solve,
                        report, save
    /api/profile...     the open profile: new, load, read, replace, save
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

WRONG METHOD ON A KNOWN /api/ PATH IS 418, NOT 405 (ruling). An endpoint is a
method plus a path, as studio §4.6's table lists them, so POST
/api/capabilities names an endpoint that does not exist. werkzeug reports it as
405; one handler turns that into 418 under /api/ and lets it through elsewhere.
That single funnel covers every method, including ones no rule lists (TRACE).

AUTOMATIC OPTIONS IS OFF ON EVERY RULE, the catch-alls included. Flask answers
OPTIONS itself on any rule that allows it, and the non-API catch-all also
matches /api/... paths, so one rule left on is enough to answer OPTIONS
/api/capabilities with 200 [VERIFIED: probed]. HEAD stays automatic: HTTP
defines it as GET without the body (ruling).

NO VALIDATION LAYER (studio §3.4). When endpoints that take a body arrive, the
body goes to emendo's from_dict and nowhere else.
"""

# Imports
import sys
from pathlib import Path

from flask import Flask, current_app, jsonify, request, send_from_directory
from pydantic import BaseModel, ValidationError
from werkzeug.exceptions import HTTPException, MethodNotAllowed

from ..capabilities import Capabilities
from . import _cors
from ..errors import EmendoError
from ..sensors.generators import Generator
from ..sensors.noises import NoiseRegistry       # the boundary's one exception
from . import _cors, _templates
from ._bare import BARE_CONTENT_TYPE, bare
from ._dto import (
    KeyframesIn, LoadIn, NewIn, ProfileIn, RenderQuery, SaveIn, SettingsIn,
)
from ._errors import ErrorCode, error_response
from ._files import Workspace, is_file_name_safe
from ._solve import FAST_FREQUENCY, authored_frequency, report, solve
from ._store import PROFILE, SCENARIO, Slot, Store
from ._view import profile as _profile_view, scenario as _scenario_view

# Implementation
API_PREFIX = "/api/"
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

    _route(app, "/api/capabilities", _capabilities)
    _route(app, "/api/files", _files)
    _route(app, "/api/scenario", _scenario_get)
    _route(app, "/api/scenario/new", _scenario_new, "POST")
    _route(app, "/api/scenario/load", _scenario_load, "POST")
    _route(app, "/api/scenario/save", _scenario_save, "POST")
    _route(app, "/api/scenario/keyframes", _scenario_keyframes, "PUT")
    _route(app, "/api/scenario/settings", _scenario_settings, "PUT")
    _route(app, "/api/scenario/solve", _scenario_solve)
    _route(app, "/api/scenario/report", _scenario_report)
    _route(app, "/api/profile", _profile_get)
    _route(app, "/api/profile", _profile_put, "PUT")
    _route(app, "/api/profile/new", _profile_new, "POST")
    _route(app, "/api/profile/load", _profile_load, "POST")
    _route(app, "/api/profile/save", _profile_save, "POST")
    _route(app, "/api/<path:rest>", _unknown_endpoint)
    _route(app, "/", _client)
    _route(app, "/<path:rest>", _client)

    app.register_error_handler(ValidationError, _malformed)
    app.register_error_handler(_Refused, lambda refused: refused.response)
    app.register_error_handler(HTTPException, _http_error)
    app.register_error_handler(Exception, _internal_error)

    if dev:
        _cors.install(app, prefix = API_PREFIX)

    app.wsgi_app = _no_html_guard(app.wsgi_app, app.logger)
    return app


def _route(app: Flask, rule: str, view, method: str = "GET") -> None:
    """One method per rule, and never an automatic OPTIONS answer (see module
    docstring)."""
    app.add_url_rule(rule, view_func = view, methods = [method],
                     provide_automatic_options = False)


# ── Endpoints ─────────────────────────────────────────────────────────────────

def _capabilities():
    """
    studio §4.3. FLAT: describe_all()'s keys at the top level, plus two the server
    supplies (ruling).

    `channels` is null until Capabilities.channels() exists (studio §5 item 9).
    setdefault, not assignment: when channels() lands inside describe_all(), this
    line stops doing anything and the response keeps its shape.

    `studio_version` is null until version stamping is settled (studio §16.6).
    It is the one field the server adds on its own account (studio §4.3).
    """
    body = Capabilities.describe_all()
    body.setdefault("channels", None)
    body["studio_version"] = None
    return jsonify(body)


# ── Documents ─────────────────────────────────────────────────────────────────

def _store() -> Store:
    return current_app.extensions["studio"]


def _body(model: type[BaseModel]):
    """The request body as `model`. An absent or non-JSON body counts as {}, so
    a model whose fields all have defaults accepts an empty POST."""
    return model.model_validate(request.get_json(silent = True) or {})


def _file_form(slot: Slot) -> dict | None:
    """The open document as emendo writes it: what editing, solving and saving
    work on."""
    if slot.document is None:
        return None
    return slot.kind.serializer.to_dict(slot.document)


def _view(slot: Slot) -> dict | None:
    """The open document as the API shows it: every optional key present, null
    when unset (ruling; see _view.py)."""
    data = _file_form(slot)
    if data is None:
        return None
    return (_scenario_view if slot.kind is SCENARIO else _profile_view)(data)


def _files():
    store = _store()
    return jsonify(scenarios = store.workspace.names(SCENARIO.folder),
                   profiles = store.workspace.names(PROFILE.folder))


class _Refused(Exception):
    """Abandon a request with an error response. Raised before anything is
    committed, so a refused request leaves the store exactly as it was."""

    def __init__(self, response):
        super().__init__()
        self.response = response


def _render() -> RenderQuery:
    """The ?render= query, checked for structure. Parsed before the lock;
    resolved to a frequency under it, since authored reads the open profile."""
    return RenderQuery.model_validate(request.args.to_dict())


def _resolve(store: Store, query: RenderQuery) -> tuple[str, float, list[str]]:
    """(mode, frequency, warnings). Call with the store's lock held."""
    if query.render == "custom":
        return query.render, query.freq, []
    if query.render == "fast":
        return query.render, FAST_FREQUENCY, []
    profile = store.slots[PROFILE.name].document
    if profile is None:
        raise _Refused(error_response(
            ErrorCode.NO_DOCUMENT,
            detail = "render=authored needs an open profile"))
    frequency, warnings = authored_frequency(profile.config.sampling.frequency)
    return query.render, frequency, warnings


def _solved(store: Store, query: RenderQuery, scenario, generator) -> dict:
    render, frequency, warnings = _resolve(store, query)
    return solve(generator, render, frequency, warnings, scenario.limits)


def _require_open(slot: Slot) -> None:
    if slot.document is None:
        raise _Refused(error_response(ErrorCode.NO_DOCUMENT))


def _refuse_unsaved(slot: Slot, discard: bool) -> None:
    """new and load never drop unsaved work silently (ruling)."""
    if slot.document is not None and slot.unsaved and not discard:
        raise _Refused(error_response(ErrorCode.UNSAVED_CHANGES))


def _build_scenario(data: dict, source: str):
    """
    emendo is the validator: from_dict checks the document, and building the
    Generator checks that it can actually be solved. Either failing is a 422
    with emendo's own message.
    """
    try:
        scenario = SCENARIO.serializer.from_dict(data, source = source)
        return scenario, Generator(scenario.config)
    except EmendoError as error:
        raise _Refused(error_response(ErrorCode.INVALID_DOCUMENT,
                                      detail = str(error))) from error


def _scenario_get():
    store = _store()
    with store.lock:
        slot = store.slots[SCENARIO.name]
        return jsonify(document = _view(slot), unsaved = slot.unsaved)


def _scenario_new():
    body = _body(NewIn)
    query = _render()
    store = _store()
    with store.lock:
        slot = store.slots[SCENARIO.name]
        _refuse_unsaved(slot, body.discard)
        scenario, generator = _build_scenario(_templates.scenario(), "<new>")
        solved = _solved(store, query, scenario, generator)
        slot.document, slot.path, slot.unsaved = scenario, None, True
        return jsonify(document = _view(slot), solve = solved)


def _scenario_load():
    body = _body(LoadIn)
    query = _render()
    store = _store()
    with store.lock:
        slot = store.slots[SCENARIO.name]
        path = store.workspace.path(SCENARIO.folder, body.name)
        if not path.is_file():
            return error_response(ErrorCode.UNKNOWN_DOCUMENT, detail = body.name)
        try:
            data = store.workspace.read(path)
        except ValueError as error:                   # JSONDecodeError and kin
            return error_response(ErrorCode.INVALID_DOCUMENT,
                                  detail = f"{path.name}: not JSON — {error}")
        _refuse_unsaved(slot, body.discard)
        scenario, generator = _build_scenario(
            data, f"{SCENARIO.folder}/{path.name}")
        solved = _solved(store, query, scenario, generator)
        slot.document, slot.path, slot.unsaved = scenario, path, False
        return jsonify(document = _file_form(slot), solve = solved)


def _edit_scenario(change) -> object:
    """
    Apply `change` to the open scenario's file form and rebuild it through
    emendo (ruling: the server holds no editing logic). Commits only if emendo
    accepts the result AND it solves; otherwise the open scenario is untouched.
    """
    query = _render()
    store = _store()
    with store.lock:
        slot = store.slots[SCENARIO.name]
        _require_open(slot)
        data = _view(slot)
        change(data)
        scenario, generator = _build_scenario(data, "<edit>")
        solved = _solved(store, query, scenario, generator)
        slot.document, slot.unsaved = scenario, True
        return jsonify(solve = solved, unsaved = True)


def _scenario_keyframes():
    body = _body(KeyframesIn)

    def change(data: dict) -> None:
        authored = data["config"]["authored"]
        for name in ("position", "attitude"):
            authored[name] = getattr(body, name).model_dump(mode = "json")

    return _edit_scenario(change)


def _scenario_settings():
    body = _body(SettingsIn)

    def change(data: dict) -> None:
        for key in ("name", "description", "version", "derived_from"):
            data[key] = getattr(body, key)
        config = data["config"]
        config["authored"]["anchor"] = list(body.anchor)
        config["authored"]["date"] = body.date
        for key in ("kinematic", "attitude", "magnetic", "spline_order"):
            config[key] = getattr(body, key)
        config["endpoint_conditions"] = body.endpoint_conditions.model_dump()
        # null means "no limit": the file omits it rather than writing null.
        data["limits"] = {key: value for key, value
                          in body.limits.model_dump().items()
                          if value is not None}

    return _edit_scenario(change)


def _scenario_solve():
    """The open scenario at another resolution. Changes nothing."""
    query = _render()
    store = _store()
    with store.lock:
        slot = store.slots[SCENARIO.name]
        _require_open(slot)
        scenario, generator = _build_scenario(_file_form(slot), "<open>")
        return jsonify(_solved(store, query, scenario, generator))


def _scenario_report():
    """
    emendo's exact constraint report for the open scenario: violation
    intervals and peaks, plus sample counts on this render's grid. The tier is
    `live` for fast and custom, `authoritative` for authored (ruling).
    """
    query = _render()
    store = _store()
    with store.lock:
        slot = store.slots[SCENARIO.name]
        _require_open(slot)
        scenario, generator = _build_scenario(_file_form(slot), "<open>")
        render, frequency, _ = _resolve(store, query)
        return jsonify(report(generator, scenario.limits, render, frequency))


# ── Profiles ──────────────────────────────────────────────────────────────────

def _build_profile(data: dict, source: str):
    """emendo is the validator; a rejection is a 422 with its own message."""
    try:
        return PROFILE.serializer.from_dict(data, source = source)
    except EmendoError as error:
        raise _Refused(error_response(ErrorCode.INVALID_DOCUMENT,
                                      detail = str(error))) from error


def _profile_data(body: ProfileIn) -> dict:
    """
    The DTO as emendo's file form.

    Unset optionals (absent or null) are dropped, as emendo's own files omit
    them. Each noise block keeps only its kind's own fields (ruling): the editor
    sends every field so switching kinds loses nothing on screen, and this is
    where the ones the kind does not take are let go. An unknown kind is left
    untouched, for emendo to name in its 422.
    """
    data = body.model_dump(exclude_none = True)
    for sensor in ("accelerometer", "gyroscope", "magnetometer"):
        noise = data["config"][sensor]["noise"]
        try:
            fields = NoiseRegistry.required_fields(noise["kind"])
        except KeyError:            # unknown kind: emendo's 422 will name it
            continue
        data["config"][sensor]["noise"] = {
            "kind": noise["kind"],
            **{name: noise[name] for name in fields if name in noise},
        }
    return data


def _profile_get():
    store = _store()
    with store.lock:
        slot = store.slots[PROFILE.name]
        return jsonify(document = _view(slot), unsaved = slot.unsaved)


def _profile_new():
    body = _body(NewIn)
    store = _store()
    with store.lock:
        slot = store.slots[PROFILE.name]
        _refuse_unsaved(slot, body.discard)
        profile = _build_profile(_templates.profile(), "<new>")
        slot.document, slot.path, slot.unsaved = profile, None, True
        return jsonify(document = _view(slot))


def _profile_load():
    body = _body(LoadIn)
    store = _store()
    with store.lock:
        slot = store.slots[PROFILE.name]
        path = store.workspace.path(PROFILE.folder, body.name)
        if not path.is_file():
            return error_response(ErrorCode.UNKNOWN_DOCUMENT, detail = body.name)
        try:
            data = store.workspace.read(path)
        except ValueError as error:                   # JSONDecodeError and kin
            return error_response(ErrorCode.INVALID_DOCUMENT,
                                  detail = f"{path.name}: not JSON — {error}")
        _refuse_unsaved(slot, body.discard)
        profile = _build_profile(data, f"{PROFILE.folder}/{path.name}")
        slot.document, slot.path, slot.unsaved = profile, path, False
        return jsonify(document = _view(slot))


def _profile_put():
    """Replace the open profile with the body (ruling: whole-document PUT)."""
    body = _body(ProfileIn)
    store = _store()
    with store.lock:
        slot = store.slots[PROFILE.name]
        _require_open(slot)
        profile = _build_profile(_profile_data(body), "<edit>")
        slot.document, slot.unsaved = profile, True
        return jsonify(unsaved = True)


def _profile_save():
    body = _body(SaveIn)
    store = _store()
    with store.lock:
        return _save(store, store.slots[PROFILE.name], body.overwrite)


def _scenario_save():
    body = _body(SaveIn)
    store = _store()
    with store.lock:
        return _save(store, store.slots[SCENARIO.name], body.overwrite)


def _save(store: Store, slot: Slot, overwrite: bool):
    """
    Write the open document to <folder>/<name>.json (ruling: the file name is
    the `name` field). Writing over a DIFFERENT file than the one this document
    came from needs `overwrite`; saving back to its own file never does.
    """
    if slot.document is None:
        return error_response(ErrorCode.NO_DOCUMENT)
    name = slot.document.name
    if not is_file_name_safe(name):
        return error_response(
            ErrorCode.INVALID_DOCUMENT,
            detail = f"name {name!r} cannot be a file name: use letters, "
                     f"digits, '_' and '-' only")
    target = store.workspace.path(slot.kind.folder, name)
    if target.exists() and target != slot.path and not overwrite:
        return error_response(ErrorCode.FILE_EXISTS,
                              detail = f"{slot.kind.folder}/{target.name}")
    store.workspace.write(target, _file_form(slot))
    slot.path, slot.unsaved = target, False
    return jsonify(name = name, unsaved = False)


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

    A wrong method under /api/ is the teapot (ruling). Anything else is bare,
    keeping the protocol headers werkzeug attached (Allow on a 405) and
    dropping its text/html label. This includes Flask's InternalServerError,
    which is what arrives here when _internal_error itself raises.

    A future endpoint that wants a JSON body for one of these (a 400
    malformed_request, say) maps its own error; this handler only guarantees
    that nothing falls through as HTML.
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