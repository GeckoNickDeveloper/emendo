"""
Request plumbing shared by the v2 endpoints.

WHAT LIVES HERE: the things every endpoint does — reach the store, parse a body,
check a name from the URL, ask emendo to accept a document, turn a refusal into
a response. The endpoints themselves are in _api_documents (the shared per-kind
set, api v2 §4) and _api_scenario (the narrow edits, §6); _app builds the
application around them.

TWO REGISTRIES, ONE PER LAYER (§5.3). _store.Kind says what the STORAGE layer
does differently per kind: its name in a URL, its folder, its serializer.
Handling, below, says what the API layer does differently: how emendo is asked
to accept a document, what a blank one is, how one is shown. Neither value is
written twice, and neither module needs the other's dependencies — _store stays
importable without pydantic.

A REFUSAL IS AN EXCEPTION. Refused carries a finished error response and is
raised before anything is committed, so "a request that fails changes nothing"
(api v2 §1) holds without every call site threading an error back by hand.
"""

# Imports
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from flask import Flask, current_app, request
from pydantic import BaseModel

from ..errors import EmendoError
from ..sensors.generators import Generator
from . import _templates, _view
from ._errors import ErrorCode, error_response
from ._files import is_file_name_safe
from ._store import PROFILE, SCENARIO, Kind, Slot, Store

# Implementation
API_PREFIX = "/api/"


class Refused(Exception):
    """Abandon a request with an error response. Raised before anything is
    committed, so a refused request leaves the store exactly as it was."""

    def __init__(self, response):
        super().__init__()
        self.response = response


def refuse(code: str, detail = None) -> Refused:
    return Refused(error_response(code, detail = detail))

def finding(message: str, path: str | None = None) -> list:
    """A 422's detail: the {path, message} findings list a 400 carries
    (v1.2.0), so one parser serves both. `path` is dotted, as a 400's is,
    or None where nothing locates the refusal."""
    return [{"path": path, "message": message}]


def findings(error: Exception) -> list:
    """An emendo refusal as a 422's detail. Its `loc` becomes the path;
    an error emendo does not locate (yet) gives None, never a guess."""
    loc = getattr(error, "loc", None)
    path = None if loc is None else ".".join(str(part) for part in loc)
    return finding(str(error), path)

def route(app: Flask, rule: str, view, method: str = "GET",
          endpoint: str | None = None) -> None:
    """
    One method per rule, and never an automatic OPTIONS answer.

    Flask answers OPTIONS itself on any rule that allows it, and the non-API
    catch-all also matches /api/... paths, so one rule left on is enough to
    answer OPTIONS /api/capabilities with 200 [VERIFIED: probed]. HEAD stays
    automatic: HTTP defines it as GET without the body (ruling).

    `endpoint` is needed wherever one path carries two methods, or where a
    factory binds the same view for both kinds: Flask keys views by endpoint
    name, and two rules may not share one.
    """
    app.add_url_rule(rule, endpoint = endpoint, view_func = view,
                     methods = [method], provide_automatic_options = False)


# ── Per-kind handling ─────────────────────────────────────────────────────────

def scenario_and_generator(data: dict, source: str):
    """
    A scenario, plus the Generator that proves it can be solved.

    emendo is the validator: from_dict checks the document and building the
    Generator checks that it can actually be solved. Either failing is a 422
    carrying emendo's own message. The two go together — a scenario that parses
    but cannot be solved must never become the active copy.
    """
    try:
        scenario = SCENARIO.serializer.from_dict(data, source = source)
        return scenario, Generator(scenario.config)
    except EmendoError as error:
        raise refuse(ErrorCode.INVALID_DOCUMENT, findings(error)) from error


def scenario_document(data: dict, source: str):
    """
    A scenario, parsed and nothing more.

    What the edits that cannot affect solvability use — limits, location,
    metadata (ruling): rebuild in emendo, and leave the working copy alone if it
    refuses. Building a Generator for them would solve the trajectory twice for
    nothing.
    """
    try:
        return SCENARIO.serializer.from_dict(data, source = source)
    except EmendoError as error:
        raise refuse(ErrorCode.INVALID_DOCUMENT, findings(error)) from error


def _scenario(data: dict, source: str):
    return scenario_and_generator(data, source)[0]


def _profile(data: dict, source: str):
    try:
        return PROFILE.serializer.from_dict(data, source = source)
    except EmendoError as error:
        raise refuse(ErrorCode.INVALID_DOCUMENT, findings(error)) from error


@dataclass(frozen = True)
class Handling:
    """What the API layer does differently per kind."""

    build: Callable[[dict, str], object]    # dict -> document, or a 422
    template: Callable[[], dict]            # a blank document, in file form
    view: Callable[[dict], dict]            # file form -> the API's view


HANDLING = {
    SCENARIO.name: Handling(build = _scenario, template = _templates.scenario,
                            view = _view.scenario),
    PROFILE.name:  Handling(build = _profile, template = _templates.profile,
                            view = _view.profile),
}


def handling(kind: Kind) -> Handling:
    return HANDLING[kind.name]


def build(kind: Kind, data: dict, source: str):
    """`data` as a document emendo accepts, or a 422 (api v2 §1)."""
    return handling(kind).build(data, source)


# ── The store, bodies, names ──────────────────────────────────────────────────

def store() -> Store:
    return current_app.extensions["studio"]


def body(model: type[BaseModel]):
    """The request body as `model`. An absent or non-JSON body counts as {}, so
    a model whose fields all have defaults accepts an empty POST."""
    return model.model_validate(request.get_json(silent = True) or {})


def no_query() -> None:
    """For an endpoint that takes no query: an unknown key in one is a 400
    (api v2 §1), the same as in a body. Endpoints that DO take a query check it
    through dto.Render, whose extra = "forbid" does the same job."""
    if request.args:
        raise refuse(ErrorCode.MALFORMED_REQUEST,
                     [{"path": key, "message": "this endpoint takes no query"}
                      for key in sorted(request.args)])


def checked_name(name: str) -> str:
    """
    A document name taken from the URL. The file-name rule decides it, as a 400
    whose `path` is "name" (api v2 §3) — the same pattern that keeps every path
    inside the workspace.
    """
    if not is_file_name_safe(name):
        raise refuse(ErrorCode.MALFORMED_REQUEST,
                     [{"path": "name",
                       "message": "use letters, digits, '_' and '-' only"}])
    return name


# ── The active document ───────────────────────────────────────────────────────

def file_form(slot: Slot) -> dict | None:
    """The active document as emendo writes it: what editing, solving and saving
    work on."""
    if not slot.is_active:
        return None
    return slot.kind.serializer.to_dict(slot.document)


def shown(kind: Kind, document) -> dict:
    """A document as the API shows it: written out as emendo writes it, then
    null-filled. One route from document to response, so a template, a preview
    and the active copy cannot differ in shape."""
    return handling(kind).view(kind.serializer.to_dict(document))


def view(slot: Slot) -> dict | None:
    """The active document as the API shows it: every optional key present, null
    when unset (api v2 §7)."""
    if not slot.is_active:
        return None
    return shown(slot.kind, slot.document)


def require_active(slot: Slot) -> None:
    if not slot.is_active:
        raise refuse(ErrorCode.NO_DOCUMENT)


def refuse_unsaved(slot: Slot, discard: bool) -> None:
    """new and load never drop unsaved work silently (api v2 §3)."""
    if slot.is_active and slot.unsaved and not discard:
        raise refuse(ErrorCode.UNSAVED_CHANGES)


def read_file(kind: Kind, path: Path):
    """
    A saved file as a document emendo accepts: 404 if it is not there, 422 if it
    is not JSON or emendo rejects it.

    One reader for load and for preview, so a preview is exactly what loading
    would activate (ruling).
    """
    if not path.is_file():
        raise refuse(ErrorCode.UNKNOWN_DOCUMENT, path.stem)
    source = f"{kind.folder}/{path.name}"
    try:
        data = store().workspace.read(path)
    except ValueError as error:                       # JSONDecodeError and kin
        raise refuse(ErrorCode.INVALID_DOCUMENT,
                     finding(f"{source}: not JSON — {error}")) from error
    return build(kind, data, source)