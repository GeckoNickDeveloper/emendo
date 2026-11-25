"""
The shared per-kind endpoints (api v2 §4).

    GET     /api/<kind>                      the workspace's documents
    GET     /api/<kind>/template             a blank document
    GET     /api/<kind>/files/<name>         a preview of a saved file
    DELETE  /api/<kind>/files/<name>         remove a saved file
    POST    /api/<kind>/files/<name>/load    make it the active working copy
    GET     /api/<kind>/active               the active working copy
    POST    /api/<kind>/active/new           the template, as the working copy
    POST    /api/<kind>/active/save          write it to <folder>/<name>.json

ONE SET, GENERATED TWICE. Every rule here is identical for scenarios and
profiles but for the word in the path, so `register` binds them from the Kind
rather than two copies being written and drifting. What genuinely differs is in
_api.Handling.

`files/` KEEPS NAMES APART FROM WORDS (api v2 §4). Document names live under
files/, so `template` and `active` can never be mistaken for one, whatever a
document is called.

A NAME IN THE URL is checked by the file-name rule before any path is joined
from it (_api.checked_name), so no request reaches the disk with a name that
could leave the workspace.

DELETING THE ACTIVE DOCUMENT'S FILE IS REFUSED, 403 (divergence D-a, pending a
number). v2 §2 keeps the working copy and marks it unsaved instead; the ruling
is to forbid it for now, and freeing the file may come later.

THE LISTING IS SUMMARIES, not bare names (divergence D-b, pending a number):
`{name, description, version, schema_version}` per file, read raw so a file
emendo would reject still appears and can be deleted.
"""

# Imports
from flask import Flask, jsonify

from . import _api as api
from . import _dto as dto
from ._errors import ErrorCode, error_response
from ._files import is_file_name_safe
from ._store import Kind

# Implementation

# ── The workspace ─────────────────────────────────────────────────────────────

def _listing(kind: Kind):
    """Every saved document of this kind. The key is the folder's name —
    `scenarios`, `profiles` — one value serving both uses (_store.Kind)."""
    api.no_query()
    return jsonify({kind.folder: api.store().workspace.summaries(kind.folder)})


def _template(kind: Kind):
    """
    A blank document. Stores nothing, activates nothing (api v2 §4).

    Built through emendo and written back out, like a preview, so it is exactly
    what `new` would activate — a scenario's `authored_hash` is emendo's to
    compute, and a template without it would be a different shape from every
    other document the client sees.
    """
    api.no_query()
    document = api.build(kind, api.handling(kind).template(), "<template>")
    return jsonify(document = api.shown(kind, document))


def _preview(kind: Kind, name: str):
    """
    A saved file, shown exactly as loading it would show it (ruling): read,
    built through emendo, written back out and null-filled. Activates nothing.
    """
    api.no_query()
    api.checked_name(name)
    store = api.store()
    path = store.workspace.path(kind.folder, name)
    document = api.read_file(kind, path)
    return jsonify(document = api.shown(kind, document))


def _delete(kind: Kind, name: str):
    """Remove a saved file. The active document's own file is refused (403,
    divergence D-a)."""
    api.no_query()
    api.checked_name(name)
    store = api.store()
    path = store.workspace.path(kind.folder, name)
    with store.lock:
        if not path.is_file():
            return error_response(ErrorCode.UNKNOWN_DOCUMENT, detail = name)
        if store.owner(path) is not None:
            return error_response(ErrorCode.DOCUMENT_ACTIVE,
                                  detail = f"{kind.folder}/{path.name}")
        store.workspace.delete(path)
        return jsonify(name = name)


# ── The active document ───────────────────────────────────────────────────────

def _load(kind: Kind, name: str):
    """The file becomes the active working copy, clean (api v2 §2).

    A missing or unreadable file is reported before unsaved work is considered:
    a 404 names the mistake, where a 409 would hide it behind a second one."""
    discard = api.body(dto.Discard).discard
    api.no_query()
    api.checked_name(name)
    store = api.store()
    path = store.workspace.path(kind.folder, name)
    with store.lock:
        slot = store.slot(kind)
        document = api.read_file(kind, path)
        api.refuse_unsaved(slot, discard)
        slot.activate(document, path, False)
        return jsonify(document = api.view(slot), file = slot.file)


def _new(kind: Kind):
    """The template becomes the active working copy, unsaved (api v2 §2)."""
    api.no_query()
    discard = api.body(dto.Discard).discard
    store = api.store()
    with store.lock:
        slot = store.slot(kind)
        api.refuse_unsaved(slot, discard)
        document = api.build(kind, api.handling(kind).template(), "<new>")
        slot.activate(document, None, True)
        return jsonify(document = api.view(slot), file = slot.file)


def _active(kind: Kind):
    """The active working copy, or null when nothing is active."""
    api.no_query()
    store = api.store()
    with store.lock:
        slot = store.slot(kind)
        return jsonify(document = api.view(slot), unsaved = slot.unsaved,
                       file = slot.file)


def _save(kind: Kind):
    """
    Write the active document to <folder>/<name>.json (api v2 §2: the file name
    is the `name` field). Writing over a DIFFERENT file than the one this
    document came from needs `overwrite`; saving back to its own file never
    does.
    """
    api.no_query()
    overwrite = api.body(dto.Overwrite).overwrite
    store = api.store()
    with store.lock:
        slot = store.slot(kind)
        api.require_active(slot)
        name = slot.document.name
        if not is_file_name_safe(name):
            return error_response(
                ErrorCode.INVALID_DOCUMENT,
                detail = api.finding(f"name {name!r} cannot be a file name: use "
                                     f"letters, digits, '_' and '-' only", "name"))
        target = store.workspace.path(kind.folder, name)
        if target.exists() and target != slot.path and not overwrite:
            return error_response(ErrorCode.FILE_EXISTS,
                                  detail = f"{kind.folder}/{target.name}")
        store.workspace.write(target, api.file_form(slot))
        slot.path, slot.unsaved = target, False
        return jsonify(name = name, file = slot.file)


# ── Registration ──────────────────────────────────────────────────────────────

RULES = (
    # name,       suffix,                method,   view
    ("listing",   "",                    "GET",    _listing),
    ("template",  "/template",           "GET",    _template),
    ("preview",   "/files/<name>",       "GET",    _preview),
    ("delete",    "/files/<name>",       "DELETE", _delete),
    ("load",      "/files/<name>/load",  "POST",   _load),
    ("active",    "/active",             "GET",    _active),
    ("new",       "/active/new",         "POST",   _new),
    ("save",      "/active/save",        "POST",   _save),
)


def register(app: Flask, kind: Kind) -> None:
    """Bind every shared endpoint for one kind. The endpoint name carries the
    kind and the method: Flask keys views by endpoint, and `/files/<name>` is
    bound twice."""
    for name, suffix, method, view in RULES:
        api.route(app, f"/api/{kind.name}{suffix}", _bound(view, kind), method,
                  endpoint = f"{kind.name}.{name}.{method}")


def _bound(view, kind: Kind):
    """`view` with its kind already supplied; path arguments still arrive from
    werkzeug by keyword."""
    def bound(**values):
        return view(kind, **values)
    bound.__name__ = f"{kind.name}_{view.__name__.lstrip('_')}"
    return bound