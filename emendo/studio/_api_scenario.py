"""
The scenario's own endpoints (api v2 §6).

    PUT  /api/scenario/active/timelines    ?render   -> {trajectory, unsaved}
    PUT  /api/scenario/active/generators   ?render   -> {trajectory, unsaved}
    PUT  /api/scenario/active/rest         ?render   -> {trajectory, unsaved}
    PUT  /api/scenario/active/limits                 -> {limits, unsaved}
    PUT  /api/scenario/active/location               -> {location, field, unsaved}
    PUT  /api/scenario/active/dipoles                -> {dipoles, unsaved}
    PUT  /api/scenario/active/metadata               -> {metadata, unsaved}
    GET  /api/scenario/active/trajectory   ?render   -> {trajectory}
    GET  /api/scenario/active/field                  -> {field}
    GET  /api/scenario/active/field/lines  ?reach&lines&sections -> {lines}
    GET  /api/scenario/active/report       ?render   -> Report

ONE ENDPOINT PER KIND OF CHANGE. A drag frame sends one timeline edit and gets
the trajectory back in the same round trip, so the active copy always matches
what is drawn.

THE SERVER HOLDS NO EDITING LOGIC. An edit is written into the active
document's view, and the whole result is handed back to emendo, which decides
whether it is a document at all. Nothing is committed until it does, so a
refused edit leaves the working copy exactly as it was (api v2 §1).

ONLY timelines AND generators CHANGE THE TRAJECTORY, so only they return one
(api v2 §6). The other three return their own section, as stored and
null-filled, so the client re-syncs without re-reading the document — and they
are rebuilt through emendo alone (ruling): neither limits nor an anchor nor a
name can make a scenario unsolvable, and building a Generator for them would
solve the trajectory twice for nothing.

A NO-OP EDIT DOES NOT MARK THE DOCUMENT UNSAVED (ruling; divergence D-c,
pending a number). v2 §6 writes `unsaved: true` into every edit response; here
the response carries the flag's actual value, and an edit whose result is
byte-identical to what was already stored leaves it alone.

THE TRAJECTORY IS THE GENERATOR'S OUTPUT (api v2 §8.2) — what the author shaped,
in the world frame — not sensor ground truth. Its quaternion is BODY -> WORLD,
the inverse of emendo's convention; the direction is in the key's name.
"""

# Imports
from flask import Flask, jsonify, request

from ..sensors.generators import trace_field_lines
from . import _api as api
from . import _dto as dto
from ._errors import ErrorCode
from ._solve import FAST_FREQUENCY, authored_frequency, field, report, solve
from ._store import PROFILE, SCENARIO

# Implementation
METADATA_KEYS = ("name", "description", "version", "derived_from")


def register(app: Flask) -> None:
    api.route(app, "/api/scenario/active/timelines", _timelines, "PUT")
    api.route(app, "/api/scenario/active/generators", _generators, "PUT")
    api.route(app, "/api/scenario/active/rest", _rest, "PUT")
    api.route(app, "/api/scenario/active/limits", _limits, "PUT")
    api.route(app, "/api/scenario/active/location", _location, "PUT")
    api.route(app, "/api/scenario/active/field", _field, "GET")
    api.route(app, "/api/scenario/active/field/lines", _field_lines, "GET")
    api.route(app, "/api/scenario/active/dipoles", _dipoles, "PUT")
    api.route(app, "/api/scenario/active/metadata", _metadata, "PUT")
    api.route(app, "/api/scenario/active/trajectory", _trajectory)
    api.route(app, "/api/scenario/active/report", _report)


# ── The render query ──────────────────────────────────────────────────────────

def render_query(model = dto.Render) -> dto.Render:
    """The ?render= query (dto.Drawing where a trajectory comes back),
    checked for structure. Parsed before the lock;
    resolved to a frequency under it, since authored reads the active
    profile."""
    return model.model_validate(request.args.to_dict())


def resolve(store, query: dto.Render) -> tuple[str, float, list[str]]:
    """(mode, frequency, warnings). Call with the store's lock held."""
    if query.render == "custom":
        return query.render, query.freq, []
    if query.render == "fast":
        return query.render, FAST_FREQUENCY, []
    profile = store.slot(PROFILE).document
    if profile is None:
        raise api.refuse(ErrorCode.NO_DOCUMENT,
                         "render=authored needs an active profile")
    frequency, warnings = authored_frequency(profile.config.sampling.frequency)
    return query.render, frequency, warnings


def _solved(store, query: dto.Drawing, scenario, generator) -> dict:
    render, frequency, warnings = resolve(store, query)
    return solve(generator, render, frequency, warnings, scenario.limits,
                 t_from = query.t_from, t_to = query.t_to,
                 max_samples = query.max_samples)


# ── Editing ───────────────────────────────────────────────────────────────────

def _commit(change, *, solves: bool):
    """
    Apply `change` to the active scenario and hand the result to emendo.

    Returns (the trajectory or None, the view of what is now stored, unsaved).
    Commits only if emendo accepts the result — and, when a trajectory is asked
    for, only if it solves.
    """
    query = render_query(dto.Drawing) if solves else None
    if not solves:
        api.no_query()
    store = api.store()
    with store.lock:
        slot = store.slot(SCENARIO)
        api.require_active(slot)
        before = api.file_form(slot)
        data = api.view(slot)
        change(data)

        if solves:
            scenario, generator = api.scenario_and_generator(data, "<edit>")
            solved = _solved(store, query, scenario, generator)
        else:
            scenario, solved = api.scenario_document(data, "<edit>"), None

        if SCENARIO.serializer.to_dict(scenario) != before:
            slot.replace(scenario)
        return solved, api.view(slot), slot.unsaved


def _timelines():
    """The keyframes, committed and drawn in one round trip. The body REPLACES
    every keyframe of every timeline (api §6.1); a null hard_iron removes it."""
    body = api.body(dto.Timelines)

    def change(data: dict) -> None:
        authored = data["config"]["authored"]
        for name in ("position", "attitude", "hard_iron"):
            timeline = getattr(body, name)
            authored[name] = (None if timeline is None
                              else timeline.model_dump(mode = "json"))

    solved, _, unsaved = _commit(change, solves = True)
    return jsonify(trajectory = solved, unsaved = unsaved)

def _rest():
    """The rests before and after the motion (C5). They change the duration
    and the trajectory, so the trajectory comes back. Both zero removes them;
    a rest with generators that do not stop at their ends is emendo's 422."""
    body = api.body(dto.Rest)

    def change(data: dict) -> None:
        rest = body.model_dump()
        data["config"]["authored"]["rest"] = \
            rest if rest["before"] or rest["after"] else None

    solved, _, unsaved = _commit(change, solves = True)
    return jsonify(trajectory = solved, unsaved = unsaved)

def _generators():
    """How the keyframes become a trajectory. `attitude` here is the GENERATOR,
    not the timeline (api v2 §7.1)."""
    body = api.body(dto.Generators)

    def change(data: dict) -> None:
        config = data["config"]
        for key in ("kinematic", "attitude", "magnetic", "spline_order"):
            config[key] = getattr(body, key)
        config["endpoint_conditions"] = body.endpoint_conditions.model_dump()

    solved, _, unsaved = _commit(change, solves = True)
    return jsonify(trajectory = solved, unsaved = unsaved)


def _limits():
    """Thresholds and the zone. Changes flags and the report, not the
    trajectory, so the client re-requests those if it shows them."""
    body = api.body(dto.Limits)

    def change(data: dict) -> None:
        # null means "no limit": the file omits it rather than writing null.
        data["limits"] = {key: value for key, value
                          in body.model_dump().items() if value is not None}

    _, view, unsaved = _commit(change, solves = False)
    return jsonify(limits = view["limits"], unsaved = unsaved)


def _location():
    """Where and when. Changes gravity and the magnetic field, which show in an
    `authored` trajectory; the anchor field's elements come back at once (C13)."""
    body = api.body(dto.Location)

    def change(data: dict) -> None:
        authored = data["config"]["authored"]
        authored["anchor"] = list(body.anchor)
        authored["date"] = body.date

    _, view, unsaved = _commit(change, solves = False)
    authored = view["config"]["authored"]
    return jsonify(location = {"anchor": authored["anchor"],
                               "date": authored["date"]},
                   field = _active_field(), unsaved = unsaved)


def _active_field() -> dict:
    """The active scenario's anchor-field elements, under the lock."""
    store = api.store()
    with store.lock:
        slot = store.slot(SCENARIO)
        api.require_active(slot)
        _, generator = api.scenario_and_generator(api.file_form(slot),
                                                  "<active>")
        return field(generator)


def _field():
    """The anchor field's strength, declination, dip and WMM zones (C13), for
    a client that shows them without editing the location. Changes nothing."""
    api.no_query()
    return jsonify(field = _active_field())


def _field_lines():
    """
    The enabled dipoles' field lines, for drawing (v1.2.0). Read-only: no hash
    change, not queued. Uses the active document as stored, so the lines
    follow PUT dipoles. Traced outside the lock: the stored scenario is
    immutable, and a trace can take a second or more.
    """
    query = dto.FieldLines.model_validate(request.args.to_dict())
    store = api.store()
    with store.lock:
        slot = store.slot(SCENARIO)
        api.require_active(slot)
        dipoles = slot.document.config.authored.dipoles
    traced = trace_field_lines(dipoles, reach = query.reach,
                               lines = query.lines, sections = query.sections)
    return jsonify(lines = [{"dipole": line.dipole,
                             "ends": list(line.ends),
                             "points": line.points.tolist(),
                             "strength": line.strength.tolist()}
                            for line in traced])

def _dipoles():
    """The world's magnetic disturbances. Like the location, they change only
    the field of an `authored` trajectory, so no trajectory comes back."""
    body = api.body(dto.Dipoles)

    def change(data: dict) -> None:
        data["config"]["authored"]["dipoles"] = [
            dipole.model_dump(mode = "json") for dipole in body.dipoles
        ] or None

    _, view, unsaved = _commit(change, solves = False)
    return jsonify(dipoles = view["config"]["authored"]["dipoles"],
                   unsaved = unsaved)

def _metadata():
    """The document's own name and provenance. `name` is the file name it will
    be saved under, so the file-name rule decides it (400)."""
    body = api.body(dto.Metadata)

    def change(data: dict) -> None:
        for key in METADATA_KEYS:
            data[key] = getattr(body, key)

    _, view, unsaved = _commit(change, solves = False)
    return jsonify(metadata = {key: view[key] for key in METADATA_KEYS},
                   unsaved = unsaved)


# ── Reading ───────────────────────────────────────────────────────────────────

def _trajectory():
    """The active scenario at a given resolution. Changes nothing."""
    query = render_query(dto.Drawing)
    store = api.store()
    with store.lock:
        slot = store.slot(SCENARIO)
        api.require_active(slot)
        scenario, generator = api.scenario_and_generator(api.file_form(slot),
                                                         "<active>")
        return jsonify(trajectory = _solved(store, query, scenario, generator))


def _report():
    """
    emendo's exact constraint report for the active scenario: violation
    intervals and peaks, plus sample counts on this render's grid. The tier is
    `live` for fast and custom, `authoritative` for authored (api v2 §9).
    """
    query = render_query()
    store = api.store()
    with store.lock:
        slot = store.slot(SCENARIO)
        api.require_active(slot)
        scenario, generator = api.scenario_and_generator(api.file_form(slot),
                                                         "<active>")
        render, frequency, _ = resolve(store, query)
        return jsonify(report(generator, scenario.limits, render, frequency))