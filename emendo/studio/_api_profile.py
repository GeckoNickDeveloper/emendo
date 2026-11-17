"""
The profile's own endpoint (api v2 §5).

    PUT  /api/profile/active   {document}   -> {unsaved}

PROFILES ARE EDITED WHOLE IN THE CLIENT. A profile is a form, not a drawing:
there is no drag to answer in four milliseconds, and every field sits on one
screen. So the body is the whole document, exactly as the profile endpoints
return it (api v2 §7.2), and a document fetched and sent back unchanged
round-trips.

EVERY NOISE FIELD COMES IN, ONLY THE KIND'S OWN STAY. The editor offers all of
them so switching kinds loses nothing on screen; this is where the ones the
chosen kind does not take are let go, before emendo sees the block. An unknown
kind is left untouched, for emendo to name in its 422.

This module holds the studio boundary's ONE exception: NoiseRegistry, the
vocabulary of noise kinds and their fields, named from sensors.noises and
nothing else from the device stage (studio §2.1).
"""

# Imports
from flask import Flask, jsonify

from ..sensors.noises import NoiseRegistry       # the boundary's one exception
from . import _api as api
from . import _dto as dto
from ._store import PROFILE

# Implementation
SENSORS = ("accelerometer", "gyroscope", "magnetometer")


def register(app: Flask) -> None:
    api.route(app, "/api/profile/active", _put, "PUT")


def file_form(body: dto.Profile) -> dict:
    """
    The DTO as emendo's file form.

    Unset optionals (absent or null) are dropped, as emendo's own files omit
    them, and each noise block keeps only its kind's own fields.
    """
    data = body.model_dump(exclude_none = True)
    for sensor in SENSORS:
        block = data["config"][sensor]
        if "noise" in block:
            block["noise"] = _own_fields(block["noise"])
        if "noises" in block:
            block["noises"] = [_own_fields(noise) for noise in block["noises"]]
    return data


def _own_fields(noise: dict) -> dict:
    """One noise block with only its kind's own fields. An unknown kind is
    left as it is, for emendo's 422 to name."""
    try:
        fields = NoiseRegistry.required_fields(noise["kind"])
    except KeyError:
        return noise
    return {"kind": noise["kind"],
            **{name: noise[name] for name in fields if name in noise}}


def _put():
    """Replace the active profile with the body. A no-op edit leaves `unsaved`
    as it was (ruling; divergence D-c)."""
    api.no_query()
    body = api.body(dto.Profile)
    store = api.store()
    with store.lock:
        slot = store.slot(PROFILE)
        api.require_active(slot)
        before = api.file_form(slot)
        profile = api.build(PROFILE, file_form(body), "<edit>")
        if PROFILE.serializer.to_dict(profile) != before:
            slot.replace(profile)
        return jsonify(unsaved = slot.unsaved)