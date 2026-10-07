# emendo/studio/_view.py — NEW
"""
The API's view of a document (ruling).

emendo's files OMIT an optional that is unset. The API shows EVERY key instead,
`null` when unset, so the client can display every field — including every
noise field, since the editor offers all of them whichever kind is chosen.

THE KEY LIST IS THE DTOs'. Each optional key the API shows is a field of the
model that accepts it back (LimitsIn, ProfileIn), so a document received and
sent back round-trips, and there is no second list to drift.

Nothing is validated here: a view must render even a document whose name could
not be saved, so it only adds what is missing and keeps everything else.

Only responses use the view. Editing, solving and saving work on emendo's file
form, so `save` still writes exactly what emendo writes.
"""

# Imports
import types
import typing

from pydantic import BaseModel

from ._dto import LimitsIn, ProfileIn

# Implementation
def scenario(data: dict) -> dict:
    """Every limit present, null when unset."""
    view = dict(data)
    view["limits"] = _fill(data.get("limits", {}), LimitsIn)
    return view


def profile(data: dict) -> dict:
    """Every optional and every noise field present, null when unset."""
    return _fill(data, ProfileIn)


def _fill(data: dict, model: type[BaseModel]) -> dict:
    """`data` with each field of `model` present, recursing into sub-models.
    Keys the model does not declare (authored_hash, say) are kept as they are."""
    out = {}
    for name, field in model.model_fields.items():
        value = data.get(name)
        sub = _submodel(field.annotation)
        out[name] = _fill(value, sub) if sub and isinstance(value, dict) else value
    out.update({key: value for key, value in data.items() if key not in out})
    return out


def _submodel(annotation) -> type[BaseModel] | None:
    """The BaseModel inside an annotation such as `ZoneIn | None`, if any."""
    candidates = typing.get_args(annotation) \
        if isinstance(annotation, types.UnionType) else (annotation,)
    for candidate in candidates:
        if isinstance(candidate, type) and issubclass(candidate, BaseModel):
            return candidate
    return None