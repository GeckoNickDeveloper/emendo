"""
tests/test_studio_workspace.py

The workspace and the store: names, summaries, safe paths, delete, and the
active-document bookkeeping the v2 endpoints are built on.

No Flask and no HTTP: this is the layer below them, and it stays in the unit
suite.
"""

import json

import pytest

from emendo.studio._files import (
    SUMMARY_FIELDS, Workspace, is_file_name_safe,
)
from emendo.studio._store import KINDS, PROFILE, SCENARIO, Slot, Store


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    return Workspace(root)


def _write(workspace, kind, name, payload, *, raw = None):
    folder = workspace.folder(kind)
    folder.mkdir(parents = True, exist_ok = True)
    text = raw if raw is not None else json.dumps(payload)
    (folder / f"{name}.json").write_text(text, encoding = "utf-8")


def _document(name, **extra):
    return {"schema_version": 1, "name": name, "description": "a walk",
            "version": "1.0", **extra}


# ─── Names ─────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", ["walk", "a-walk", "B_2", "0"])
def test_safe_names_are_accepted(name):
    assert is_file_name_safe(name)


@pytest.mark.parametrize("name", ["", "..", "../secret", "a/b", "a\\b",
                                  "with space", "x.json", "é"])
def test_unsafe_names_are_refused(name):
    assert not is_file_name_safe(name)


def test_path_refuses_an_unsafe_name_rather_than_joining_it(workspace):
    with pytest.raises(ValueError):
        workspace.path(SCENARIO.folder, "../secret")


def test_path_is_the_name_plus_json_inside_the_kind_folder(workspace):
    path = workspace.path(PROFILE.folder, "mems")
    assert path == workspace.root / "profiles" / "mems.json"


# ─── Listing ───────────────────────────────────────────────────────────────────

def test_a_missing_folder_lists_nothing(workspace):
    assert workspace.names(SCENARIO.folder) == []
    assert workspace.summaries(SCENARIO.folder) == []


def test_names_are_sorted_and_only_safe_json_stems(workspace):
    _write(workspace, SCENARIO.folder, "b_flight", _document("b_flight"))
    _write(workspace, SCENARIO.folder, "a-walk", _document("a-walk"))
    (workspace.folder(SCENARIO.folder) / "notes.txt").write_text("x")
    (workspace.folder(SCENARIO.folder) / "has space.json").write_text("{}")
    assert workspace.names(SCENARIO.folder) == ["a-walk", "b_flight"]


def test_a_summary_is_the_stem_plus_the_chooser_fields(workspace):
    _write(workspace, SCENARIO.folder, "walk", _document("walk"))
    assert workspace.summaries(SCENARIO.folder) == [
        {"name": "walk", "description": "a walk", "version": "1.0",
         "schema_version": 1}]


def test_a_summary_carries_no_other_key(workspace):
    _write(workspace, SCENARIO.folder, "walk",
           _document("walk", config = {"big": [1, 2, 3]}, limits = {}))
    assert set(workspace.summaries(SCENARIO.folder)[0]) == \
        {"name", *SUMMARY_FIELDS}


def test_the_summary_name_is_the_file_stem_not_the_document_name(workspace):
    """Every endpoint addresses a file by its stem; a hand-edited file can
    disagree with itself, and the list must still point at the right file."""
    _write(workspace, SCENARIO.folder, "on-disk", _document("in-document"))
    assert workspace.summaries(SCENARIO.folder)[0]["name"] == "on-disk"


def test_a_file_that_is_not_json_still_lists_with_null_fields(workspace):
    """Invisible-until-fixed would leave a broken file undeletable."""
    _write(workspace, SCENARIO.folder, "garbage", None, raw = "{not json")
    assert workspace.summaries(SCENARIO.folder) == [
        {"name": "garbage", "description": None, "version": None,
         "schema_version": None}]


def test_a_json_file_that_is_not_an_object_lists_with_null_fields(workspace):
    _write(workspace, SCENARIO.folder, "listy", [1, 2, 3])
    assert workspace.summaries(SCENARIO.folder)[0]["version"] is None


def test_missing_fields_are_null_not_absent(workspace):
    _write(workspace, PROFILE.folder, "bare", {"name": "bare"})
    assert workspace.summaries(PROFILE.folder) == [
        {"name": "bare", "description": None, "version": None,
         "schema_version": None}]


def test_summaries_follow_the_name_order(workspace):
    for name in ("c", "a", "b"):
        _write(workspace, SCENARIO.folder, name, _document(name))
    assert [item["name"] for item in workspace.summaries(SCENARIO.folder)] == \
        ["a", "b", "c"]


def test_the_two_kinds_have_separate_folders(workspace):
    _write(workspace, SCENARIO.folder, "walk", _document("walk"))
    assert workspace.names(SCENARIO.folder) == ["walk"]
    assert workspace.names(PROFILE.folder) == []


# ─── Reading, writing, deleting ────────────────────────────────────────────────

def test_write_then_read_round_trips(workspace):
    path = workspace.path(SCENARIO.folder, "walk")
    workspace.write(path, _document("walk"))
    assert workspace.read(path) == _document("walk")


def test_write_creates_the_folder_and_leaves_no_temporaries(workspace):
    workspace.write(workspace.path(SCENARIO.folder, "walk"), _document("walk"))
    assert [p.name for p in workspace.folder(SCENARIO.folder).iterdir()] == \
        ["walk.json"]


def test_delete_removes_the_file(workspace):
    _write(workspace, SCENARIO.folder, "walk", _document("walk"))
    workspace.delete(workspace.path(SCENARIO.folder, "walk"))
    assert workspace.names(SCENARIO.folder) == []


def test_delete_of_a_missing_file_raises(workspace):
    """The endpoint answers 404 before calling this; the failure stays loud."""
    with pytest.raises(FileNotFoundError):
        workspace.delete(workspace.path(SCENARIO.folder, "nope"))


# ─── The store ─────────────────────────────────────────────────────────────────

def test_nothing_is_active_at_start(workspace):
    store = Store(workspace)
    for kind in KINDS:
        slot = store.slot(kind)
        assert not slot.is_active
        assert slot.document is None and slot.path is None
        assert slot.unsaved is False


def test_the_kinds_are_the_registry():
    assert KINDS == (SCENARIO, PROFILE)
    assert {kind.name for kind in KINDS} == {"scenario", "profile"}
    assert {kind.folder for kind in KINDS} == {"scenarios", "profiles"}


def test_each_kind_has_its_own_slot(workspace):
    store = Store(workspace)
    assert store.slot(SCENARIO) is not store.slot(PROFILE)
    assert store.slot(SCENARIO).kind is SCENARIO


def test_two_stores_never_share_a_slot(workspace):
    """Two apps — two tests — must not see each other's active documents."""
    assert Store(workspace).slot(SCENARIO) is not Store(workspace).slot(SCENARIO)


def test_activate_moves_all_three_fields(workspace):
    slot = Slot(kind = SCENARIO)
    path = workspace.path(SCENARIO.folder, "walk")
    slot.activate("document", path, False)
    assert (slot.document, slot.path, slot.unsaved) == ("document", path, False)
    assert slot.is_active


def test_replace_marks_unsaved_and_keeps_the_file(workspace):
    slot = Slot(kind = SCENARIO)
    path = workspace.path(SCENARIO.folder, "walk")
    slot.activate("loaded", path, False)
    slot.replace("edited")
    assert slot.document == "edited"
    assert slot.path == path
    assert slot.unsaved is True


def test_a_new_document_owns_no_file(workspace):
    slot = Slot(kind = SCENARIO)
    slot.activate("document", None, True)
    assert not slot.owns(workspace.path(SCENARIO.folder, "untitled"))


def test_owns_is_true_only_for_its_own_file(workspace):
    slot = Slot(kind = SCENARIO)
    slot.activate("document", workspace.path(SCENARIO.folder, "walk"), False)
    assert slot.owns(workspace.path(SCENARIO.folder, "walk"))
    assert not slot.owns(workspace.path(SCENARIO.folder, "flight"))


def test_an_empty_slot_owns_nothing(workspace):
    assert not Slot(kind = SCENARIO).owns(workspace.path(SCENARIO.folder, "walk"))


def test_owner_finds_the_slot_holding_a_file(workspace):
    store = Store(workspace)
    path = workspace.path(PROFILE.folder, "mems")
    store.slot(PROFILE).activate("document", path, False)
    assert store.owner(path) is store.slot(PROFILE)


def test_owner_is_none_when_no_active_document_holds_the_file(workspace):
    store = Store(workspace)
    store.slot(SCENARIO).activate("document",
                                  workspace.path(SCENARIO.folder, "walk"), False)
    assert store.owner(workspace.path(SCENARIO.folder, "flight")) is None
    assert store.owner(workspace.path(PROFILE.folder, "walk")) is None