"""
tests/test_studio_documents.py

The open scenario and the workspace: new, load, read, save, and the file list.

`integration`: needs the `studio` extra (Flask, pydantic).
"""

import json

import pytest

from emendo.scenarios import ScenarioSerializer
from emendo.studio import create_app
from emendo.studio import _templates

pytestmark = pytest.mark.integration


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    return root


@pytest.fixture
def client(workspace):
    return create_app(workspace = workspace).test_client()


def _write(workspace, name, document):
    folder = workspace / "scenarios"
    folder.mkdir(exist_ok = True)
    (folder / f"{name}.json").write_text(json.dumps(document), encoding = "utf-8")


def _without_nulls(value):
    """The API's view minus its null-filled keys: what emendo writes to disk."""
    if isinstance(value, dict):
        return {k: _without_nulls(v) for k, v in value.items() if v is not None}
    return value


def _scenario(name):
    document = _templates.scenario()
    document["name"] = name
    return document


# ─── The template ──────────────────────────────────────────────────────────────

def test_the_new_scenario_template_passes_emendo():
    """Everything `new` opens must be something emendo accepts."""
    scenario = ScenarioSerializer.from_dict(_templates.scenario())
    assert scenario.name == _templates.SCENARIO_NAME
    assert scenario.config.attitude == _templates.SCENARIO_ATTITUDE


# ─── Reading the state ─────────────────────────────────────────────────────────

def test_nothing_is_open_at_start(client):
    assert client.get("/api/scenario").get_json() == {"document": None,
                                                      "unsaved": False}


def test_an_empty_workspace_lists_nothing(client):
    assert client.get("/api/files").get_json() == {"scenarios": [],
                                                   "profiles": []}


def test_files_lists_only_safe_json_names(client, workspace):
    _write(workspace, "b_flight", _scenario("b_flight"))
    _write(workspace, "a-walk", _scenario("a-walk"))
    (workspace / "scenarios" / "notes.txt").write_text("x")
    (workspace / "scenarios" / "has space.json").write_text("{}")
    assert client.get("/api/files").get_json()["scenarios"] == ["a-walk", "b_flight"]


# ─── new ───────────────────────────────────────────────────────────────────────

def test_new_opens_the_template_as_unsaved(client):
    response = client.post("/api/scenario/new")
    assert response.status_code == 200
    document = response.get_json()["document"]
    assert document["name"] == _templates.SCENARIO_NAME
    assert client.get("/api/scenario").get_json()["unsaved"] is True


def test_new_refuses_to_drop_unsaved_work(client):
    client.post("/api/scenario/new")
    response = client.post("/api/scenario/new")
    assert response.status_code == 409
    assert response.get_json()["error"] == "unsaved_changes"


def test_new_with_discard_drops_unsaved_work(client):
    client.post("/api/scenario/new")
    assert client.post("/api/scenario/new", json = {"discard": True}).status_code == 200


# ─── load ──────────────────────────────────────────────────────────────────────

def test_load_opens_a_saved_document_as_clean(client, workspace):
    _write(workspace, "walk", _scenario("walk"))
    response = client.post("/api/scenario/load", json = {"name": "walk"})
    assert response.status_code == 200
    assert response.get_json()["document"]["name"] == "walk"
    assert client.get("/api/scenario").get_json()["unsaved"] is False


def test_load_of_a_missing_document_is_404(client):
    response = client.post("/api/scenario/load", json = {"name": "nope"})
    assert response.status_code == 404
    assert response.get_json()["error"] == "unknown_document"


@pytest.mark.parametrize("name", ["../secret", "a/b", "with space", "", "x.json"])
def test_load_refuses_unsafe_names_before_touching_disk(client, name):
    response = client.post("/api/scenario/load", json = {"name": name})
    assert response.status_code == 400
    assert response.get_json()["error"] == "malformed_request"


def test_a_file_emendo_rejects_is_422_and_changes_nothing(client, workspace):
    broken = _scenario("broken")
    broken["config"]["kinematic"] = "no-such-interpolant"
    _write(workspace, "broken", broken)
    client.post("/api/scenario/new")
    before = client.get("/api/scenario").get_json()

    response = client.post("/api/scenario/load",
                           json = {"name": "broken", "discard": True})
    assert response.status_code == 422
    assert response.get_json()["error"] == "invalid_document"
    assert "scenarios/broken.json" in response.get_json()["detail"]
    assert client.get("/api/scenario").get_json() == before


def test_a_file_that_is_not_json_is_422(client, workspace):
    (workspace / "scenarios").mkdir()
    (workspace / "scenarios" / "garbage.json").write_text("{not json")
    response = client.post("/api/scenario/load", json = {"name": "garbage"})
    assert response.status_code == 422


def test_load_refuses_to_drop_unsaved_work(client, workspace):
    _write(workspace, "walk", _scenario("walk"))
    client.post("/api/scenario/new")
    assert client.post("/api/scenario/load",
                       json = {"name": "walk"}).status_code == 409


# ─── save ──────────────────────────────────────────────────────────────────────

def test_save_with_nothing_open_is_409(client):
    response = client.post("/api/scenario/save")
    assert response.status_code == 409
    assert response.get_json()["error"] == "no_document"


def test_save_writes_name_dot_json_and_round_trips(client, workspace):
    client.post("/api/scenario/new")
    response = client.post("/api/scenario/save")
    assert response.status_code == 200
    assert response.get_json() == {"name": _templates.SCENARIO_NAME,
                                   "unsaved": False}

    written = workspace / "scenarios" / f"{_templates.SCENARIO_NAME}.json"
    on_disk = json.loads(written.read_text(encoding = "utf-8"))
    assert on_disk == _without_nulls(client.get("/api/scenario").get_json()["document"])
    ScenarioSerializer.from_dict(on_disk)                 # emendo reads it back
    assert client.get("/api/scenario").get_json()["unsaved"] is False


def test_saving_back_to_its_own_file_needs_no_overwrite(client, workspace):
    _write(workspace, "walk", _scenario("walk"))
    client.post("/api/scenario/load", json = {"name": "walk"})
    assert client.post("/api/scenario/save").status_code == 200


def test_saving_over_another_file_needs_overwrite(client, workspace):
    """`new` is named untitled; an existing untitled.json is someone else's."""
    _write(workspace, _templates.SCENARIO_NAME, _scenario(_templates.SCENARIO_NAME))
    client.post("/api/scenario/new")

    refused = client.post("/api/scenario/save")
    assert refused.status_code == 409
    assert refused.get_json()["error"] == "file_exists"
    assert client.post("/api/scenario/save",
                       json = {"overwrite": True}).status_code == 200


def test_a_name_that_cannot_be_a_file_name_is_refused_on_save(client, workspace):
    _write(workspace, "odd", _scenario("has space"))      # emendo allows the name
    client.post("/api/scenario/load", json = {"name": "odd"})
    response = client.post("/api/scenario/save")
    assert response.status_code == 422
    assert "cannot be a file name" in response.get_json()["detail"]


def test_save_leaves_no_temporary_files(client, workspace):
    client.post("/api/scenario/new")
    client.post("/api/scenario/save")
    assert [p.name for p in (workspace / "scenarios").iterdir()] == \
        [f"{_templates.SCENARIO_NAME}.json"]


# ─── Request structure ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("path,body", [
    ("/api/scenario/load", {}),                            # name missing
    ("/api/scenario/load", {"name": 3}),                   # wrong type
    ("/api/scenario/save", {"overwite": True}),            # misspelt key
    ("/api/scenario/new", {"discard": "yes please"}),      # not a bool
])
def test_malformed_bodies_are_400_naming_the_field(client, path, body):
    response = client.post(path, json = body)
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["error"] == "malformed_request"
    assert payload["detail"] and all({"path", "message"} <= set(item)
                                     for item in payload["detail"])


@pytest.mark.parametrize("method,path", [
    ("GET", "/api/scenario/new"), ("PUT", "/api/scenario/save"),
    ("POST", "/api/scenario"), ("POST", "/api/files"),
])
def test_wrong_methods_on_document_endpoints_are_418(client, method, path):
    assert client.open(path, method = method).status_code == 418