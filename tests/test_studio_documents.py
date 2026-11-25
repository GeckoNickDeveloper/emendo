"""
tests/test_studio_documents.py

The shared per-kind endpoints (api v2 §4): the workspace listing, the template,
previewing and deleting a file, and the active working copy — load, new, read,
save.

EVERY TEST RUNS FOR BOTH KINDS. One factory binds these rules twice
(_api_documents.register), so a scenario-only test would leave half the surface
unchecked.

`integration`: needs the `studio` extra (Flask, pydantic).
"""

import json

import pytest

from emendo.studio import create_app
from emendo.studio import _api
from emendo.studio._store import PROFILE, SCENARIO

pytestmark = pytest.mark.integration


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    return root


@pytest.fixture
def client(workspace):
    return create_app(workspace = workspace).test_client()


@pytest.fixture(params = [SCENARIO, PROFILE], ids = ["scenario", "profile"])
def kind(request):
    return request.param


def _template(kind):
    return _api.HANDLING[kind.name].template()


def _named(kind, name):
    document = _template(kind)
    document["name"] = name
    return document


def _broken(kind):
    """A document emendo parses the file of but refuses."""
    document = _named(kind, "broken")
    if kind is SCENARIO:
        document["config"]["kinematic"] = "no-such-interpolant"
    else:
        document["config"]["gyroscope"]["noise"] = {"kind": "white"}  # no density
    return document


def _write(workspace, kind, name, document, *, raw = None):
    folder = workspace / kind.folder
    folder.mkdir(parents = True, exist_ok = True)
    text = raw if raw is not None else json.dumps(document)
    (folder / f"{name}.json").write_text(text, encoding = "utf-8")


def _without_nulls(value):
    """The API's view minus its null-filled keys: what emendo writes to disk."""
    if isinstance(value, dict):
        return {k: _without_nulls(v) for k, v in value.items() if v is not None}
    return value


def _active(client, kind):
    return client.get(f"/api/{kind.name}/active").get_json()


# ─── The listing (divergence D-b) ──────────────────────────────────────────────

def test_an_empty_workspace_lists_nothing(client, kind):
    assert client.get(f"/api/{kind.name}").get_json() == {kind.folder: []}


def test_the_listing_is_summaries_under_the_folder_key(client, workspace, kind):
    document = _named(kind, "walk")
    document["description"] = "a walk"
    document["version"] = "1.0"
    _write(workspace, kind, "walk", document)
    assert client.get(f"/api/{kind.name}").get_json() == {
        kind.folder: [{"name": "walk", "description": "a walk", "version": "1.0",
                       "schema_version": document["schema_version"]}]}


def test_the_listing_skips_names_no_endpoint_could_address(client, workspace, kind):
    _write(workspace, kind, "b_flight", _named(kind, "b_flight"))
    _write(workspace, kind, "a-walk", _named(kind, "a-walk"))
    (workspace / kind.folder / "notes.txt").write_text("x")
    (workspace / kind.folder / "has space.json").write_text("{}")
    names = [item["name"] for item in
             client.get(f"/api/{kind.name}").get_json()[kind.folder]]
    assert names == ["a-walk", "b_flight"]


def test_a_broken_file_still_lists_so_it_can_be_deleted(client, workspace, kind):
    _write(workspace, kind, "garbage", None, raw = "{not json")
    assert client.get(f"/api/{kind.name}").get_json()[kind.folder] == [
        {"name": "garbage", "description": None, "version": None,
         "schema_version": None}]


def test_the_two_kinds_list_separately(client, workspace):
    _write(workspace, SCENARIO, "walk", _named(SCENARIO, "walk"))
    assert len(client.get("/api/scenario").get_json()["scenarios"]) == 1
    assert client.get("/api/profile").get_json()["profiles"] == []


# ─── The template ──────────────────────────────────────────────────────────────

def test_the_template_is_a_document_emendo_accepts(client, kind):
    """It is what `new` activates, so `new` succeeding is the proof."""
    assert client.get(f"/api/{kind.name}/template").status_code == 200
    assert client.post(f"/api/{kind.name}/active/new").status_code == 200


def test_the_template_activates_nothing(client, kind):
    client.get(f"/api/{kind.name}/template")
    assert _active(client, kind) == {"document": None, "unsaved": False,
                                     "file": None}


def test_the_template_is_what_new_activates(client, kind):
    template = client.get(f"/api/{kind.name}/template").get_json()["document"]
    assert client.post(f"/api/{kind.name}/active/new").get_json()["document"] == \
        template


# ─── Preview ───────────────────────────────────────────────────────────────────

def test_a_preview_is_exactly_what_loading_would_activate(client, workspace, kind):
    _write(workspace, kind, "walk", _named(kind, "walk"))
    preview = client.get(f"/api/{kind.name}/files/walk").get_json()["document"]
    loaded = client.post(f"/api/{kind.name}/files/walk/load").get_json()["document"]
    assert preview == loaded


def test_a_preview_activates_nothing(client, workspace, kind):
    _write(workspace, kind, "walk", _named(kind, "walk"))
    client.get(f"/api/{kind.name}/files/walk")
    assert _active(client, kind)["document"] is None


def test_a_preview_of_a_missing_file_is_404(client, kind):
    response = client.get(f"/api/{kind.name}/files/nope")
    assert response.status_code == 404
    assert response.get_json()["error"] == "unknown_document"


def test_a_preview_emendo_rejects_is_422(client, workspace, kind):
    _write(workspace, kind, "broken", _broken(kind))
    response = client.get(f"/api/{kind.name}/files/broken")
    assert response.status_code == 422
    assert f"{kind.folder}/broken.json" in response.get_json()["detail"][0]["message"]


def test_a_preview_that_is_not_json_is_422(client, workspace, kind):
    _write(workspace, kind, "garbage", None, raw = "{not json")
    response = client.get(f"/api/{kind.name}/files/garbage")
    assert response.status_code == 422
    assert response.get_json()["detail"] == [
        {"path": None, "message": response.get_json()["detail"][0]["message"]}]
    assert "not JSON" in response.get_json()["detail"][0]["message"]


# ─── Names in the URL ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("name", ["x.json", "with space", "..", "a.b"])
def test_an_unsafe_name_in_the_url_is_400_on_the_name(client, kind, name):
    response = client.get(f"/api/{kind.name}/files/{name}")
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["error"] == "malformed_request"
    assert [item["path"] for item in payload["detail"]] == ["name"]


@pytest.mark.parametrize("method", ["GET", "DELETE"])
def test_an_unsafe_name_never_reaches_the_disk(client, workspace, kind, method):
    """`..` cannot escape the folder, because no path is joined from it."""
    client.open(f"/api/{kind.name}/files/../load", method = method)
    assert not (workspace / kind.folder).exists()


# ─── Delete (divergence D-a) ───────────────────────────────────────────────────

def test_delete_removes_the_file(client, workspace, kind):
    _write(workspace, kind, "walk", _named(kind, "walk"))
    response = client.delete(f"/api/{kind.name}/files/walk")
    assert response.status_code == 200
    assert response.get_json() == {"name": "walk"}
    assert client.get(f"/api/{kind.name}").get_json()[kind.folder] == []


def test_delete_of_a_missing_file_is_404(client, kind):
    response = client.delete(f"/api/{kind.name}/files/nope")
    assert response.status_code == 404
    assert response.get_json()["error"] == "unknown_document"


def test_the_active_documents_own_file_cannot_be_deleted(client, kind):
    client.post(f"/api/{kind.name}/active/new")
    client.post(f"/api/{kind.name}/active/save")
    response = client.delete(f"/api/{kind.name}/files/untitled")
    assert response.status_code == 403
    assert response.get_json()["error"] == "document_active"
    assert response.get_json()["detail"] == f"{kind.folder}/untitled.json"
    assert client.get(f"/api/{kind.name}").get_json()[kind.folder] != []


def test_another_file_can_be_deleted_while_one_is_active(client, workspace, kind):
    _write(workspace, kind, "other", _named(kind, "other"))
    client.post(f"/api/{kind.name}/active/new")
    client.post(f"/api/{kind.name}/active/save")
    assert client.delete(f"/api/{kind.name}/files/other").status_code == 200


def test_a_never_saved_document_protects_no_file(client, workspace, kind):
    """`new` is named untitled; an existing untitled.json is someone else's."""
    _write(workspace, kind, "untitled", _named(kind, "untitled"))
    client.post(f"/api/{kind.name}/active/new")
    assert client.delete(f"/api/{kind.name}/files/untitled").status_code == 200


# ─── new ───────────────────────────────────────────────────────────────────────

def test_nothing_is_active_at_start(client, kind):
    assert _active(client, kind) == {"document": None, "unsaved": False,
                                     "file": None}


def test_new_activates_the_template_as_unsaved(client, kind):
    response = client.post(f"/api/{kind.name}/active/new")
    assert response.status_code == 200
    assert response.get_json()["document"]["name"] == "untitled"
    assert _active(client, kind)["unsaved"] is True


def test_new_returns_no_trajectory(client, kind):
    """v2: the client asks for the render separately (ruling)."""
    assert set(client.post(f"/api/{kind.name}/active/new").get_json()) == \
        {"document", "file"}


def test_new_refuses_to_drop_unsaved_work(client, kind):
    client.post(f"/api/{kind.name}/active/new")
    response = client.post(f"/api/{kind.name}/active/new")
    assert response.status_code == 409
    assert response.get_json()["error"] == "unsaved_changes"


def test_new_with_discard_drops_unsaved_work(client, kind):
    client.post(f"/api/{kind.name}/active/new")
    assert client.post(f"/api/{kind.name}/active/new",
                       json = {"discard": True}).status_code == 200


# ─── load ──────────────────────────────────────────────────────────────────────

def test_load_activates_a_saved_document_as_clean(client, workspace, kind):
    _write(workspace, kind, "walk", _named(kind, "walk"))
    response = client.post(f"/api/{kind.name}/files/walk/load")
    assert response.status_code == 200
    assert response.get_json()["document"]["name"] == "walk"
    assert _active(client, kind)["unsaved"] is False


def test_load_returns_no_trajectory(client, workspace, kind):
    _write(workspace, kind, "walk", _named(kind, "walk"))
    assert set(client.post(f"/api/{kind.name}/files/walk/load").get_json()) == \
        {"document", "file"}


def test_load_shows_every_optional_key(client, workspace, kind):
    """A loaded document is null-filled like any other (api v2 §7); v1 returned
    the file form here, with unset optionals missing."""
    _write(workspace, kind, "walk", _named(kind, "walk"))
    loaded = client.post(f"/api/{kind.name}/files/walk/load").get_json()["document"]
    assert loaded == client.get(f"/api/{kind.name}/active").get_json()["document"]


def test_load_of_a_missing_file_is_404(client, kind):
    response = client.post(f"/api/{kind.name}/files/nope/load")
    assert response.status_code == 404
    assert response.get_json()["error"] == "unknown_document"


def test_a_missing_file_is_reported_before_unsaved_work(client, kind):
    """A 404 names the mistake; a 409 would hide it behind a second one."""
    client.post(f"/api/{kind.name}/active/new")
    assert client.post(f"/api/{kind.name}/files/nope/load").status_code == 404


def test_load_refuses_to_drop_unsaved_work(client, workspace, kind):
    _write(workspace, kind, "walk", _named(kind, "walk"))
    client.post(f"/api/{kind.name}/active/new")
    response = client.post(f"/api/{kind.name}/files/walk/load")
    assert response.status_code == 409
    assert response.get_json()["error"] == "unsaved_changes"
    assert client.post(f"/api/{kind.name}/files/walk/load",
                       json = {"discard": True}).status_code == 200


def test_a_file_emendo_rejects_is_422_and_changes_nothing(client, workspace, kind):
    _write(workspace, kind, "broken", _broken(kind))
    client.post(f"/api/{kind.name}/active/new")
    before = _active(client, kind)

    response = client.post(f"/api/{kind.name}/files/broken/load",
                           json = {"discard": True})
    assert response.status_code == 422
    assert response.get_json()["error"] == "invalid_document"
    assert f"{kind.folder}/broken.json" in response.get_json()["detail"][0]["message"]
    assert _active(client, kind) == before


def test_a_file_that_is_not_json_is_422(client, workspace, kind):
    _write(workspace, kind, "garbage", None, raw = "{not json")
    assert client.post(f"/api/{kind.name}/files/garbage/load").status_code == 422


# ─── save ──────────────────────────────────────────────────────────────────────

def test_save_with_nothing_active_is_409(client, kind):
    response = client.post(f"/api/{kind.name}/active/save")
    assert response.status_code == 409
    assert response.get_json()["error"] == "no_document"


def test_save_writes_name_dot_json_and_round_trips(client, workspace, kind):
    client.post(f"/api/{kind.name}/active/new")
    response = client.post(f"/api/{kind.name}/active/save")
    assert response.status_code == 200
    assert response.get_json() == {"name": "untitled", "file": "untitled"}

    on_disk = json.loads((workspace / kind.folder / "untitled.json")
                         .read_text(encoding = "utf-8"))
    assert on_disk == _without_nulls(_active(client, kind)["document"])
    kind.serializer.from_dict(on_disk)                  # emendo reads it back
    assert _active(client, kind)["unsaved"] is False

# ─── The file the active document owns ─────────────────────────────────────────

def test_new_owns_no_file_until_saved(client, kind):
    assert client.post(f"/api/{kind.name}/active/new").get_json()["file"] is None
    assert _active(client, kind)["file"] is None
    client.post(f"/api/{kind.name}/active/save")
    assert _active(client, kind)["file"] == "untitled"

def test_load_owns_the_file_it_read(client, workspace, kind):
    _write(workspace, kind, "walk", _named(kind, "walk"))
    assert client.post(f"/api/{kind.name}/files/walk/load").get_json()["file"] \
        == "walk"
    assert _active(client, kind)["file"] == "walk"

def test_a_rename_keeps_the_file_until_saved(client, workspace):
    """`file` is what Revert reloads: a rename changes the document's name,
    not the file it came from, until the save writes the new one."""
    _write(workspace, SCENARIO, "walk", _named(SCENARIO, "walk"))
    client.post("/api/scenario/files/walk/load")
    client.put("/api/scenario/active/metadata",
               json = {"name": "run", "description": "", "version": "",
                       "derived_from": ""})
    assert _active(client, SCENARIO)["file"] == "walk"
    assert client.post("/api/scenario/active/save").get_json() == \
        {"name": "run", "file": "run"}
    assert _active(client, SCENARIO)["file"] == "run"

def test_saving_back_to_its_own_file_needs_no_overwrite(client, workspace, kind):
    _write(workspace, kind, "walk", _named(kind, "walk"))
    client.post(f"/api/{kind.name}/files/walk/load")
    assert client.post(f"/api/{kind.name}/active/save").status_code == 200

def test_saving_over_another_file_needs_overwrite(client, workspace, kind):
    _write(workspace, kind, "untitled", _named(kind, "untitled"))
    client.post(f"/api/{kind.name}/active/new")

    refused = client.post(f"/api/{kind.name}/active/save")
    assert refused.status_code == 409
    assert refused.get_json()["error"] == "file_exists"
    assert refused.get_json()["detail"] == f"{kind.folder}/untitled.json"
    assert client.post(f"/api/{kind.name}/active/save",
                       json = {"overwrite": True}).status_code == 200

def test_a_name_that_cannot_be_a_file_name_is_refused_on_save(client, workspace,
                                                              kind):
    _write(workspace, kind, "odd", _named(kind, "has space"))  # emendo allows it
    client.post(f"/api/{kind.name}/files/odd/load")
    response = client.post(f"/api/{kind.name}/active/save")
    assert response.status_code == 422
    [finding] = response.get_json()["detail"]
    assert finding["path"] == "name"
    assert "cannot be a file name" in finding["message"]

def test_save_leaves_no_temporary_files(client, workspace, kind):
    client.post(f"/api/{kind.name}/active/new")
    client.post(f"/api/{kind.name}/active/save")
    assert [p.name for p in (workspace / kind.folder).iterdir()] == \
        ["untitled.json"]

def test_saving_then_deleting_frees_the_name_only_after_a_new_document(client,
                                                                       kind):
    """The 403 follows the active document, not the name."""
    client.post(f"/api/{kind.name}/active/new")
    client.post(f"/api/{kind.name}/active/save")
    assert client.delete(f"/api/{kind.name}/files/untitled").status_code == 403
    client.post(f"/api/{kind.name}/active/new", json = {"discard": True})
    assert client.delete(f"/api/{kind.name}/files/untitled").status_code == 200

# ─── The two kinds are independent ─────────────────────────────────────────────

def test_an_unsaved_scenario_does_not_block_a_profile(client):
    client.post("/api/scenario/active/new")
    assert client.post("/api/profile/active/new").status_code == 200
    assert client.get("/api/scenario/active").get_json()["unsaved"] is True

# ─── Request structure ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("suffix,body", [
    ("/active/save", {"overwite": True}),              # misspelt key
    ("/active/save", {"discard": True}),               # wrong flag for save
    ("/active/new", {"discard": "yes please"}),        # not a bool
    ("/active/new", {"name": "walk"}),                 # the name is in the URL
])
def test_malformed_bodies_are_400_naming_the_field(client, kind, suffix, body):
    response = client.post(f"/api/{kind.name}{suffix}", json = body)
    assert response.status_code == 400
    payload = response.get_json()
    assert payload["error"] == "malformed_request"
    assert payload["detail"] and all({"path", "message"} <= set(item)
                                     for item in payload["detail"])

@pytest.mark.parametrize("method,suffix", [
    ("GET", "/active/new"), ("PUT", "/active/save"), ("POST", "/active"),
    ("POST", ""), ("PUT", "/files/walk"), ("GET", "/files/walk/load"),
    ("DELETE", "/template"),
])
def test_wrong_methods_are_418(client, kind, method, suffix):
    assert client.open(f"/api/{kind.name}{suffix}",
                       method = method).status_code == 418

@pytest.mark.parametrize("suffix", ["", "/template", "/files/walk",
                                    "/active", "/active/new", "/active/save"])
def test_a_query_on_an_endpoint_that_takes_none_is_400(client, kind, suffix):
    """An unknown key in a query is a 400, the same as in a body (api v2 §1)."""
    response = client.open(f"/api/{kind.name}{suffix}?colour=red",
                           method = "POST" if "active/" in suffix else "GET")
    assert response.status_code == 400
    assert response.get_json()["error"] == "malformed_request"

@pytest.mark.parametrize("path", [
    "/api/files", "/api/scenario/new", "/api/scenario/load",
    "/api/scenario/save", "/api/scenario/keyframes", "/api/scenario/settings",
    "/api/scenario/solve", "/api/scenario/report", "/api/profile/new",
    "/api/profile/load", "/api/profile/save", "/api/scenario/files",
])
def test_the_v1_paths_are_gone(client, path):
    assert client.post(path).status_code == 418

def test_the_v1_profile_put_is_gone(client):
    assert client.put("/api/profile", json = {}).status_code == 418