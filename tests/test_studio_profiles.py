"""
tests/test_studio_profiles.py

The open profile: new, load, read, replace (whole-document PUT), save.

`integration`: needs the `studio` extra (Flask, pydantic).
"""

import copy
import json

import pytest

from emendo.profiles import ProfileSerializer
from emendo.sensors.noises import NoiseRegistry
from emendo.studio import create_app
from emendo.studio import _templates
from emendo.studio._dto import NoiseIn

pytestmark = pytest.mark.integration


@pytest.fixture
def workspace(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    return root


@pytest.fixture
def client(workspace):
    return create_app(workspace = workspace).test_client()


@pytest.fixture
def opened(client):
    client.post("/api/profile/new")
    return client


def _document(client):
    return client.get("/api/profile").get_json()["document"]


def _write(workspace, name, document):
    folder = workspace / "profiles"
    folder.mkdir(exist_ok = True)
    (folder / f"{name}.json").write_text(json.dumps(document), encoding = "utf-8")


def _without_nulls(value):
    """The API's view minus its null-filled keys: what emendo writes to disk."""
    if isinstance(value, dict):
        return {k: _without_nulls(v) for k, v in value.items() if v is not None}
    return value


UNSET_NOISE = {"density": None, "f_ref": None, "f_low": None, "f_high": None}


def _profile(name):
    document = _templates.profile()
    document["name"] = name
    return document


# ─── The template and the DTO ──────────────────────────────────────────────────

def test_the_new_profile_template_passes_emendo():
    profile = ProfileSerializer.from_dict(_templates.profile())
    assert profile.name == _templates.PROFILE_NAME


def test_the_noise_dto_names_every_field_any_kind_takes():
    """
    The DTO's noise fields are a second copy of names emendo owns. This is what
    keeps them honest: a new field name in emendo fails here, not silently in
    the editor.
    """
    in_emendo = {name for kind in NoiseRegistry.kinds()
                 for name in NoiseRegistry.required_fields(kind)}
    in_dto = set(NoiseIn.model_fields) - {"kind"}
    assert in_dto == in_emendo


# ─── new / load / read / save ──────────────────────────────────────────────────

def test_nothing_is_open_at_start(client):
    assert client.get("/api/profile").get_json() == {"document": None,
                                                     "unsaved": False}


def test_new_is_white_noise_on_every_sensor(opened):
    document = _document(opened)
    for sensor in ("accelerometer", "gyroscope", "magnetometer"):
        noise = document["config"][sensor]["noise"]
        assert noise == {**UNSET_NOISE, "kind": "white",
                         "density": _templates.PROFILE_DENSITY[sensor]}
    assert opened.get("/api/profile").get_json()["unsaved"] is True


def test_new_refuses_to_drop_unsaved_work(opened):
    assert opened.post("/api/profile/new").status_code == 409
    assert opened.post("/api/profile/new", json = {"discard": True}).status_code == 200


def test_save_then_load_round_trips(opened, workspace):
    assert opened.post("/api/profile/save").status_code == 200
    on_disk = json.loads((workspace / "profiles" / "untitled.json").read_text())
    assert on_disk == _without_nulls(_document(opened))
    assert opened.post("/api/profile/load",
                       json = {"name": "untitled"}).status_code == 200
    assert opened.get("/api/profile").get_json()["unsaved"] is False
    assert opened.get("/api/files").get_json()["profiles"] == ["untitled"]


def test_saving_over_another_profile_needs_overwrite(opened, workspace):
    _write(workspace, "untitled", _profile("untitled"))
    assert opened.post("/api/profile/save").get_json()["error"] == "file_exists"
    assert opened.post("/api/profile/save",
                       json = {"overwrite": True}).status_code == 200


def test_load_errors(client, workspace):
    assert client.post("/api/profile/load", json = {"name": "nope"}).status_code == 404
    assert client.post("/api/profile/load", json = {"name": "../x"}).status_code == 400
    broken = _profile("broken")
    broken["config"]["gyroscope"]["noise"] = {"kind": "white"}      # no density
    _write(workspace, "broken", broken)
    response = client.post("/api/profile/load", json = {"name": "broken"})
    assert response.status_code == 422
    assert "profiles/broken.json" in response.get_json()["detail"]


def test_profile_and_scenario_are_independent(opened):
    """An unsaved profile does not block opening a scenario, nor the reverse."""
    assert opened.post("/api/scenario/new").status_code == 200
    assert opened.post("/api/scenario/new", json = {"discard": True}).status_code == 200
    assert opened.get("/api/profile").get_json()["unsaved"] is True


# ─── PUT ───────────────────────────────────────────────────────────────────────

def test_a_document_sent_back_unchanged_round_trips(opened):
    document = _document(opened)
    response = opened.put("/api/profile", json = document)
    assert response.status_code == 200
    assert response.get_json() == {"unsaved": True}
    assert _document(opened) == document


def test_put_replaces_the_document(opened):
    document = _document(opened)
    document["config"]["sampling"]["frequency"] = 250.0
    document["config"]["accelerometer"]["saturation"] = 156.9
    document["config"]["magnetometer"]["soft_iron"] = [[1.0, 0.0, 0.0],
                                                      [0.0, 1.0, 0.0],
                                                      [0.0, 0.0, 1.0]]
    assert opened.put("/api/profile", json = document).status_code == 200
    stored = _document(opened)
    assert stored["config"]["sampling"]["frequency"] == 250.0
    assert stored["config"]["accelerometer"]["saturation"] == 156.9
    assert stored["config"]["magnetometer"]["soft_iron"][1] == [0.0, 1.0, 0.0]


def test_only_the_kinds_own_fields_are_kept(opened):
    """The editor sends every noise field; white takes density alone."""
    document = _document(opened)
    document["config"]["gyroscope"]["noise"] = {
        "kind": "white", "density": 2e-4, "f_ref": 1.0, "f_low": 0.01, "f_high": None,
    }
    assert opened.put("/api/profile", json = document).status_code == 200
    assert _document(opened)["config"]["gyroscope"]["noise"] == \
        {**UNSET_NOISE, "kind": "white", "density": 2e-4}


def test_switching_to_a_kind_that_takes_more_fields(opened):
    document = _document(opened)
    document["config"]["gyroscope"]["noise"] = {
        "kind": "pink", "density": 2e-4, "f_ref": 1.0, "f_low": 0.01, "f_high": 50.0,
    }
    assert opened.put("/api/profile", json = document).status_code == 200
    assert _document(opened)["config"]["gyroscope"]["noise"] == \
        {**UNSET_NOISE, "kind": "pink", "density": 2e-4, "f_ref": 1.0, "f_low": 0.01}


def test_null_and_absent_both_mean_unset(opened):
    document = _document(opened)
    document["config"]["accelerometer"]["saturation"] = 156.9
    opened.put("/api/profile", json = document)
    document["config"]["accelerometer"]["saturation"] = None
    opened.put("/api/profile", json = document)
    assert _document(opened)["config"]["accelerometer"]["saturation"] is None


@pytest.mark.parametrize("break_it", [
    lambda d: d["config"]["gyroscope"]["noise"].update(kind = "pink"),   # f_ref, f_low missing
    lambda d: d["config"]["gyroscope"]["noise"].update(kind = "plaid"),  # unknown kind
    lambda d: d["config"]["sampling"].update(frequency = -5.0),          # out of range
])
def test_documents_emendo_rejects_are_422_and_change_nothing(opened, break_it):
    before = opened.get("/api/profile").get_json()
    document = copy.deepcopy(before["document"])
    break_it(document)
    response = opened.put("/api/profile", json = document)
    assert response.status_code == 422
    assert response.get_json()["error"] == "invalid_document"
    assert opened.get("/api/profile").get_json() == before


@pytest.mark.parametrize("break_it", [
    lambda d: d["config"]["gyroscope"]["noise"].update(densty = 1e-4),   # typo
    lambda d: d["config"]["gyroscope"].update(bias = [0.0, 0.0]),        # not a triple
    lambda d: d["config"]["magnetometer"].update(soft_iron = [[1.0, 0.0, 0.0]]),
    lambda d: d["config"]["accelerometer"].pop("decimation"),            # required
    lambda d: d["config"]["accelerometer"].update(hard_iron = [0, 0, 0]),  # magnetometer only
    lambda d: d.update(name = "has space"),
])
def test_malformed_documents_are_400(opened, break_it):
    document = _document(opened)
    break_it(document)
    response = opened.put("/api/profile", json = document)
    assert response.status_code == 400
    assert response.get_json()["error"] == "malformed_request"


def test_put_with_nothing_open_is_409(client):
    response = client.put("/api/profile", json = _templates.profile())
    assert response.status_code == 409
    assert response.get_json()["error"] == "no_document"


@pytest.mark.parametrize("method,path", [
    ("POST", "/api/profile"), ("GET", "/api/profile/new"),
    ("PUT", "/api/profile/save"), ("DELETE", "/api/profile"),
])
def test_wrong_methods_on_profile_endpoints_are_418(client, method, path):
    assert client.open(path, method = method).status_code == 418
    

def test_the_document_shows_every_optional_and_every_noise_field(opened):
    """Ruling: the API fills every optional key, null when unset, so the client
    can display every field; the file still omits them."""
    config = _document(opened)["config"]
    for sensor in ("accelerometer", "gyroscope"):
        assert {"saturation", "quantisation_bits", "quantisation_full_scale",
                "bias"} <= set(config[sensor])
    assert {"hard_iron", "soft_iron"} <= set(config["magnetometer"])
    for sensor in ("accelerometer", "gyroscope", "magnetometer"):
        assert set(config[sensor]["noise"]) == {"kind", *UNSET_NOISE}


def test_a_profile_whose_name_cannot_be_saved_still_displays(client, workspace):
    """The view only adds missing keys; it validates nothing."""
    _write(workspace, "odd", _profile("has space"))
    assert client.post("/api/profile/load", json = {"name": "odd"}).status_code == 200
    assert _document(client)["name"] == "has space"