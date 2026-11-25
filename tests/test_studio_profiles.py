"""
tests/test_studio_profiles.py

What is particular to profiles: the template's noise, the noise DTO, the view's
null-filled optionals, and the whole-document PUT.

The lifecycle — list, template, preview, delete, load, new, read, save — is
shared with scenarios and lives in test_studio_documents.py.

`integration`: needs the `studio` extra (Flask, pydantic).
"""

import copy
import json

import pytest

from emendo.profiles import ProfileSerializer
from emendo.sensors.noises import NoiseRegistry
from emendo.studio import create_app
from emendo.studio import _templates
from emendo.studio import _dto as dto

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
def active(client):
    client.post("/api/profile/active/new")
    return client


def _document(client):
    return client.get("/api/profile/active").get_json()["document"]


def _write(workspace, name, document):
    folder = workspace / "profiles"
    folder.mkdir(exist_ok = True)
    (folder / f"{name}.json").write_text(json.dumps(document), encoding = "utf-8")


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
    in_dto = set(dto.Noise.model_fields) - {"kind"}
    assert in_dto == in_emendo


def test_new_is_white_noise_on_every_sensor(active):
    document = _document(active)
    for sensor in ("accelerometer", "gyroscope", "magnetometer"):
        noise = document["config"][sensor]["noise"]
        assert noise == {**UNSET_NOISE, "kind": "white",
                         "density": _templates.PROFILE_DENSITY[sensor]}


# ─── The view ──────────────────────────────────────────────────────────────────

def test_the_document_shows_every_optional_and_every_noise_field(active):
    """Ruling: the API fills every optional key, null when unset, so the client
    can display every field; the file still omits them."""
    config = _document(active)["config"]
    for sensor in ("accelerometer", "gyroscope"):
        assert {"saturation", "quantisation_bits", "quantisation_full_scale",
                "bias"} <= set(config[sensor])
    assert "soft_iron" in config["magnetometer"]
    assert "hard_iron" not in config["magnetometer"]        # the scenario's now
    for sensor in ("accelerometer", "gyroscope", "magnetometer"):
        assert set(config[sensor]["noise"]) == {"kind", *UNSET_NOISE}


def test_a_profile_whose_name_cannot_be_saved_still_displays(client, workspace):
    """The view only adds missing keys; it validates nothing."""
    _write(workspace, "odd", _profile("has space"))
    assert client.post("/api/profile/files/odd/load").status_code == 200
    assert _document(client)["name"] == "has space"


# ─── PUT ───────────────────────────────────────────────────────────────────────

def test_a_document_sent_back_unchanged_round_trips(active):
    document = _document(active)
    response = active.put("/api/profile/active", json = document)
    assert response.status_code == 200
    assert _document(active) == document


def test_a_put_that_changes_nothing_leaves_unsaved_alone(client, workspace):
    """Divergence D-c: the response carries the flag's actual value."""
    _write(workspace, "mems", _profile("mems"))
    client.post("/api/profile/files/mems/load")
    assert client.get("/api/profile/active").get_json()["unsaved"] is False
    assert client.put("/api/profile/active",
                      json = _document(client)).get_json() == {"unsaved": False}


def test_a_real_put_marks_the_document_unsaved(client, workspace):
    _write(workspace, "mems", _profile("mems"))
    client.post("/api/profile/files/mems/load")
    document = _document(client)
    document["config"]["sampling"]["oversampling"] = 4
    assert client.put("/api/profile/active",
                      json = document).get_json() == {"unsaved": True}


def test_the_put_takes_no_query(active):
    assert active.put("/api/profile/active?render=fast",
                      json = _document(active)).status_code == 400


def test_put_replaces_the_document(active):
    document = _document(active)
    document["config"]["sampling"]["frequency"] = 250.0
    document["config"]["accelerometer"]["saturation"] = 156.9
    document["config"]["magnetometer"]["soft_iron"] = [[1.0, 0.0, 0.0],
                                                       [0.0, 1.0, 0.0],
                                                       [0.0, 0.0, 1.0]]
    assert active.put("/api/profile/active", json = document).status_code == 200
    stored = _document(active)
    assert stored["config"]["sampling"]["frequency"] == 250.0
    assert stored["config"]["accelerometer"]["saturation"] == 156.9
    assert stored["config"]["magnetometer"]["soft_iron"][1] == [0.0, 1.0, 0.0]


def test_only_the_kinds_own_fields_are_kept(active):
    """The editor sends every noise field; white takes density alone."""
    document = _document(active)
    document["config"]["gyroscope"]["noise"] = {
        "kind": "white", "density": 2e-4, "f_ref": 1.0, "f_low": 0.01, "f_high": None,
    }
    assert active.put("/api/profile/active", json = document).status_code == 200
    assert _document(active)["config"]["gyroscope"]["noise"] == \
        {**UNSET_NOISE, "kind": "white", "density": 2e-4}


def test_switching_to_a_kind_that_takes_more_fields(active):
    document = _document(active)
    document["config"]["gyroscope"]["noise"] = {
        "kind": "pink", "density": 2e-4, "f_ref": 1.0, "f_low": 0.01, "f_high": 50.0,
    }
    assert active.put("/api/profile/active", json = document).status_code == 200
    assert _document(active)["config"]["gyroscope"]["noise"] == \
        {**UNSET_NOISE, "kind": "pink", "density": 2e-4, "f_ref": 1.0, "f_low": 0.01}


def test_null_and_absent_both_mean_unset(active):
    document = _document(active)
    document["config"]["accelerometer"]["saturation"] = 156.9
    active.put("/api/profile/active", json = document)
    document["config"]["accelerometer"]["saturation"] = None
    active.put("/api/profile/active", json = document)
    assert _document(active)["config"]["accelerometer"]["saturation"] is None


@pytest.mark.parametrize("break_it, path", [
    (lambda d: d["config"]["gyroscope"]["noise"].update(kind = "pink"),   # f_ref, f_low missing
     "config.gyroscope.noise"),
    (lambda d: d["config"]["gyroscope"]["noise"].update(kind = "plaid"),  # unknown kind
     "config.gyroscope.noise.kind"),
    (lambda d: d["config"]["gyroscope"]["noise"].update(density = 1e9),
     "config.gyroscope.noise.density"),
    (lambda d: d["config"]["gyroscope"].update(bias_limit = 0.1),        # no drift
     "config.gyroscope.bias_limit"),
    (lambda d: d["config"]["sampling"].update(frequency = -5.0),          # out of range
     None),                                                               # not located yet
])
def test_documents_emendo_rejects_are_422_and_change_nothing(active, break_it, path):
    before = active.get("/api/profile/active").get_json()
    document = copy.deepcopy(before["document"])
    break_it(document)
    response = active.put("/api/profile/active", json = document)
    assert response.status_code == 422
    assert response.get_json()["error"] == "invalid_document"
    assert [finding["path"] for finding in response.get_json()["detail"]] == [path]
    assert active.get("/api/profile/active").get_json() == before


@pytest.mark.parametrize("break_it", [
    lambda d: d["config"]["gyroscope"]["noise"].update(densty = 1e-4),   # typo
    lambda d: d["config"]["gyroscope"].update(bias = [0.0, 0.0]),        # not a triple
    lambda d: d["config"]["magnetometer"].update(soft_iron = [[1.0, 0.0, 0.0]]),
    lambda d: d["config"]["accelerometer"].pop("decimation"),            # required
    lambda d: d["config"]["accelerometer"].update(hard_iron = [0, 0, 0]),  # no sensor has it
    lambda d: d.update(name = "has space"),
])
def test_malformed_documents_are_400(active, break_it):
    document = _document(active)
    break_it(document)
    response = active.put("/api/profile/active", json = document)
    assert response.status_code == 400
    assert response.get_json()["error"] == "malformed_request"


def test_put_with_nothing_active_is_409(client):
    response = client.put("/api/profile/active", json = _templates.profile())
    assert response.status_code == 409
    assert response.get_json()["error"] == "no_document"



# ─── C7: compound noise and gyroscope drift ───────────────────────────────────

PINK = {"kind": "pink", "density": 2e-3, "f_ref": 1.0, "f_low": 0.05, "f_high": 9.0}


def _compound(active):
    document = _document(active)
    accelerometer = document["config"]["accelerometer"]
    accelerometer["noises"] = [accelerometer["noise"], PINK]
    accelerometer["noise"] = None
    return document


def test_a_compound_put_keeps_each_components_own_fields(active):
    assert active.put("/api/profile/active", json = _compound(active)).status_code == 200
    accelerometer = _document(active)["config"]["accelerometer"]
    assert accelerometer["noise"] is None
    assert accelerometer["noises"][1] == {**UNSET_NOISE, "kind": "pink",
                                          "density": 2e-3, "f_ref": 1.0,
                                          "f_low": 0.05}


def test_the_view_fills_every_component_and_the_unused_key(active):
    active.put("/api/profile/active", json = _compound(active))
    config = _document(active)["config"]
    for component in config["accelerometer"]["noises"]:
        assert set(component) == {"kind", *UNSET_NOISE}
    assert config["gyroscope"]["noises"] is None


def test_a_compound_document_sent_back_unchanged_round_trips(active):
    active.put("/api/profile/active", json = _compound(active))
    document = _document(active)
    assert active.put("/api/profile/active", json = document).status_code == 200
    assert _document(active) == document


def test_the_gyroscope_drift_is_edited_and_shown(active):
    document = _document(active)
    assert document["config"]["gyroscope"]["bias_drift"] is None
    assert document["config"]["gyroscope"]["bias_limit"] is None
    document["config"]["gyroscope"]["bias_drift"] = [1e-4, 0.0, 0.0]
    document["config"]["gyroscope"]["bias_limit"] = 0.05
    assert active.put("/api/profile/active", json = document).status_code == 200
    gyroscope = _document(active)["config"]["gyroscope"]
    assert gyroscope["bias_drift"] == [1e-4, 0.0, 0.0]
    assert gyroscope["bias_limit"] == 0.05


@pytest.mark.parametrize("break_it", [
    lambda d: d["config"]["accelerometer"].update(noises = [PINK, PINK]),   # both keys
    lambda d: d["config"]["accelerometer"].update(noise = None),            # neither
    lambda d: d["config"]["accelerometer"].update(noise = None,
                                                  noises = [PINK]),         # one
    lambda d: d["config"]["gyroscope"].update(bias_limit = 0.1),            # no drift
])
def test_compound_and_drift_documents_emendo_rejects_are_422(active, break_it):
    document = _document(active)
    break_it(document)
    response = active.put("/api/profile/active", json = document)
    assert response.status_code == 422
    assert response.get_json()["error"] == "invalid_document"


def test_drift_is_gyroscope_only(active):
    document = _document(active)
    document["config"]["accelerometer"]["bias_drift"] = [0.0, 0.0, 0.0]
    assert active.put("/api/profile/active", json = document).status_code == 400