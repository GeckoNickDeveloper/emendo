"""
tests/test_studio_editing.py

Editing the open scenario and solving it: the keyframes and settings PUTs, and
GET /api/scenario/solve with render=fast and render=custom.

`integration`: needs the `studio` extra (Flask, pydantic).
"""

import json
import math

import numpy as np
import pytest

from emendo.studio import create_app
from emendo.studio import _templates

pytestmark = pytest.mark.integration


@pytest.fixture
def client(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    client = create_app(workspace = workspace).test_client()
    client.post("/api/scenario/new")
    return client


def _document(client):
    return client.get("/api/scenario").get_json()["document"]


def _keyframes(client):
    """The open scenario's keyframes, in the request's shape — which is the
    document's own column shape (ruling)."""
    authored = _document(client)["config"]["authored"]
    return {name: authored[name] for name in ("position", "attitude")}


def _settings(client):
    """The open scenario's settings, in the request's (complete) shape."""
    document = _document(client)
    config = document["config"]
    limits = document["limits"]
    return {
        "name": document["name"], "description": document["description"],
        "version": document["version"], "derived_from": document["derived_from"],
        "anchor": config["authored"]["anchor"], "date": config["authored"]["date"],
        "kinematic": config["kinematic"], "attitude": config["attitude"],
        "magnetic": config["magnetic"], "spline_order": config["spline_order"],
        "endpoint_conditions": config["endpoint_conditions"],
        "limits": limits,                  # every key present, null when unset
    }


# ─── The solve ─────────────────────────────────────────────────────────────────

def test_new_and_load_return_a_fast_solve(client):
    solve = client.post("/api/scenario/new",
                        json = {"discard": True}).get_json()["solve"]
    assert solve["render"] == "fast" and solve["frequency"] == 30.0
    duration = _templates.SCENARIO_DURATION
    assert len(solve["t"]) == math.ceil(duration * 30) + 1
    assert solve["t"][0] == 0.0 and solve["t"][-1] == duration

    client.post("/api/scenario/save")
    loaded = client.post("/api/scenario/load", json = {"name": "untitled"})
    assert loaded.get_json()["solve"]["t"] == solve["t"]


def test_the_template_solves_to_a_body_at_rest(client):
    solve = client.get("/api/scenario/solve").get_json()
    assert np.allclose(solve["position"], 0.0)
    assert np.allclose(solve["attitude"], 0.0)
    assert np.allclose(solve["quaternion_body_to_world"], [1.0, 0.0, 0.0, 0.0])


def test_solve_shapes(client):
    solve = client.get("/api/scenario/solve").get_json()
    n = len(solve["t"])
    assert np.shape(solve["position"]) == (n, 3)
    assert np.shape(solve["quaternion_body_to_world"]) == (n, 4)
    assert np.shape(solve["attitude"]) == (n, 3)
    assert np.allclose(np.linalg.norm(solve["quaternion_body_to_world"], axis = 1), 1.0)


def test_no_grid_step_exceeds_the_requested_rate(client):
    t = np.array(client.get("/api/scenario/solve?render=custom&freq=47")
                 .get_json()["t"])
    assert np.diff(t).max() <= 1 / 47 + 1e-12


def test_solve_changes_nothing(client):
    before = client.get("/api/scenario").get_json()
    client.get("/api/scenario/solve?render=custom&freq=200")
    assert client.get("/api/scenario").get_json() == before


# ─── Keyframes ─────────────────────────────────────────────────────────────────

def test_moving_a_keyframe_moves_the_trajectory_through_it(client):
    keyframes = _keyframes(client)
    keyframes["position"]["values"][1] = [5.0, -2.0, 1.0]
    response = client.put("/api/scenario/keyframes", json = keyframes)
    assert response.status_code == 200
    solve = response.get_json()["solve"]
    assert response.get_json()["unsaved"] is True

    # A spline passes through its keyframes; this one sits on the 30 Hz grid.
    t = np.array(solve["t"])
    i = int(np.argmin(abs(t - keyframes["position"]["t"][1])))
    assert np.allclose(solve["position"][i], [5.0, -2.0, 1.0], atol = 1e-9)
    assert _document(client)["config"]["authored"]["position"]["values"][1] == \
        [5.0, -2.0, 1.0]


@pytest.mark.parametrize("axis,column", [("roll", 0), ("pitch", 1), ("yaw", 2)])
def test_attitude_triples_are_roll_pitch_yaw_both_ways(client, axis, column):
    """The request's and the response's triples are [roll, pitch, yaw]."""
    keyframes = _keyframes(client)
    angle = [0.0, 0.0, 0.0]
    angle[column] = 30.0
    keyframes["attitude"]["values"] = [angle] * len(keyframes["attitude"]["t"])
    solve = client.put("/api/scenario/keyframes",
                       json = keyframes).get_json()["solve"]
    assert np.allclose(np.array(solve["attitude"])[:, column], 30.0)
    assert np.allclose(np.delete(np.array(solve["attitude"]), column, axis = 1), 0.0)


def test_yaw_90_is_a_quarter_turn_about_up(client):
    keyframes = _keyframes(client)
    keyframes["attitude"]["values"] = [[0.0, 0.0, 90.0]] * len(keyframes["attitude"]["t"])
    q = client.put("/api/scenario/keyframes",
                   json = keyframes).get_json()["solve"]["quaternion_body_to_world"]
    half = math.sqrt(0.5)
    assert np.allclose(q, [half, 0.0, 0.0, half])           # wxyz, body->world


def test_quaternions_never_jump_sign(client):
    """emendo's continuity rule: a full yaw turn crosses q -> -q territory."""
    keyframes = _keyframes(client)
    keyframes["attitude"]["values"] = [[0.0, 0.0, yaw]
                                       for yaw in (0.0, 120.0, 240.0, 350.0)]
    q = np.array(client.put("/api/scenario/keyframes", json = keyframes)
                 .get_json()["solve"]["quaternion_body_to_world"])
    assert q[0, 0] >= 0.0
    assert (np.einsum("ij,ij->i", q[1:], q[:-1]) >= 0.0).all()


@pytest.mark.parametrize("break_it", [
    lambda k: k["position"]["t"].__setitem__(2, k["position"]["t"][1]),  # not increasing
    lambda k: k["position"]["t"].__setitem__(0, 0.5),                     # t[0] != 0
    lambda k: k["attitude"]["t"].__setitem__(-1, 99.0),                   # ends differ
    lambda k: [k["position"][key].pop() for key in ("t", "values")],     # too few
])
def test_keyframes_emendo_rejects_are_422_and_change_nothing(client, break_it):
    before = client.get("/api/scenario").get_json()
    keyframes = _keyframes(client)
    break_it(keyframes)
    response = client.put("/api/scenario/keyframes", json = keyframes)
    assert response.status_code == 422
    assert response.get_json()["error"] == "invalid_document"
    assert client.get("/api/scenario").get_json() == before


@pytest.mark.parametrize("break_it", [
    lambda k: k["position"]["values"].__setitem__(0, [1.0, 2.0]),     # not a triple         # not a triple
    lambda k: k.pop("attitude"),                                      # both required
    lambda k: k["position"].update(extra = 1),                        # unknown key
    lambda k: k["position"]["t"].pop(),                               # t, values unpaired
])
def test_malformed_keyframes_are_400(client, break_it):
    keyframes = _keyframes(client)
    break_it(keyframes)
    assert client.put("/api/scenario/keyframes", json = keyframes).status_code == 400


# ─── Settings ──────────────────────────────────────────────────────────────────

def test_settings_change_the_document(client):
    settings = _settings(client)
    settings["name"] = "figure_eight"
    settings["limits"]["max_velocity"] = 12.5
    response = client.put("/api/scenario/settings", json = settings)
    assert response.status_code == 200
    document = _document(client)
    assert document["name"] == "figure_eight"
    assert document["limits"]["max_velocity"] == 12.5


def test_an_unset_limit_is_null_in_the_api_and_absent_from_the_file(client, tmp_path):
    settings = _settings(client)
    settings["limits"]["max_velocity"] = 12.5
    client.put("/api/scenario/settings", json = settings)
    settings["limits"]["max_velocity"] = None
    client.put("/api/scenario/settings", json = settings)
    assert _document(client)["limits"]["max_velocity"] is None
    client.post("/api/scenario/save")
    on_disk = json.loads((tmp_path / "workspace" / "scenarios" / "untitled.json")
                         .read_text(encoding = "utf-8"))
    assert "max_velocity" not in on_disk["limits"]


def test_the_document_shows_every_limit(client):
    assert set(_document(client)["limits"]) == {
        "enforce", "max_velocity", "max_acceleration", "max_lateral_acceleration",
        "max_jerk", "max_angular_rate", "zone"}


def test_limits_go_back_exactly_as_received(client):
    """The finding behind the null-filled view: a client can send back the
    limits block it was given, unchanged."""
    settings = _settings(client)
    settings["limits"] = _document(client)["limits"]
    assert client.put("/api/scenario/settings", json = settings).status_code == 200


def test_settings_are_complete_not_partial(client):
    settings = _settings(client)
    del settings["description"]
    assert client.put("/api/scenario/settings", json = settings).status_code == 400
    settings = _settings(client)
    del settings["limits"]["max_jerk"]                 # null is fine, absent is not
    assert client.put("/api/scenario/settings", json = settings).status_code == 400


def test_an_unknown_selector_is_422_and_changes_nothing(client):
    before = client.get("/api/scenario").get_json()
    settings = _settings(client)
    settings["kinematic"] = "no-such-interpolant"
    assert client.put("/api/scenario/settings", json = settings).status_code == 422
    assert client.get("/api/scenario").get_json() == before


def test_a_selector_needing_more_keyframes_is_422(client):
    """emendo's rule, not the server's: the template has cubic's minimum."""
    settings = _settings(client)
    settings["kinematic"] = "quintic"
    settings["spline_order"] = 5
    response = client.put("/api/scenario/settings", json = settings)
    assert response.status_code == 422
    assert "keyframe" in response.get_json()["detail"]


def test_a_settings_name_must_be_file_name_safe(client):
    settings = _settings(client)
    settings["name"] = "../escape"
    assert client.put("/api/scenario/settings", json = settings).status_code == 400


# ─── Render parameters ─────────────────────────────────────────────────────────

def test_custom_frequency(client):
    solve = client.get("/api/scenario/solve?render=custom&freq=60").get_json()
    assert solve["render"] == "custom" and solve["frequency"] == 60.0
    assert len(solve["t"]) == math.ceil(_templates.SCENARIO_DURATION * 60) + 1


def test_render_applies_to_edits_too(client):
    response = client.put("/api/scenario/keyframes?render=custom&freq=100",
                          json = _keyframes(client))
    assert response.get_json()["solve"]["frequency"] == 100.0


@pytest.mark.parametrize("query", [
    "render=custom",                    # custom needs freq
    "render=custom&freq=29",            # below 30 Hz
    "render=custom&freq=201",           # above the 200 Hz cap
    "freq=60",                          # freq without custom
    "render=fast&freq=60",
    "render=slow",                      # unknown mode
    "render=custom&freq=abc",
    "colour=red",                       # unknown parameter
])
def test_malformed_render_parameters_are_400(client, query):
    response = client.get(f"/api/scenario/solve?{query}")
    assert response.status_code == 400
    assert response.get_json()["error"] == "malformed_request"


# ─── Nothing open ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("method,path", [
    ("GET", "/api/scenario/solve"),
    ("PUT", "/api/scenario/keyframes"),
    ("PUT", "/api/scenario/settings"),
])
def test_nothing_open_is_409(tmp_path, method, path):
    client = create_app(workspace = tmp_path).test_client()
    body = None
    if path.endswith("keyframes"):
        body = {"position": {"t": [], "values": []},
                "attitude": {"t": [], "values": []}}
    if path.endswith("settings"):
        template_client = create_app(workspace = tmp_path).test_client()
        template_client.post("/api/scenario/new")
        body = _settings(template_client)
    response = client.open(path, method = method, json = body)
    assert response.status_code == 409
    assert response.get_json()["error"] == "no_document"


def test_the_sign_rule_itself():
    """
    emendo's attitude spline happens to emit continuous quaternions already, so
    no end-to-end case flips; the rule is tested directly, on a sequence that
    starts negative and jumps sign.
    """
    from emendo.studio._solve import _continuous

    q = np.array([[-1.0, 0.0, 0.0, 0.0],          # negative scalar at sample 0
                  [0.9, 0.0, 0.0, 0.436],
                  [-0.8, 0.0, 0.0, -0.6]])        # same rotation as +q: a jump
    out = _continuous(q)
    assert out[0, 0] > 0.0
    assert (np.einsum("ij,ij->i", out[1:], out[:-1]) >= 0.0).all()
    assert np.allclose(np.abs(out), np.abs(q))     # signs change, nothing else