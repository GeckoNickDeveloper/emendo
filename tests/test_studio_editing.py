"""
tests/test_studio_editing.py

The scenario's own endpoints (api v2 §6): the five narrow edits, and
GET /api/scenario/active/trajectory with render=fast and render=custom.

render=authored and the report live in test_studio_detail.py.

`integration`: needs the `studio` extra (Flask, pydantic).
"""

import json
import math

import numpy as np
import pytest

from emendo.sensors.generators import GeneratorRegistry
from emendo.studio import create_app
from emendo.studio import _templates
from emendo.studio._solve import MAX_FREQUENCY, MIN_FREQUENCY

pytestmark = pytest.mark.integration

EDITS = ("timelines", "generators", "limits", "location", "metadata")
# emendo's rule, read off the registry rather than written down here.
QUINTIC_KEYFRAMES = GeneratorRegistry.kinematic_class("quintic").minimum_keyframes(5)


@pytest.fixture
def client(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    client = create_app(workspace = workspace).test_client()
    client.post("/api/scenario/active/new")
    return client


@pytest.fixture
def clean(client):
    """An active scenario with nothing unsaved: what the no-op rule needs."""
    client.post("/api/scenario/active/save")
    return client


def _document(client):
    return client.get("/api/scenario/active").get_json()["document"]


def _timelines(client):
    """The active scenario's keyframes, in the request's shape — which is the
    document's own column shape (api v2 §6.1)."""
    authored = _document(client)["config"]["authored"]
    return {name: authored[name] for name in ("position", "attitude", "hard_iron")}


def _generators(client):
    config = _document(client)["config"]
    return {key: config[key] for key in ("kinematic", "attitude", "magnetic",
                                         "spline_order", "endpoint_conditions")}


def _location(client):
    authored = _document(client)["config"]["authored"]
    return {"anchor": authored["anchor"], "date": authored["date"]}


def _metadata(client):
    document = _document(client)
    return {key: document[key] for key in ("name", "description", "version",
                                           "derived_from")}


def _body(client, section):
    """The body that would leave `section` exactly as it is."""
    return {"timelines": _timelines, "generators": _generators,
            "limits": lambda c: _document(c)["limits"],
            "location": _location, "metadata": _metadata,
            "dipoles": lambda c: {"dipoles": []},
            "rest": lambda c: {"before": 0.0, "after": 0.0}}[section](client)


def _put(client, section, body = None, query = ""):
    return client.put(f"/api/scenario/active/{section}{query}",
                      json = _body(client, section) if body is None else body)


# ─── The trajectory ────────────────────────────────────────────────────────────

def test_the_template_solves_to_a_body_at_rest(client):
    trajectory = client.get("/api/scenario/active/trajectory").get_json()["trajectory"]
    assert np.allclose(trajectory["position"], 0.0)
    assert np.allclose(trajectory["attitude"], 0.0)
    assert np.allclose(trajectory["quaternion_body_to_world"], [1.0, 0.0, 0.0, 0.0])


def test_trajectory_shapes(client):
    trajectory = client.get("/api/scenario/active/trajectory").get_json()["trajectory"]
    n = len(trajectory["t"])
    assert np.shape(trajectory["position"]) == (n, 3)
    assert np.shape(trajectory["quaternion_body_to_world"]) == (n, 4)
    assert np.shape(trajectory["attitude"]) == (n, 3)
    assert np.allclose(
        np.linalg.norm(trajectory["quaternion_body_to_world"], axis = 1), 1.0)


def test_no_grid_step_exceeds_the_requested_rate(client):
    t = np.array(client.get("/api/scenario/active/trajectory?render=custom&freq=47")
                 .get_json()["trajectory"]["t"])
    assert np.diff(t).max() <= 1 / 47 + 1e-12


def test_the_trajectory_changes_nothing(client):
    before = client.get("/api/scenario/active").get_json()
    client.get("/api/scenario/active/trajectory?render=custom&freq=200")
    assert client.get("/api/scenario/active").get_json() == before


# ─── timelines ─────────────────────────────────────────────────────────────────

def test_moving_a_keyframe_moves_the_trajectory_through_it(client):
    timelines = _timelines(client)
    timelines["position"]["values"][1] = [5.0, -2.0, 1.0]
    response = client.put("/api/scenario/active/timelines", json = timelines)
    assert response.status_code == 200
    trajectory = response.get_json()["trajectory"]
    assert response.get_json()["unsaved"] is True

    # A spline passes through its keyframes; this one sits on the 30 Hz grid.
    t = np.array(trajectory["t"])
    i = int(np.argmin(abs(t - timelines["position"]["t"][1])))
    assert np.allclose(trajectory["position"][i], [5.0, -2.0, 1.0], atol = 1e-9)
    assert _document(client)["config"]["authored"]["position"]["values"][1] == \
        [5.0, -2.0, 1.0]


@pytest.mark.parametrize("axis,column", [("roll", 0), ("pitch", 1), ("yaw", 2)])
def test_attitude_triples_are_roll_pitch_yaw_both_ways(client, axis, column):
    """The request's and the response's triples are [roll, pitch, yaw]."""
    timelines = _timelines(client)
    angle = [0.0, 0.0, 0.0]
    angle[column] = 30.0
    timelines["attitude"]["values"] = [angle] * len(timelines["attitude"]["t"])
    trajectory = client.put("/api/scenario/active/timelines",
                            json = timelines).get_json()["trajectory"]
    assert np.allclose(np.array(trajectory["attitude"])[:, column], 30.0)
    assert np.allclose(np.delete(np.array(trajectory["attitude"]), column,
                                 axis = 1), 0.0)


def test_yaw_90_is_a_quarter_turn_about_up(client):
    timelines = _timelines(client)
    timelines["attitude"]["values"] = \
        [[0.0, 0.0, 90.0]] * len(timelines["attitude"]["t"])
    q = client.put("/api/scenario/active/timelines",
                   json = timelines).get_json()["trajectory"]["quaternion_body_to_world"]
    half = math.sqrt(0.5)
    assert np.allclose(q, [half, 0.0, 0.0, half])           # wxyz, body->world


def test_quaternions_never_jump_sign(client):
    """emendo's continuity rule: a full yaw turn crosses q -> -q territory."""
    timelines = _timelines(client)
    timelines["attitude"]["values"] = [[0.0, 0.0, yaw]
                                       for yaw in (0.0, 120.0, 240.0, 350.0)]
    q = np.array(client.put("/api/scenario/active/timelines", json = timelines)
                 .get_json()["trajectory"]["quaternion_body_to_world"])
    assert q[0, 0] >= 0.0
    assert (np.einsum("ij,ij->i", q[1:], q[:-1]) >= 0.0).all()


@pytest.mark.parametrize("break_it", [
    lambda k: k["position"]["t"].__setitem__(2, k["position"]["t"][1]),  # not increasing
    lambda k: k["position"]["t"].__setitem__(0, 0.5),                    # t[0] != 0
    lambda k: k["attitude"]["t"].__setitem__(-1, 99.0),                  # ends differ
    lambda k: [k["position"][key].pop() for key in ("t", "values")],     # too few
])
def test_timelines_emendo_rejects_are_422_and_change_nothing(client, break_it):
    before = client.get("/api/scenario/active").get_json()
    timelines = _timelines(client)
    break_it(timelines)
    response = client.put("/api/scenario/active/timelines", json = timelines)
    assert response.status_code == 422
    assert response.get_json()["error"] == "invalid_document"
    assert client.get("/api/scenario/active").get_json() == before


@pytest.mark.parametrize("break_it", [
    lambda k: k["position"]["values"].__setitem__(0, [1.0, 2.0]),    # not a triple
    lambda k: k.pop("attitude"),                                     # both required
    lambda k: k["position"].update(extra = 1),                       # unknown key
    lambda k: k["position"]["t"].pop(),                              # t, values unpaired
])
def test_malformed_timelines_are_400(client, break_it):
    timelines = _timelines(client)
    break_it(timelines)
    assert client.put("/api/scenario/active/timelines",
                      json = timelines).status_code == 400


# ─── generators ────────────────────────────────────────────────────────────────

def test_generators_return_a_trajectory(client):
    response = client.put("/api/scenario/active/generators",
                          json = _generators(client))
    assert response.status_code == 200
    assert set(response.get_json()) == {"trajectory", "unsaved"}


def test_an_unknown_selector_is_422_and_changes_nothing(client):
    before = client.get("/api/scenario/active").get_json()
    generators = _generators(client)
    generators["kinematic"] = "no-such-interpolant"
    assert client.put("/api/scenario/active/generators",
                      json = generators).status_code == 422
    assert client.get("/api/scenario/active").get_json() == before


def test_a_selector_needing_more_keyframes_is_422(client):
    """emendo's rule, not the server's: the template has cubic's minimum."""
    generators = _generators(client)
    generators["kinematic"] = "quintic"
    generators["spline_order"] = 5
    response = client.put("/api/scenario/active/generators", json = generators)
    assert response.status_code == 422
    assert "keyframe" in response.get_json()["detail"][0]["message"]


def test_the_generator_attitude_is_not_the_attitude_timeline(client):
    """Same word, two things (api v2 §7.1): this one is a selector."""
    document = _document(client)
    assert document["config"]["attitude"] == _templates.SCENARIO_ATTITUDE
    assert set(document["config"]["authored"]["attitude"]) == {"t", "values"}


# ─── limits ────────────────────────────────────────────────────────────────────

def test_limits_change_the_document_and_return_their_own_section(client):
    limits = _document(client)["limits"]
    limits["max_velocity"] = 12.5
    response = client.put("/api/scenario/active/limits", json = limits)
    assert response.status_code == 200
    assert set(response.get_json()) == {"limits", "unsaved"}
    assert response.get_json()["limits"]["max_velocity"] == 12.5
    assert _document(client)["limits"]["max_velocity"] == 12.5


def test_limits_return_no_trajectory(client):
    """They change flags and the report, not the trajectory (api v2 §6)."""
    assert "trajectory" not in _put(client, "limits").get_json()


def test_an_unset_limit_is_null_in_the_api_and_absent_from_the_file(client,
                                                                    tmp_path):
    limits = _document(client)["limits"]
    limits["max_velocity"] = 12.5
    client.put("/api/scenario/active/limits", json = limits)
    limits["max_velocity"] = None
    client.put("/api/scenario/active/limits", json = limits)
    assert _document(client)["limits"]["max_velocity"] is None
    client.post("/api/scenario/active/save")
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
    assert _put(client, "limits").status_code == 200


def test_limits_are_complete_not_partial(client):
    limits = _document(client)["limits"]
    del limits["max_jerk"]                          # null is fine, absent is not
    assert client.put("/api/scenario/active/limits", json = limits).status_code == 400


def test_a_zone_is_three_pairs(client):
    limits = _document(client)["limits"]
    limits["zone"] = {"x": [-10.0, 10.0], "y": [-10.0, 10.0], "z": [0.0, 5.0]}
    assert client.put("/api/scenario/active/limits", json = limits).status_code == 200
    assert _document(client)["limits"]["zone"]["z"] == [0.0, 5.0]


# ─── location ──────────────────────────────────────────────────────────────────

def test_location_changes_the_anchor_and_the_date(client):
    response = client.put("/api/scenario/active/location",
                          json = {"anchor": [45.5, 9.2, 120.0], "date": 2026.5})
    assert response.status_code == 200
    assert response.get_json()["location"] == {"anchor": [45.5, 9.2, 120.0],
                                               "date": 2026.5}
    authored = _document(client)["config"]["authored"]
    assert authored["anchor"] == [45.5, 9.2, 120.0] and authored["date"] == 2026.5


def test_location_changes_the_magnetic_field(client):
    """It is what gravity and the field are computed from (api v2 §6)."""
    client.post("/api/profile/active/new")
    def field():
        return client.get("/api/scenario/active/trajectory?render=authored") \
            .get_json()["trajectory"]["magnetic_field"][0]
    equator = field()
    client.put("/api/scenario/active/location",
               json = {"anchor": [70.0, 20.0, 0.0], "date": 2026.5})
    assert not np.allclose(equator, field())


def test_a_date_outside_the_model_window_is_422(client):
    response = client.put("/api/scenario/active/location",
                          json = {"anchor": [0.0, 0.0, 0.0], "date": 1850.0})
    assert response.status_code == 422
    assert response.get_json()["error"] == "invalid_document"


def test_an_anchor_that_is_not_a_triple_is_400(client):
    assert client.put("/api/scenario/active/location",
                      json = {"anchor": [0.0, 0.0], "date": 2026.5}).status_code == 400


# ─── metadata ──────────────────────────────────────────────────────────────────

def test_metadata_changes_the_document_and_returns_its_own_section(client):
    response = client.put("/api/scenario/active/metadata",
                          json = {"name": "figure_eight", "description": "a loop",
                                  "version": "2.0", "derived_from": "walk"})
    assert response.status_code == 200
    assert response.get_json()["metadata"] == {
        "name": "figure_eight", "description": "a loop", "version": "2.0",
        "derived_from": "walk"}
    assert _document(client)["name"] == "figure_eight"


def test_a_metadata_name_must_be_file_name_safe(client):
    """It is the file name the document will be saved under (api v2 §6.1)."""
    metadata = _metadata(client)
    metadata["name"] = "../escape"
    assert client.put("/api/scenario/active/metadata",
                      json = metadata).status_code == 400


def test_metadata_is_complete_not_partial(client):
    metadata = _metadata(client)
    del metadata["description"]
    assert client.put("/api/scenario/active/metadata",
                      json = metadata).status_code == 400


# ─── The no-op rule (divergence D-c) ───────────────────────────────────────────

@pytest.mark.parametrize("section", EDITS)
def test_an_edit_that_changes_nothing_leaves_unsaved_alone(clean, section):
    assert clean.get("/api/scenario/active").get_json()["unsaved"] is False
    assert _put(clean, section).get_json()["unsaved"] is False
    assert clean.get("/api/scenario/active").get_json()["unsaved"] is False


@pytest.mark.parametrize("section,change", [
    ("timelines", lambda b: b["position"]["values"].__setitem__(1, [1.0, 0.0, 0.0])),
    ("limits", lambda b: b.update(max_velocity = 9.0)),
    ("location", lambda b: b.update(date = 2026.25)),
    ("metadata", lambda b: b.update(description = "changed")),
])
def test_a_real_edit_marks_the_document_unsaved(clean, section, change):
    body = _body(clean, section)
    change(body)
    response = _put(clean, section, body)
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["unsaved"] is True


def test_switching_the_kinematic_generator_marks_unsaved(clean):
    """cubic offers one order and one endpoint condition, so the only real
    generators edit is the selector itself — which needs more keyframes."""
    minimum = QUINTIC_KEYFRAMES
    duration = _templates.SCENARIO_DURATION
    t = [duration * i / (minimum - 1) for i in range(minimum)]
    rest = [[0.0, 0.0, 0.0] for _ in t]
    assert clean.put("/api/scenario/active/timelines",
                     json = {"position": {"t": t, "values": rest},
                             "attitude": {"t": t, "values": rest},
                             "hard_iron": None}).status_code == 200
    clean.post("/api/scenario/active/save")

    generators = _generators(clean)
    generators.update(kinematic = "quintic", spline_order = 5)
    response = clean.put("/api/scenario/active/generators", json = generators)
    assert response.status_code == 200, response.get_json()
    assert response.get_json()["unsaved"] is True


# ─── Render parameters ─────────────────────────────────────────────────────────

def test_custom_frequency(client):
    trajectory = client.get("/api/scenario/active/trajectory?render=custom&freq=60") \
        .get_json()["trajectory"]
    assert trajectory["render"] == "custom" and trajectory["frequency"] == 60.0
    assert len(trajectory["t"]) == math.ceil(_templates.SCENARIO_DURATION * 60) + 1


@pytest.mark.parametrize("section", ["timelines", "generators"])
def test_render_applies_to_the_edits_that_draw(client, section):
    response = _put(client, section, query = "?render=custom&freq=100")
    assert response.get_json()["trajectory"]["frequency"] == 100.0


@pytest.mark.parametrize("query", [
    "render=custom",                    # custom needs freq
    f"render=custom&freq={MIN_FREQUENCY - 1:g}",    # below the range
    f"render=custom&freq={MAX_FREQUENCY + 1:g}",    # above the range
    "freq=60",                          # freq without custom
    "render=fast&freq=60",
    "render=slow",                      # unknown mode
    "render=custom&freq=abc",
    "colour=red",                       # unknown parameter
])
def test_malformed_render_parameters_are_400(client, query):
    response = client.get(f"/api/scenario/active/trajectory?{query}")
    assert response.status_code == 400
    assert response.get_json()["error"] == "malformed_request"


@pytest.mark.parametrize("section", ["limits", "location", "metadata"])
def test_the_edits_that_do_not_draw_take_no_query(client, section):
    """An unknown key in a query is a 400, the same as in a body (api v2 §1)."""
    response = _put(client, section, query = "?render=fast")
    assert response.status_code == 400
    assert response.get_json()["error"] == "malformed_request"


# ─── Nothing active ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("method,path", [
    ("GET", "/api/scenario/active/trajectory"),
    ("PUT", "/api/scenario/active/timelines"),
    ("PUT", "/api/scenario/active/generators"),
    ("PUT", "/api/scenario/active/limits"),
    ("PUT", "/api/scenario/active/location"),
    ("PUT", "/api/scenario/active/metadata"),
    ("PUT", "/api/scenario/active/dipoles"),
    ("PUT", "/api/scenario/active/rest"),
])
def test_nothing_active_is_409(tmp_path, client, method, path):
    """The body is well formed; it is the missing document that refuses it."""
    section = path.rsplit("/", 1)[-1]
    body = None if method == "GET" else _body(client, section)
    empty = create_app(workspace = tmp_path / "empty").test_client()
    response = empty.open(path, method = method, json = body)
    assert response.status_code == 409
    assert response.get_json()["error"] == "no_document"



# ─── Hard iron: the third timeline ────────────────────────────────────────────

def _with_hard_iron(client):
    timelines = _timelines(client)
    end = timelines["position"]["t"][-1]
    timelines["hard_iron"] = {"t": [0.0, end],
                              "values": [[0.0, 0.0, 0.0], [20.0, 0.0, -5.0]]}
    return timelines


def test_a_document_without_hard_iron_shows_null(client):
    assert _document(client)["config"]["authored"]["hard_iron"] is None


def test_hard_iron_is_edited_with_the_timelines(client):
    timelines = _with_hard_iron(client)
    assert client.put("/api/scenario/active/timelines",
                      json = timelines).status_code == 200
    assert _document(client)["config"]["authored"]["hard_iron"] == \
        timelines["hard_iron"]


def test_a_null_hard_iron_removes_it(client):
    client.put("/api/scenario/active/timelines", json = _with_hard_iron(client))
    timelines = _timelines(client)
    timelines["hard_iron"] = None
    assert client.put("/api/scenario/active/timelines",
                      json = timelines).status_code == 200
    assert _document(client)["config"]["authored"]["hard_iron"] is None


def test_a_duration_change_moves_all_three_in_one_edit(client):
    client.put("/api/scenario/active/timelines", json = _with_hard_iron(client))
    timelines = _timelines(client)
    for name in ("position", "attitude", "hard_iron"):
        timelines[name]["t"][-1] = 12.0
    assert client.put("/api/scenario/active/timelines",
                      json = timelines).status_code == 200
    assert _document(client)["config"]["authored"]["hard_iron"]["t"][-1] == 12.0


def test_a_hard_iron_that_ends_early_is_422(client):
    timelines = _with_hard_iron(client)
    timelines["hard_iron"]["t"][-1] = 1.0
    response = client.put("/api/scenario/active/timelines", json = timelines)
    assert response.status_code == 422
    assert _document(client)["config"]["authored"]["hard_iron"] is None


def test_the_hard_iron_key_is_required(client):
    timelines = _timelines(client)
    del timelines["hard_iron"]
    assert client.put("/api/scenario/active/timelines",
                      json = timelines).status_code == 400



# ─── Dipoles ──────────────────────────────────────────────────────────────────

MAGNET = {"centre": [0.1, 0.0, 0.0], "heading": 90.0, "dip": 0.0,
          "diameter": 0.02, "length": 0.1, "intensity": 2.0e5, "enabled": True}


def test_a_document_without_dipoles_shows_null(client):
    assert _document(client)["config"]["authored"]["dipoles"] is None


def test_dipoles_are_stored_and_returned(client):
    response = client.put("/api/scenario/active/dipoles", json = {"dipoles": [MAGNET]})
    assert response.status_code == 200
    assert response.get_json() == {"dipoles": [MAGNET], "unsaved": True}
    assert _document(client)["config"]["authored"]["dipoles"] == [MAGNET]


def test_an_empty_list_removes_them(client):
    client.put("/api/scenario/active/dipoles", json = {"dipoles": [MAGNET]})
    response = client.put("/api/scenario/active/dipoles", json = {"dipoles": []})
    assert response.get_json()["dipoles"] is None
    assert _document(client)["config"]["authored"]["dipoles"] is None


def test_dipoles_disturb_the_authored_field(client):
    client.post("/api/profile/active/new")
    def field():
        return client.get("/api/scenario/active/trajectory?render=authored") \
            .get_json()["trajectory"]["magnetic_field"][0]
    undisturbed = field()
    client.put("/api/scenario/active/dipoles", json = {"dipoles": [MAGNET]})
    assert not np.allclose(undisturbed, field())


def test_a_dipole_over_ten_metres_is_422(client):
    oversized = dict(MAGNET, length = 10.5)
    response = client.put("/api/scenario/active/dipoles",
                          json = {"dipoles": [oversized]})
    assert response.status_code == 422
    assert _document(client)["config"]["authored"]["dipoles"] is None

@pytest.mark.parametrize("field, value, path", [
    ("heading", 360.0, "config.authored.dipoles.1.heading"),
    ("length", 10.5, "config.authored.dipoles.1.length"),
    ("centre", [999.99, 0.0, 0.0], "config.authored.dipoles.1"),  # a face is out
])
def test_a_refused_dipole_names_its_field(client, field, value, path):
    response = client.put("/api/scenario/active/dipoles",
                          json = {"dipoles": [MAGNET, dict(MAGNET, **{field: value})]})
    assert response.status_code == 422
    assert [finding["path"] for finding in response.get_json()["detail"]] == [path]

@pytest.mark.parametrize("body", [
    {"dipoles": [dict(MAGNET, centre = [0.0, 0.0])]},             # two values
    {"dipoles": [dict(MAGNET, poles = [[0.0, 0.0, 0.0]] * 2)]},   # v1.1.0 key
    {"dipoles": [dict(MAGNET, colour = "red")]},                  # unknown key
    {"dipoles": None},                                            # [] removes
    {},
])
def test_malformed_dipoles_are_400(client, body):
    assert client.put("/api/scenario/active/dipoles", json = body).status_code == 400



# ─── C5: rests ────────────────────────────────────────────────────────────────

def _ready_for_rest(client):
    """quintic + clamped_spline, with enough position keyframes for quintic."""
    duration = _templates.SCENARIO_DURATION
    t = [duration * i / (QUINTIC_KEYFRAMES - 1) for i in range(QUINTIC_KEYFRAMES)]
    values = [[2.0 * i, 0.0, 0.0] for i in range(QUINTIC_KEYFRAMES)]
    client.put("/api/scenario/active/timelines",
               json = {"position": {"t": t, "values": values},
                       "attitude": {"t": t, "values": [[0.0, 0.0, 10.0 * i]
                                                       for i in range(len(t))]},
                       "hard_iron": None})
    generators = _generators(client)
    generators.update(kinematic = "quintic", spline_order = 5,
                      attitude = "clamped_spline")
    assert client.put("/api/scenario/active/generators",
                      json = generators).status_code == 200
    return duration


def test_a_document_without_a_rest_shows_null(client):
    assert _document(client)["config"]["authored"]["rest"] is None


def test_a_rest_lengthens_the_trajectory(client):
    duration = _ready_for_rest(client)
    response = client.put("/api/scenario/active/rest",
                          json = {"before": 3.0, "after": 2.0})
    assert response.status_code == 200
    assert response.get_json()["trajectory"]["t"][-1] == duration + 5.0
    assert _document(client)["config"]["authored"]["rest"] == \
        {"before": 3.0, "after": 2.0}


def test_zero_rests_remove_it(client):
    _ready_for_rest(client)
    client.put("/api/scenario/active/rest", json = {"before": 3.0, "after": 0.0})
    client.put("/api/scenario/active/rest", json = {"before": 0.0, "after": 0.0})
    assert _document(client)["config"]["authored"]["rest"] is None


def test_a_rest_with_generators_that_do_not_stop_is_422(client):
    response = client.put("/api/scenario/active/rest",
                          json = {"before": 3.0, "after": 0.0})
    assert response.status_code == 422
    [finding] = response.get_json()["detail"]
    assert finding["path"] is None                 # not located yet
    assert "stops at its ends" in finding["message"]
    assert _document(client)["config"]["authored"]["rest"] is None


def test_the_authored_render_reports_rest_stillness(client):
    client.post("/api/profile/active/new")
    _ready_for_rest(client)
    trajectory = client.put("/api/scenario/active/rest?render=authored",
                            json = {"before": 3.0, "after": 2.0}) \
        .get_json()["trajectory"]
    zero = {"peak_angular_rate": 0.0, "peak_acceleration": 0.0}
    assert trajectory["rest_stillness"] == {"before": {"seconds": 3.0, **zero},
                                            "after": {"seconds": 2.0, **zero}}


def test_without_a_rest_the_stillness_is_null(client):
    client.post("/api/profile/active/new")
    trajectory = client.get("/api/scenario/active/trajectory?render=authored") \
        .get_json()["trajectory"]
    assert trajectory["rest_stillness"] is None


@pytest.mark.parametrize("body", [{"before": 3.0}, {"before": 3.0, "after": 0.0,
                                                    "during": 1.0}, {}])
def test_malformed_rests_are_400(client, body):
    assert client.put("/api/scenario/active/rest", json = body).status_code == 400
    


# ─── C13: reduced and windowed drawings ───────────────────────────────────────

def _draw(client, query = ""):
    response = client.get(f"/api/scenario/active/trajectory?{query}")
    assert response.status_code == 200, response.get_json()
    return response.get_json()["trajectory"]


def test_a_cap_reduces_the_whole_run_to_that_many_points(client):
    full = _draw(client)
    capped = _draw(client, "max_samples=50")
    assert len(capped["t"]) == 50
    assert capped["t"][0] == full["t"][0] and capped["t"][-1] == full["t"][-1]
    assert capped["frequency"] == pytest.approx(49 / full["t"][-1])
    assert any("reduced" in warning for warning in capped["warnings"])


def test_a_cap_never_adds_points(client):
    full = _draw(client)
    assert _draw(client, "max_samples=100000") == full


def test_a_window_keeps_the_render_grids_own_points(client):
    full = _draw(client)
    window = _draw(client, "t_from=2&t_to=4")
    inside = [i for i, t in enumerate(full["t"]) if 2 - 1e-9 <= t <= 4 + 1e-9]
    assert window["t"] == [full["t"][i] for i in inside]
    assert window["position"] == [full["position"][i] for i in inside]
    assert window["frequency"] == full["frequency"]


def test_windows_stitch_into_the_whole(client):
    full = _draw(client)
    end = full["t"][-1]
    first = _draw(client, f"t_to={end / 2}")
    second = _draw(client, f"t_from={end / 2}")
    assert first["t"][-1] == second["t"][0]
    assert first["t"] + second["t"][1:] == full["t"]


def test_a_window_is_clipped_to_the_run(client):
    full = _draw(client)
    assert _draw(client, "t_from=0&t_to=1000")["t"] == full["t"]


def test_a_window_and_a_cap_combine(client):
    window = _draw(client, "t_from=1&t_to=9&max_samples=10")
    assert len(window["t"]) == 10
    assert window["t"][0] == pytest.approx(1.0) and window["t"][-1] == pytest.approx(9.0)


def test_a_window_between_two_samples_is_empty(client):
    full = _draw(client)
    between = (full["t"][-2] + full["t"][-1]) / 2
    empty = _draw(client, f"t_from={between}&t_to={between + 1e-4}")
    assert empty["t"] == [] and empty["position"] == []
    assert any("holds no sample" in warning for warning in empty["warnings"])


def test_an_authored_window_carries_matching_flags(client):
    client.post("/api/profile/active/new")
    window = _draw(client, "render=authored&t_from=1&t_to=3&max_samples=20")
    assert len(window["flags"]) == len(window["t"]) == 20
    assert len(window["magnetic_field"]) == 20


def test_edits_take_the_same_query(client):
    response = client.put("/api/scenario/active/timelines?max_samples=12",
                          json = _timelines(client))
    assert response.status_code == 200
    assert len(response.get_json()["trajectory"]["t"]) == 12


@pytest.mark.parametrize("query", ["max_samples=10", "t_from=1", "t_to=2"])
def test_the_report_refuses_a_window_or_a_cap(client, query):
    response = client.get(f"/api/scenario/active/report?{query}")
    assert response.status_code == 400


@pytest.mark.parametrize("query", ["max_samples=1", "max_samples=100001",
                                   "t_from=-1", "t_to=0", "t_from=3&t_to=2",
                                   "max_samples=ten"])
def test_malformed_drawing_queries_are_400(client, query):
    response = client.get(f"/api/scenario/active/trajectory?{query}")
    assert response.status_code == 400
    assert response.get_json()["error"] == "malformed_request"
    


# ─── C13: the anchor field's elements ─────────────────────────────────────────

FIELD_KEYS = {"strength", "declination", "dip", "blackout", "caution"}


def test_a_location_edit_returns_the_field(client):
    response = client.put("/api/scenario/active/location",
                          json = {"anchor": [41.9, 12.5, 0.0], "date": 2026.5})
    assert response.status_code == 200
    field = response.get_json()["field"]
    assert set(field) == FIELD_KEYS
    assert 50.0 < field["dip"] < 65.0                       # degrees
    assert 0.0 < field["declination"] < 10.0
    assert field["blackout"] is False


def test_the_field_follows_the_location(client):
    rome = client.put("/api/scenario/active/location",
                      json = {"anchor": [41.9, 12.5, 0.0], "date": 2026.5})
    sydney = client.put("/api/scenario/active/location",
                        json = {"anchor": [-33.9, 151.2, 0.0], "date": 2026.5})
    assert rome.get_json()["field"]["dip"] > 0.0             # north: field dips down
    assert sydney.get_json()["field"]["dip"] < 0.0           # south: it points up


def test_the_field_can_be_read_without_an_edit(client):
    edited = client.put("/api/scenario/active/location",
                        json = {"anchor": [41.9, 12.5, 0.0], "date": 2026.5})
    response = client.get("/api/scenario/active/field")
    assert response.status_code == 200
    assert response.get_json() == {"field": edited.get_json()["field"]}


def test_dipoles_never_move_the_field(client):
    before = client.get("/api/scenario/active/field").get_json()
    client.put("/api/scenario/active/dipoles", json = {"dipoles": [MAGNET]})
    assert client.get("/api/scenario/active/field").get_json() == before


def test_the_field_needs_an_active_scenario(tmp_path):
    empty = create_app(workspace = tmp_path / "empty").test_client()
    response = empty.get("/api/scenario/active/field")
    assert response.status_code == 409
    assert response.get_json()["error"] == "no_document"


def test_the_field_takes_no_query(client):
    assert client.get("/api/scenario/active/field?render=fast").status_code == 400
    

# ─── Field lines (v1.2.0) ──────────────────────────────────────────────────────

LINES = "/api/scenario/active/field/lines"
QUERY = "?reach=1&lines=4&sections=1"


def test_field_lines_follow_the_stored_dipoles(client):
    assert client.get(LINES + QUERY).get_json() == {"lines": []}
    client.put("/api/scenario/active/dipoles", json = {"dipoles": [MAGNET]})
    lines = client.get(LINES + QUERY).get_json()["lines"]
    assert len(lines) == 4
    for line in lines:
        assert set(line) == {"dipole", "ends", "points", "strength"}
        assert line["dipole"] == 0
        assert line["ends"] == ["dipole", "dipole"]
        assert len(line["points"]) == len(line["strength"]) > 2
        assert all(len(point) == 3 for point in line["points"])


def test_disabled_dipoles_draw_no_lines(client):
    client.put("/api/scenario/active/dipoles",
               json = {"dipoles": [dict(MAGNET, enabled = False)]})
    assert client.get(LINES + QUERY).get_json() == {"lines": []}


def test_field_lines_change_nothing(client):
    client.put("/api/scenario/active/dipoles", json = {"dipoles": [MAGNET]})
    before = client.get("/api/scenario/active").get_json()
    client.get(LINES + QUERY)
    assert client.get("/api/scenario/active").get_json() == before


@pytest.mark.parametrize("query", [
    "",                                           # all three are required
    "?reach=1&lines=4",
    "?reach=0.001&lines=4&sections=1",            # reach below its range
    "?reach=101&lines=4&sections=1",
    "?reach=1&lines=5&sections=1",                # not one of the choices
    "?reach=1&lines=4&sections=4",
    "?reach=1&lines=4&sections=1&render=fast",    # an unknown key
])
def test_a_malformed_field_lines_query_is_400(client, query):
    response = client.get(LINES + query)
    assert response.status_code == 400
    assert response.get_json()["error"] == "malformed_request"


def test_field_lines_need_an_active_scenario(tmp_path):
    empty = create_app(workspace = tmp_path / "empty").test_client()
    response = empty.get(LINES + QUERY)
    assert response.status_code == 409
    assert response.get_json()["error"] == "no_document"