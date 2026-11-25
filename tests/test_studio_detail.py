"""
tests/test_studio_detail.py

render=authored (the active profile's rate, clipped into 30-200 Hz, every
channel, per-sample violation flags) and GET /api/scenario/active/report.

`integration`: needs the `studio` extra (Flask, pydantic).
"""

import math

import numpy as np
import pytest

from emendo.constants import enumerations
from emendo.scenarios import ScenarioSerializer
from emendo.sensors.generators import Generator
from emendo.studio import create_app
from emendo.studio import _templates

from emendo.studio._solve import MAX_FREQUENCY, MIN_FREQUENCY

pytestmark = pytest.mark.integration

DURATION = _templates.SCENARIO_DURATION


@pytest.fixture
def client(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    client = create_app(workspace = workspace).test_client()
    client.post("/api/scenario/active/new")
    return client


@pytest.fixture
def both(client):
    """A scenario and a profile active: what render=authored needs."""
    client.post("/api/profile/active/new")
    return client


def _trajectory(client, query = ""):
    return client.get(f"/api/scenario/active/trajectory{query}") \
        .get_json()["trajectory"]


def _set_profile_rate(client, frequency):
    document = client.get("/api/profile/active").get_json()["document"]
    document["config"]["sampling"]["frequency"] = frequency
    assert client.put("/api/profile/active", json = document).status_code == 200


def _moving(client, max_velocity = None):
    """Straight line along east, 30 m per keyframe interval, plus a yaw ramp."""
    authored = client.get("/api/scenario/active").get_json()["document"] \
        ["config"]["authored"]
    count = len(authored["position"]["t"])
    timelines = {
        "position": {"t": authored["position"]["t"],
                     "values": [[30.0 * i, 0.0, 0.0] for i in range(count)]},
        "attitude": {"t": authored["attitude"]["t"],
                     "values": [[0.0, 0.0, 20.0 * i] for i in range(count)]},
        "hard_iron": None,
    }
    assert client.put("/api/scenario/active/timelines",
                      json = timelines).status_code == 200
    if max_velocity is not None:
        limits = client.get("/api/scenario/active").get_json()["document"]["limits"]
        limits["max_velocity"] = max_velocity
        assert client.put("/api/scenario/active/limits",
                          json = limits).status_code == 200


def _generator(client):
    document = client.get("/api/scenario/active").get_json()["document"]
    return Generator(ScenarioSerializer.from_dict(document).config)


# ─── render=authored ───────────────────────────────────────────────────────────

def test_authored_needs_an_active_profile(client):
    response = client.get("/api/scenario/active/trajectory?render=authored")
    assert response.status_code == 409
    assert response.get_json()["error"] == "no_document"
    assert "profile" in response.get_json()["detail"]


def test_authored_uses_the_profiles_output_rate(both):
    trajectory = _trajectory(both, "?render=authored")
    assert trajectory["frequency"] == _templates.PROFILE_FREQUENCY
    assert trajectory["warnings"] == []
    assert len(trajectory["t"]) == \
        math.ceil(DURATION * _templates.PROFILE_FREQUENCY) + 1


def test_authored_reads_the_profiles_unsaved_edits(both):
    """The working copy, not the file (api v2 §8.1)."""
    _set_profile_rate(both, 150.0)
    assert both.get("/api/profile/active").get_json()["unsaved"] is True
    assert _trajectory(both, "?render=authored")["frequency"] == 150.0


@pytest.mark.parametrize("profile_rate,used", [
    (2.0 * MAX_FREQUENCY, MAX_FREQUENCY), (MIN_FREQUENCY / 2.0, MIN_FREQUENCY)])
def test_authored_clips_into_the_render_range_with_a_warning(both, profile_rate,
                                                             used):
    _set_profile_rate(both, profile_rate)
    trajectory = _trajectory(both, "?render=authored")
    assert trajectory["frequency"] == used
    assert len(trajectory["warnings"]) == 1
    assert f"{profile_rate:g} Hz" in trajectory["warnings"][0]
    assert f"{used:g} Hz" in trajectory["warnings"][0]


def test_authored_carries_every_channel_with_units(both):
    trajectory = _trajectory(both, "?render=authored")
    n = len(trajectory["t"])
    for channel in ("position", "attitude", "velocity", "acceleration", "jerk",
                    "angular_rate", "magnetic_field"):
        assert np.shape(trajectory[channel]) == (n, 3), channel
        assert channel in trajectory["units"]
    assert np.shape(trajectory["flags"]) == (n,)
    assert trajectory["units"]["attitude"] == "deg"
    assert trajectory["units"]["angular_rate"] == "deg/s"


def test_fast_and_custom_stay_lean(both):
    for query in ("", "?render=custom&freq=60"):
        trajectory = _trajectory(both, query)
        assert trajectory["warnings"] == []
        assert not {"velocity", "flags", "units"} & set(trajectory)


def test_angular_rate_is_world_frame_in_degrees_per_second(both):
    _moving(both)
    trajectory = _trajectory(both, "?render=authored")
    expected = np.degrees(
        _generator(both).angular_rate_world(np.array(trajectory["t"])))
    assert np.allclose(trajectory["angular_rate"], expected)


def test_flag_bits_are_emendos(both):
    bits = _trajectory(both, "?render=authored")["flag_bits"]
    assert bits == {"speed": 1, "accel": 2, "lateral": 4, "jerk": 8, "rate": 16,
                    "volume": 32}


def test_speed_flags_mark_exactly_the_samples_over_the_limit(both):
    _moving(both, max_velocity = 10.0)
    trajectory = _trajectory(both, "?render=authored")
    speed = np.linalg.norm(trajectory["velocity"], axis = 1)
    flagged = (np.array(trajectory["flags"]) & trajectory["flag_bits"]["speed"]) != 0
    assert flagged.any() and not flagged.all()
    assert (flagged == (speed > 10.0)).all()


def test_authored_works_on_edits_too(both):
    authored = both.get("/api/scenario/active").get_json()["document"] \
        ["config"]["authored"]
    timelines = {name: authored[name]
                 for name in ("position", "attitude", "hard_iron")}
    response = both.put("/api/scenario/active/timelines?render=authored",
                        json = timelines)
    assert response.status_code == 200
    assert "flags" in response.get_json()["trajectory"]


# ─── GET /api/scenario/active/report ───────────────────────────────────────────

def _report(client, query = ""):
    return client.get(f"/api/scenario/active/report{query}").get_json()


def test_report_tiers_follow_the_render_mode(both):
    live, authoritative = enumerations.Tiers.LEVELS
    fast = _report(both)
    assert fast["tier"] == live and fast["grid_rate"] == 30.0
    exact = _report(both, "?render=authored")
    assert exact["tier"] == authoritative
    assert exact["grid_rate"] == _templates.PROFILE_FREQUENCY


def test_report_spans_are_exact_and_grid_independent(both):
    _moving(both, max_velocity = 10.0)
    coarse = _report(both)
    fine = _report(both, "?render=custom&freq=200")
    assert coarse["violated"] and "speed" in coarse["names"]
    assert coarse["spans"]["speed"] == fine["spans"]["speed"]   # exact, not sampled
    assert coarse["counts"]["speed"] < fine["counts"]["speed"]  # sampled, grid-bound


def test_a_scenario_at_rest_violates_nothing(both):
    assert _report(both)["violated"] is False


def test_report_changes_nothing(both):
    before = both.get("/api/scenario/active").get_json()
    _report(both, "?render=authored")
    assert both.get("/api/scenario/active").get_json() == before


def test_report_errors(tmp_path, both):
    nothing = create_app(workspace = tmp_path).test_client()
    assert nothing.get("/api/scenario/active/report").status_code == 409
    scenario_only = create_app(workspace = tmp_path).test_client()
    scenario_only.post("/api/scenario/active/new")
    assert scenario_only.get("/api/scenario/active/report?render=authored") \
        .status_code == 409
    assert both.get("/api/scenario/active/report?render=slow").status_code == 400