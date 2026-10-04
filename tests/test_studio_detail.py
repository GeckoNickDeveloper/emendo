"""
tests/test_studio_detail.py

render=authored (the open profile's rate, clipped into 30-200 Hz, every
channel, per-sample violation flags) and GET /api/scenario/report.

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

pytestmark = pytest.mark.integration

DURATION = _templates.SCENARIO_DURATION


@pytest.fixture
def client(tmp_path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    client = create_app(workspace = workspace).test_client()
    client.post("/api/scenario/new")
    return client


@pytest.fixture
def both(client):
    """A scenario and a profile open: what render=authored needs."""
    client.post("/api/profile/new")
    return client


def _set_profile_rate(client, frequency):
    document = client.get("/api/profile").get_json()["document"]
    document["config"]["sampling"]["frequency"] = frequency
    assert client.put("/api/profile", json = document).status_code == 200


def _moving(client, max_velocity = None):
    """Straight line along east, 30 m per keyframe interval, plus a yaw ramp."""
    document = client.get("/api/scenario").get_json()["document"]
    authored = document["config"]["authored"]
    keyframes = {
        "position": [{"t": t, "values": [30.0 * i, 0.0, 0.0]}
                     for i, t in enumerate(authored["position"]["t"])],
        "attitude": [{"t": t, "values": [0.0, 0.0, 20.0 * i]}
                     for i, t in enumerate(authored["attitude"]["t"])],
    }
    assert client.put("/api/scenario/keyframes", json = keyframes).status_code == 200
    if max_velocity is not None:
        document = client.get("/api/scenario").get_json()["document"]
        config = document["config"]
        limits = {key: None for key in ("max_velocity", "max_acceleration",
                                        "max_lateral_acceleration", "max_jerk",
                                        "max_angular_rate", "zone")}
        limits.update(enforce = "warn", max_velocity = max_velocity)
        settings = {
            "name": document["name"], "description": "", "version": "",
            "derived_from": "", "anchor": config["authored"]["anchor"],
            "date": config["authored"]["date"], "kinematic": config["kinematic"],
            "attitude": config["attitude"], "magnetic": config["magnetic"],
            "spline_order": config["spline_order"],
            "endpoint_conditions": config["endpoint_conditions"], "limits": limits,
        }
        assert client.put("/api/scenario/settings", json = settings).status_code == 200


def _generator(client):
    document = client.get("/api/scenario").get_json()["document"]
    return Generator(ScenarioSerializer.from_dict(document).config)


# ─── render=authored ───────────────────────────────────────────────────────────

def test_authored_needs_an_open_profile(client):
    response = client.get("/api/scenario/solve?render=authored")
    assert response.status_code == 409
    assert response.get_json()["error"] == "no_document"
    assert "profile" in response.get_json()["detail"]


def test_authored_uses_the_profiles_output_rate(both):
    solve = both.get("/api/scenario/solve?render=authored").get_json()
    assert solve["frequency"] == _templates.PROFILE_FREQUENCY
    assert solve["warnings"] == []
    assert len(solve["t"]) == math.ceil(DURATION * _templates.PROFILE_FREQUENCY) + 1


@pytest.mark.parametrize("profile_rate,used", [(400.0, 200.0), (10.0, 30.0)])
def test_authored_clips_into_30_200_with_a_warning(both, profile_rate, used):
    _set_profile_rate(both, profile_rate)
    solve = both.get("/api/scenario/solve?render=authored").get_json()
    assert solve["frequency"] == used
    assert len(solve["warnings"]) == 1
    assert f"{profile_rate:g} Hz" in solve["warnings"][0]
    assert f"{used:g} Hz" in solve["warnings"][0]


def test_authored_carries_every_channel_with_units(both):
    solve = both.get("/api/scenario/solve?render=authored").get_json()
    n = len(solve["t"])
    for channel in ("position", "attitude", "velocity", "acceleration", "jerk",
                    "angular_rate", "magnetic_field"):
        assert np.shape(solve[channel]) == (n, 3), channel
        assert channel in solve["units"]
    assert np.shape(solve["flags"]) == (n,)
    assert solve["units"]["attitude"] == "deg"
    assert solve["units"]["angular_rate"] == "deg/s"


def test_fast_and_custom_stay_lean(both):
    for query in ("", "?render=custom&freq=60"):
        solve = both.get(f"/api/scenario/solve{query}").get_json()
        assert solve["warnings"] == []
        assert not {"velocity", "flags", "units"} & set(solve)


def test_angular_rate_is_world_frame_in_degrees_per_second(both):
    _moving(both)
    solve = both.get("/api/scenario/solve?render=authored").get_json()
    expected = np.degrees(_generator(both).angular_rate_world(np.array(solve["t"])))
    assert np.allclose(solve["angular_rate"], expected)


def test_flag_bits_are_emendos(both):
    bits = both.get("/api/scenario/solve?render=authored").get_json()["flag_bits"]
    assert bits == {"speed": 1, "accel": 2, "lateral": 4, "jerk": 8, "volume": 32}


def test_speed_flags_mark_exactly_the_samples_over_the_limit(both):
    _moving(both, max_velocity = 10.0)
    solve = both.get("/api/scenario/solve?render=authored").get_json()
    speed = np.linalg.norm(solve["velocity"], axis = 1)
    flagged = (np.array(solve["flags"]) & solve["flag_bits"]["speed"]) != 0
    assert flagged.any() and not flagged.all()
    assert (flagged == (speed > 10.0)).all()


def test_authored_works_on_edits_too(both):
    document = both.get("/api/scenario").get_json()["document"]
    authored = document["config"]["authored"]
    keyframes = {name: [{"t": t, "values": v} for t, v in
                        zip(authored[name]["t"], authored[name]["values"])]
                 for name in ("position", "attitude")}
    response = both.put("/api/scenario/keyframes?render=authored", json = keyframes)
    assert response.status_code == 200
    assert "flags" in response.get_json()["solve"]


# ─── GET /api/scenario/report ──────────────────────────────────────────────────

def test_report_tiers_follow_the_render_mode(both):
    live, authoritative = enumerations.Tiers.LEVELS
    fast = both.get("/api/scenario/report").get_json()
    assert fast["tier"] == live and fast["grid_rate"] == 30.0
    exact = both.get("/api/scenario/report?render=authored").get_json()
    assert exact["tier"] == authoritative
    assert exact["grid_rate"] == _templates.PROFILE_FREQUENCY


def test_report_spans_are_exact_and_grid_independent(both):
    _moving(both, max_velocity = 10.0)
    coarse = both.get("/api/scenario/report").get_json()
    fine = both.get("/api/scenario/report?render=custom&freq=200").get_json()
    assert coarse["violated"] and "speed" in coarse["names"]
    assert coarse["spans"]["speed"] == fine["spans"]["speed"]   # exact, not sampled
    assert coarse["counts"]["speed"] < fine["counts"]["speed"]  # sampled, grid-bound


def test_a_scenario_at_rest_violates_nothing(both):
    report = both.get("/api/scenario/report").get_json()
    assert report["violated"] is False


def test_report_changes_nothing(both):
    before = both.get("/api/scenario").get_json()
    both.get("/api/scenario/report?render=authored")
    assert both.get("/api/scenario").get_json() == before


def test_report_errors(tmp_path, both):
    nothing = create_app(workspace = tmp_path).test_client()
    assert nothing.get("/api/scenario/report").status_code == 409
    scenario_only = create_app(workspace = tmp_path).test_client()
    scenario_only.post("/api/scenario/new")
    assert scenario_only.get("/api/scenario/report?render=authored").status_code == 409
    assert both.get("/api/scenario/report?render=slow").status_code == 400