"""
The estimator interface (§12): BaseEstimator and Environment, v1.3.0.

emendo ships no filter, so this file tests the CONTRACT a filter is written
against: what a class must declare, what is refused when it is defined, and
what is refused when it is instantiated. Running filters is the harness's
business and is tested with it (emendo.bench).

DEFINITION-TIME REFUSALS ARE THE POINT. A SKIPPABLE outside USES, or a
WARM_START without a start_warm, is a bug in the filter; catching it at
`class ...:` means it never reaches a report.
"""

import numpy as np
import pytest

import emendo.ahrs as ahrs
from emendo.ahrs import BaseEstimator, Environment
from emendo.constants import conventions, enumerations
from emendo.errors import ConfigurationError

FIELD = [0.0, 22.0, -41.0]          # ENU µT, roughly mid-latitude north


class Integrator(BaseEstimator):
    """The smallest legal filter: declares the three, implements the three."""
    name = "integrator"
    version = "0.1"
    USES = frozenset({"gyro"})

    def __init__(self, *, gain: float, name: str | None = None):
        super().__init__(name = name)
        self.gain = gain

    @property
    def params(self) -> dict:
        return {"gain": self.gain}

    def start_cold(self, env, t, accel, gyro, mag):
        return np.array([1.0, 0.0, 0.0, 0.0])

    def update(self, dt, accel, gyro, mag):
        return np.array([1.0, 0.0, 0.0, 0.0])


def _subclass(base = Integrator, **declared):
    """A subclass of `base` declaring `declared`, defined on the spot."""
    return type("Probe", (base,), declared)


# ─── The package ───────────────────────────────────────────────────────────────

def test_the_package_exports_the_interface_and_nothing_else():
    assert sorted(ahrs.__all__) == ["BaseEstimator", "Environment"]
    assert not hasattr(ahrs, "estimators")


def test_estimator_channels_pair_with_the_devices():
    assert conventions.Channels.ESTIMATOR == ("accel", "gyro", "mag")
    assert len(conventions.Channels.ESTIMATOR) == len(conventions.Channels.ALL)


# ─── Declarations ──────────────────────────────────────────────────────────────

def test_a_minimal_filter_instantiates_with_its_defaults():
    filter_ = Integrator(gain = 1.0)
    assert filter_.name == "integrator" and filter_.params == {"gain": 1.0}
    assert filter_.SKIPPABLE == frozenset()
    assert filter_.WARM_START is False
    assert filter_.COVARIANCE_FRAME == "world"
    assert filter_.bias() is None and filter_.covariance() is None


def test_an_instance_may_override_its_name():
    assert Integrator(gain = 1.0, name = "fast").name == "fast"
    assert Integrator.name == "integrator"            # the class is untouched


@pytest.mark.parametrize("name", ["", "   ", 3])
def test_an_instance_name_must_be_a_non_empty_string(name):
    with pytest.raises(TypeError, match = "name"):
        Integrator(gain = 1.0, name = name)


@pytest.mark.parametrize("missing", ["name", "version", "USES"])
def test_each_required_declaration_is_demanded_at_instantiation(missing):
    declared = {"name": "x", "version": "1", "USES": frozenset({"gyro"}),
                "params": property(lambda self: {}),
                "start_cold": lambda self, *a: None,
                "update": lambda self, *a: None}
    del declared[missing]
    probe = type("Probe", (BaseEstimator,), declared)       # defining is fine
    with pytest.raises(TypeError, match = missing):
        probe()


@pytest.mark.parametrize("method", ["params", "start_cold", "update"])
def test_each_abstract_method_is_demanded(method):
    declared = {"name": "x", "version": "1", "USES": frozenset({"gyro"}),
                "params": property(lambda self: {}),
                "start_cold": lambda self, *a: None,
                "update": lambda self, *a: None}
    del declared[method]
    probe = type("Probe", (BaseEstimator,), declared)
    with pytest.raises(TypeError, match = "abstract"):
        probe()


def test_an_abstract_intermediate_need_not_declare_uses():
    class Family(BaseEstimator):            # no USES: checked on its children
        name = "family"
        version = "1"
    member = type("Member", (Family,), {
        "USES": frozenset({"accel", "gyro"}),
        "params": property(lambda self: {}),
        "start_cold": lambda self, *a: None,
        "update": lambda self, *a: None})
    assert member().USES == {"accel", "gyro"}


def test_a_version_may_be_a_property():
    probe = _subclass(version = property(lambda self: "runtime-1.2"))
    assert probe(gain = 1.0).version == "runtime-1.2"


@pytest.mark.parametrize("field, value", [
    ("name", ""), ("name", 7), ("version", ""), ("version", 1.0)])
def test_name_and_version_must_be_non_empty_strings(field, value):
    with pytest.raises(TypeError, match = field):
        _subclass(**{field: value})


@pytest.mark.parametrize("value", [
    {"gyro"},                               # a set, not a frozenset
    ("gyro",),
    frozenset({"gyroscope"}),               # the device's name, not the channel's
    frozenset({"gyro", "baro"}),
])
def test_uses_must_be_a_frozenset_of_known_channels(value):
    with pytest.raises(TypeError, match = "USES"):
        _subclass(USES = value)


def test_uses_cannot_be_empty():
    with pytest.raises(TypeError, match = "empty"):
        _subclass(USES = frozenset())


def test_skippable_outside_uses_is_refused_when_the_class_is_defined():
    with pytest.raises(TypeError, match = "not inside USES"):
        _subclass(USES = frozenset({"accel", "gyro"}),
                  SKIPPABLE = frozenset({"mag"}))


def test_narrowing_uses_below_an_inherited_skippable_is_refused():
    six_axis = _subclass(USES = frozenset({"accel", "gyro"}),
                         SKIPPABLE = frozenset({"accel"}))
    with pytest.raises(TypeError, match = "not inside USES"):
        _subclass(six_axis, USES = frozenset({"gyro"}))


def test_skippable_inside_uses_is_accepted():
    probe = _subclass(USES = frozenset({"accel", "gyro", "mag"}),
                      SKIPPABLE = frozenset({"accel", "mag"}))
    assert probe(gain = 1.0).SKIPPABLE == {"accel", "mag"}


def test_skippable_must_be_a_frozenset_of_known_channels():
    with pytest.raises(TypeError, match = "SKIPPABLE"):
        _subclass(SKIPPABLE = {"gyro"})


# ─── Starts ────────────────────────────────────────────────────────────────────

def test_warm_start_without_start_warm_is_refused_when_the_class_is_defined():
    with pytest.raises(TypeError, match = "start_warm"):
        _subclass(WARM_START = True)


def test_warm_start_with_start_warm_is_accepted():
    probe = _subclass(WARM_START = True,
                      start_warm = lambda self, env, q0: None)
    assert probe(gain = 1.0).WARM_START is True


def test_an_inherited_start_warm_satisfies_a_child_declaring_warm_start():
    parent = _subclass(start_warm = lambda self, env, q0: None)
    assert _subclass(parent, WARM_START = True)(gain = 1.0).WARM_START


def test_warm_start_must_be_a_bool():
    with pytest.raises(TypeError, match = "WARM_START"):
        _subclass(WARM_START = 1, start_warm = lambda self, env, q0: None)


def test_the_default_start_warm_says_there_is_none():
    env = Environment(magnetic_reference = FIELD, gravity_magnitude = 9.8)
    with pytest.raises(NotImplementedError, match = "no warm start"):
        Integrator(gain = 1.0).start_warm(env, np.array([1.0, 0, 0, 0]))


# ─── Covariance frame ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("frame", enumerations.CovarianceFrames.FRAMES)
def test_every_covariance_frame_is_accepted(frame):
    assert _subclass(COVARIANCE_FRAME = frame)(gain = 1.0).COVARIANCE_FRAME == frame


@pytest.mark.parametrize("frame", ["ned", "World", None])
def test_an_unknown_covariance_frame_is_refused(frame):
    with pytest.raises(TypeError, match = "COVARIANCE_FRAME"):
        _subclass(COVARIANCE_FRAME = frame)


# ─── Environment ───────────────────────────────────────────────────────────────

def test_the_environment_holds_plain_values():
    env = Environment(magnetic_reference = FIELD, gravity_magnitude = 9.80665)
    np.testing.assert_array_equal(env.magnetic_reference, FIELD)
    assert env.magnetic_reference.dtype == float
    assert env.gravity_magnitude == 9.80665


def test_the_environments_field_is_a_read_only_copy():
    source = np.array(FIELD)
    env = Environment(magnetic_reference = source, gravity_magnitude = 9.8)
    source[0] = 99.0
    assert env.magnetic_reference[0] == 0.0
    with pytest.raises(ValueError):
        env.magnetic_reference[0] = 1.0


def test_the_environment_is_frozen():
    env = Environment(magnetic_reference = FIELD, gravity_magnitude = 9.8)
    with pytest.raises(AttributeError):
        env.gravity_magnitude = 1.0


@pytest.mark.parametrize("field", [[1.0, 2.0], [[0, 22, -41]], [0, np.nan, 1],
                                   [0, np.inf, 1]])
def test_a_malformed_field_is_refused_where_it_is(field):
    with pytest.raises(ConfigurationError) as caught:
        Environment(magnetic_reference = field, gravity_magnitude = 9.8)
    assert caught.value.loc == ("magnetic_reference",)


@pytest.mark.parametrize("gravity", [0.0, -9.8, np.nan, np.inf, True, "9.8"])
def test_a_bad_gravity_is_refused_where_it_is(gravity):
    with pytest.raises(ConfigurationError) as caught:
        Environment(magnetic_reference = FIELD, gravity_magnitude = gravity)
    assert caught.value.loc == ("gravity_magnitude",)