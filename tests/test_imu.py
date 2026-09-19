"""
Tier 5 tests.

THE IMU HAS ALMOST NO BEHAVIOUR, and that is the thing to verify. Every stage of
the pipeline lives on the devices (§8.3); this class bundles three of them and
splits a seed. So these tests are mostly about WIRING — which is exactly where a
silent, plausible-looking bug would live.

WHAT MATTERS HERE

1. THE SEED TREE (§8.7). Nine streams from one integer, across three levels. The
   level-2 spawn is what makes three IDENTICALLY CONFIGURED devices produce
   DIFFERENT noise; without it they would produce the same stream three times,
   which looks entirely correct until an estimator resolves something it should
   not be able to.

2. FIELD ORDER. IMUConfig's declaration order IS the spawn order. Nothing
   enforces that mechanically, so it is asserted: a future reordering would
   change every published array in the corpus, silently.

3. THE .ideal BOUNDARY (§7.2). measure() must take IdealChannels, not a
   GroundTruthSample. Structural, not conventional — the type is what keeps the
   answer key out of the estimator path.

4. THREE GRIDS. §8.6 lets each sensor decimate differently, so IMUMeasurement
   carries no shared t. Asserted so nobody later "fixes" that by adding one.
"""

import numpy as np
import pytest

from emendo.sensors import (
    AccelerometerConfig, GroundTruth, GyroscopeConfig, IdealChannels, IMU,
    IMUConfig, IMUMeasurement, MagnetometerConfig, SamplingConfig,
)
from emendo.sensors.generators import (
    AuthoredData, Generator, GeneratorConfig, Timeline, EndpointConditions
)
from emendo.sensors.noises import SilentNoiseConfig, WhiteNoiseConfig


N = 256
ANCHOR = (41.9, 12.5, 0.0)
DATE = 2026.5
DURATION = 10.0


def imu_config(density=1e-3, oversampling=4, divisors=(1, 1, 1), **sampling_kw):
    """
    Three sensors with the SAME noise density on purpose. Identical
    configuration is what makes the level-2 spawn observable: if the streams
    were shared, the three channels would be numerically related.
    """
    noise = (WhiteNoiseConfig(density=density) if density
             else SilentNoiseConfig())
    return IMUConfig(
        sampling=SamplingConfig(frequency=100.0, oversampling=oversampling,
                                **sampling_kw),
        accelerometer=AccelerometerConfig(noise=noise, decimation=divisors[0]),
        gyroscope=GyroscopeConfig(noise=noise, decimation=divisors[1]),
        magnetometer=MagnetometerConfig(noise=noise, decimation=divisors[2]),
    )


def channels(n=N, value=0.0):
    x = np.full((n, 3), value)
    return IdealChannels(specific_force=x.copy(), angular_rate=x.copy(),
                         magnetic_field=x.copy())


def grid(n=N, rate=400.0):
    return np.arange(n) / rate


def seeds(value=2024):
    return np.random.SeedSequence(value)


def truth():
    """A real GroundTruth, for the end-to-end wiring tests."""
    t = np.linspace(0.0, DURATION, 8)
    pos = np.stack([10.0 * t / DURATION, np.zeros_like(t), np.zeros_like(t)],
                   axis=-1)
    data = AuthoredData(
        anchor=ANCHOR, date=DATE,
        position=Timeline(t=t, values=pos, value_shape=(3,)),
        attitude=Timeline(t=t, values=np.zeros((8, 3)), value_shape=(3,)),
    )
    config = GeneratorConfig(
        authored=data, kinematic="cubic", attitude="spline", magnetic="anchor",
        spline_order=3, endpoints=EndpointConditions()
    )
    return GroundTruth(Generator(config))


# ═══ The seed tree (§8.7) ══════════════════════════════════════════════════════

def test_three_devices_get_different_streams():
    """
    ═══ THE LEVEL-2 SPAWN ═══

    Three sensors with IDENTICAL noise configs must produce three DIFFERENT
    realizations. Without the spawn they would each draw from the same stream,
    and the three channels would be numerically identical — data that passes
    every magnitude, spectral and per-axis check, and on which an estimator
    could resolve attitude from a correlation that does not exist in any
    instrument.
    """
    imu = IMU(imu_config())
    out = imu.measure(channels(), grid(), seeds())

    a = out.accelerometer.values
    g = out.gyroscope.values
    m = out.magnetometer.values

    assert not np.allclose(a, g)
    assert not np.allclose(g, m)
    assert not np.allclose(a, m)


def test_cross_device_axes_are_uncorrelated():
    """
    Stronger than inequality: the three devices' streams must be statistically
    independent, not merely different. A spawn that derived children by adding a
    constant would pass the test above and fail this one.
    """
    imu = IMU(imu_config(oversampling=1))
    out = imu.measure(channels(n=4096), grid(n=4096), seeds())

    for i in range(3):
        r = float(np.corrcoef(out.accelerometer.values[:, i],
                              out.gyroscope.values[:, i])[0, 1])
        assert abs(r) < 0.05, f"accel/gyro axis {i} correlated: r={r}"


def test_nine_independent_streams():
    """
    §8.7's full tree: 3 devices x 3 axes. Every pair across the whole set must
    be uncorrelated, which is what "nine streams from one integer" means.
    """
    imu = IMU(imu_config(oversampling=1))
    out = imu.measure(channels(n=4096), grid(n=4096), seeds())

    streams = [d.values[:, axis] for d in out.devices for axis in range(3)]
    assert len(streams) == 9

    for i in range(9):
        for j in range(i + 1, 9):
            r = float(np.corrcoef(streams[i], streams[j])[0, 1])
            assert abs(r) < 0.06, f"streams {i},{j} correlated: r={r}"


def test_same_seed_reproduces_every_channel():
    """§8.4.3 — exact, across the whole tree, not just per device."""
    imu = IMU(imu_config())
    a = imu.measure(channels(), grid(), seeds(7))
    b = imu.measure(channels(), grid(), seeds(7))
    for x, y in zip(a.devices, b.devices):
        np.testing.assert_array_equal(x.values, y.values)


def test_different_seed_changes_every_channel():
    imu = IMU(imu_config())
    a = imu.measure(channels(), grid(), seeds(7))
    b = imu.measure(channels(), grid(), seeds(8))
    for x, y in zip(a.devices, b.devices):
        assert not np.array_equal(x.values, y.values)


def test_measure_is_stateless():
    """An intervening call must not perturb the next. The IMU holds three
    devices and no state of its own; this asserts it stays that way."""
    imu = IMU(imu_config())
    first = imu.measure(channels(), grid(), seeds(7))
    imu.measure(channels(), grid(), seeds(99))
    second = imu.measure(channels(), grid(), seeds(7))
    np.testing.assert_array_equal(first.accelerometer.values,
                                  second.accelerometer.values)


def test_silent_profile_is_seed_independent():
    """
    §13.6 — the corpus's zero point. An ideal profile consumes no random stream
    at any level of the tree, so --seed cannot change its output.
    """
    imu = IMU(imu_config(density=None))
    a = imu.measure(channels(value=1.0), grid(), seeds(1))
    b = imu.measure(channels(value=1.0), grid(), seeds(9999))
    for x, y in zip(a.devices, b.devices):
        np.testing.assert_array_equal(x.values, y.values)


# ═══ Field order (§8.7) ════════════════════════════════════════════════════════

def test_spawn_order_matches_field_order():
    """
    ═══ THE COUPLING NOTHING ENFORCES ═══

    IMUConfig's field order IS the level-2 spawn order. The pairing is
    POSITIONAL — child 0 goes to the accelerometer because the accelerometer is
    declared first — so a future reordering of those three fields would change
    every published array in the corpus, silently and with no test failing
    anywhere else.

    Asserted by reconstructing the spawn by hand and checking the accelerometer
    got child 0.
    """
    config = imu_config()
    imu = IMU(config)
    master = seeds(4242)

    out = imu.measure(channels(), grid(), master)

    expected_children = seeds(4242).spawn(3)
    direct = imu.accelerometer.measure(channels().specific_force, grid(),
                                       expected_children[0])
    np.testing.assert_array_equal(out.accelerometer.values, direct.values)


def test_config_field_order_is_declared_order():
    """The declaration itself, so a reorder fails here first."""
    from dataclasses import fields
    names = [f.name for f in fields(IMUConfig)]
    assert names == ["sampling", "accelerometer", "gyroscope", "magnetometer"]


def test_measurement_field_order_matches_config():
    from dataclasses import fields
    assert ([f.name for f in fields(IMUMeasurement)]
            == ["accelerometer", "gyroscope", "magnetometer"])


def test_devices_property_is_in_spawn_order():
    imu = IMU(imu_config())
    assert [d.channel for d in imu.devices] == [
        "accelerometer", "gyroscope", "magnetometer",
    ]
    out = imu.measure(channels(), grid(), seeds())
    assert [m.channel for m in out.devices] == [
        "accelerometer", "gyroscope", "magnetometer",
    ]


# ═══ Channel routing ═══════════════════════════════════════════════════════════

def test_each_device_receives_its_own_channel():
    """
    Wiring, and the failure mode is silent: swapping specific_force and
    angular_rate would produce three well-formed measurements of the wrong
    quantities, with correct units in the metadata.

    Distinguished by giving the three ideal channels distinct constant values
    and a silent profile, so each output is its input.
    """
    imu = IMU(imu_config(density=None, oversampling=1))
    ideal = IdealChannels(
        specific_force=np.full((N, 3), 1.0),
        angular_rate=np.full((N, 3), 2.0),
        magnetic_field=np.full((N, 3), 3.0),
    )
    out = imu.measure(ideal, grid(), seeds())

    np.testing.assert_allclose(out.accelerometer.values, 1.0)
    np.testing.assert_allclose(out.gyroscope.values, 2.0)
    np.testing.assert_allclose(out.magnetometer.values, 3.0)


def test_measure_takes_ideal_channels_not_a_sample():
    """
    ═══ THE §7.2 BOUNDARY ═══

    STRUCTURAL, not conventional. A GroundTruthSample carries .reference — the
    answer key — and accepting one would put it a single attribute access from
    the estimator path. IdealChannels cannot carry it at all.
    """
    imu = IMU(imu_config())
    sample = truth().evaluate(np.linspace(0.0, DURATION, N))

    with pytest.raises(AttributeError):
        imu.measure(sample, sample.t, seeds())     # the SAMPLE, not .ideal

    imu.measure(sample.ideal, sample.t, seeds())   # this is the contract


# ═══ Grids (§8.6) ══════════════════════════════════════════════════════════════

def test_devices_may_land_on_different_grids():
    """
    §8.6 — per-sensor decimation. The three measurements can have three
    different lengths and three different t arrays, which is WHY IMUMeasurement
    carries no shared t: there would be nothing true to put in it.
    """
    imu = IMU(imu_config(density=None, oversampling=2, divisors=(1, 2, 4),
                         aliasing=True))
    t = grid()
    out = imu.measure(channels(), t, seeds())

    assert out.accelerometer.values.shape[0] == N // 2
    assert out.gyroscope.values.shape[0] == N // 4
    assert out.magnetometer.values.shape[0] == N // 8

    np.testing.assert_array_equal(out.accelerometer.t, t[::2])
    np.testing.assert_array_equal(out.gyroscope.t, t[::4])
    np.testing.assert_array_equal(out.magnetometer.t, t[::8])


def test_measurement_carries_no_shared_t():
    """
    Asserted so nobody later "fixes" the asymmetry by adding one. With per-device
    divisors there is no single output grid, and a shared t would have to be
    either wrong or a fourth thing to reconcile.
    """
    from dataclasses import fields
    assert "t" not in {f.name for f in fields(IMUMeasurement)}


def test_oversampled_rate_is_the_grid_contract():
    """
    THE CALLER EVALUATES HIGH AND RECEIVES LOW. measure() takes channels on the
    oversampled grid because that is where noise, quantisation and filtering
    happen (§8.3); decimation is the last stage.

    The IMU does not resample. Handing it an output-rate channel would invent
    information the spline could have given exactly, and would band-limit the
    noise to the wrong Nyquist.
    """
    config = imu_config(oversampling=8)
    imu = IMU(config)
    assert imu.oversampled_rate == 100.0 * 8
    assert imu.oversampled_rate == config.sampling.oversampled_rate


# ═══ End to end ════════════════════════════════════════════════════════════════

def test_full_pipeline_from_ground_truth():
    """
    §9's flow, compressed: evaluate at the oversampled rate, measure, receive
    decimated. The assertion is that a level, nearly-static body reads ~g on the
    accelerometer — i.e. the ideal channels survived the devices with their
    physics intact.
    """
    gt = truth()
    imu = IMU(imu_config(density=1e-4, oversampling=4))

    n = int(DURATION * imu.oversampled_rate) + 1
    sample = gt.evaluate(np.linspace(0.0, DURATION, n))
    out = imu.measure(sample.ideal, sample.t, seeds())

    magnitude = np.linalg.norm(out.accelerometer.values, axis=1)
    assert np.abs(magnitude - gt.gravity_magnitude).max() < 0.5

    assert out.accelerometer.values.shape[0] == (n + 3) // 4
    assert out.accelerometer.t[0] == 0.0


def test_reference_stays_on_the_oversampled_grid():
    """
    THE DECISION: Reference is NOT decimated to match the measurements.

    With per-device divisors there is no single measurement grid to decimate to,
    and the estimator runs on whatever grid it is fed — so alignment is the
    caller's choice at comparison time. Keeping Reference oversampled makes it a
    SUPERSET: every output grid is oversampled_rate / integer, so aligning is
    exact subsampling rather than interpolation.
    """
    gt = truth()
    imu = IMU(imu_config(oversampling=4))

    n = int(DURATION * imu.oversampled_rate) + 1
    sample = gt.evaluate(np.linspace(0.0, DURATION, n))
    out = imu.measure(sample.ideal, sample.t, seeds())

    assert sample.reference.quat_ref.shape[0] == n
    assert out.accelerometer.values.shape[0] < n

    # Aligning is subsampling, not resampling.
    aligned = sample.reference.quat_ref[::imu.accelerometer.total_decimation]
    assert aligned.shape[0] == out.accelerometer.values.shape[0]