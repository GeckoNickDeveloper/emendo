"""
Tier 4 tests.

WHAT MATTERS HERE, IN ORDER

1. STAGE ORDER (§8.3). The pipeline's contract is its sequence, and every
   reordering produces a plausible signal that no profile describes. Saturation
   before quantisation, noise before filtering, offsets before both — each is
   asserted by constructing a case where the wrong order gives a different
   answer.

2. SEED TREE (§8.7). Three axes, three streams, one master. A correlated-axis
   bug yields correct magnitudes, correct spectra, and an estimator that
   resolves tilt suspiciously well. Nothing downstream would reveal it.

3. THE TWO RULINGS. §16.5's accepted group delay and §8.3's scaled initial
   conditions are both choices with alternatives that would also "work", so
   both are pinned here rather than left to the docstrings.

4. IDEAL PATH. A silent profile with no bias, no saturation and no quantiser
   must return the ideal channel BIT-IDENTICALLY, and must not consume the rng.
   §13.6's ideal profile is the corpus's zero point; if it drifts, every
   absolute figure in the corpus is measured against a moving origin.
"""

import numpy as np
import pytest

from emendo.constants import physical
from emendo.errors import ConfigurationError
from emendo.sensors import (
    AccelerometerConfig, GyroscopeConfig, MagnetometerConfig, SamplingConfig,
)
from emendo.sensors.devices import (
    Accelerometer, DeviceMeasurement, Gyroscope, Magnetometer,
)
from emendo.sensors.noises import (
    NoiseRegistry, PinkNoiseConfig, SilentNoiseConfig, WhiteNoiseConfig,
)


N = 512


def sampling(frequency=100.0, oversampling=4, aliasing=False, filter_order=4):
    return SamplingConfig(frequency=frequency, oversampling=oversampling,
                          aliasing=aliasing, filter_order=filter_order)


def silent_accel(**kw):
    return AccelerometerConfig(noise=SilentNoiseConfig(), **kw)


def seeds(value=2024):
    return np.random.SeedSequence(value)


def ideal(n=N, value=9.8):
    """A constant channel — the case where every stage's effect is arithmetic."""
    return np.tile([0.0, 0.0, value], (n, 1))


def grid(n=N, rate=400.0):
    return np.arange(n) / rate


# ═══ The ideal path ════════════════════════════════════════════════════════════

def test_silent_profile_returns_the_ideal_channel_unchanged():
    """
    §13.6 — the corpus's zero point. With silent noise, no bias, no saturation
    and no quantiser, a device is the identity (plus decimation).

    BIT-IDENTICAL, not approximately: §8.4.3's reproducibility contract is
    exact. Any float round-trip that crept into a "no-op" stage would show up
    here and nowhere else.
    """
    device = Accelerometer(silent_accel(), sampling(aliasing=True))
    x = ideal()
    out = device.measure(x, grid(), seeds())
    np.testing.assert_array_equal(out.values, x[::4])


def test_silent_profile_does_not_consume_the_rng():
    """
    An ideal run must be independent of --seed. SilentNoise returns exact zeros
    without drawing, and the device must not draw on its behalf either.
    """
    device = Accelerometer(silent_accel(), sampling())
    a = device.measure(ideal(), grid(), np.random.SeedSequence(1))
    b = device.measure(ideal(), grid(), np.random.SeedSequence(999))
    np.testing.assert_array_equal(a.values, b.values)


def test_no_quantiser_returns_the_same_object():
    """
    _quantise must pass the array THROUGH, not multiply by one. An identity
    multiply is a float round-trip that can perturb the last bit, which §8.4.3
    does not permit.
    """
    device = Accelerometer(silent_accel(), sampling())
    x = ideal()
    assert device._quantise(x) is x


# ═══ Seed tree (§8.7) ══════════════════════════════════════════════════════════

def test_three_axes_are_uncorrelated():
    """
    THE D23 GUARD, one level down. A single (n,3) draw from one stream gives
    correct magnitudes, correct spectra, and correlated axes — data that looks
    entirely right and on which an estimator resolves tilt far too well.
    """
    config = AccelerometerConfig(noise=WhiteNoiseConfig(density=1e-3))
    device = Accelerometer(config, sampling(aliasing=True))
    noise = device._noise(4096, seeds())

    for i in range(3):
        for j in range(i + 1, 3):
            r = float(np.corrcoef(noise[:, i], noise[:, j])[0, 1])
            assert abs(r) < 0.05, f"axes {i},{j} correlated: r={r}"


def test_same_seed_same_measurement():
    """§8.4.3 — exact, not approximate. A tolerance here would hide the drift
    that makes a published corpus unreproducible."""
    config = AccelerometerConfig(noise=WhiteNoiseConfig(density=1e-2))
    device = Accelerometer(config, sampling())
    a = device.measure(ideal(), grid(), seeds(7))
    b = device.measure(ideal(), grid(), seeds(7))
    np.testing.assert_array_equal(a.values, b.values)


def test_different_seed_different_measurement():
    config = AccelerometerConfig(noise=WhiteNoiseConfig(density=1e-2))
    device = Accelerometer(config, sampling())
    a = device.measure(ideal(), grid(), seeds(7))
    b = device.measure(ideal(), grid(), seeds(8))
    assert not np.array_equal(a.values, b.values)


def test_measure_is_stateless_across_calls():
    """§8.1 — a transfer function accumulates nothing. An intervening call must
    not change the next result, or the device is not one."""
    config = AccelerometerConfig(noise=WhiteNoiseConfig(density=1e-2))
    device = Accelerometer(config, sampling())
    first = device.measure(ideal(), grid(), seeds(7))
    device.measure(ideal(), grid(), seeds(99))
    second = device.measure(ideal(), grid(), seeds(7))
    np.testing.assert_array_equal(first.values, second.values)


# ═══ Offsets ═══════════════════════════════════════════════════════════════════

def test_accelerometer_bias_is_additive():
    bias = np.array([0.1, -0.2, 0.3])
    device = Accelerometer(silent_accel(bias=bias), sampling(aliasing=True))
    out = device.measure(ideal(), grid(), seeds())
    np.testing.assert_allclose(out.values, ideal()[::4] + bias, atol=1e-12)


def test_gyroscope_bias_is_additive():
    bias = np.array([0.01, 0.0, -0.02])
    config = GyroscopeConfig(noise=SilentNoiseConfig(), bias=bias)
    device = Gyroscope(config, sampling(aliasing=True))
    x = np.zeros((N, 3))
    out = device.measure(x, grid(), seeds())
    np.testing.assert_allclose(out.values, np.tile(bias, (N // 4, 1)), atol=1e-12)


def test_magnetometer_applies_soft_iron_before_hard_iron():
    """
    ORDER MATTERS AND IS PHYSICAL. Soft iron distorts the AMBIENT field; hard
    iron is a magnet between that distortion and the sensor, so its contribution
    is added afterwards. Reversing them would apply the soft-iron matrix to the
    magnet's own field, which is not what happens.

    Hard iron is the scenario's now, so it arrives as measure()'s `offset`.

    Constructed so the two orders give different answers: a non-identity matrix
    and a non-zero offset.
    """
    soft = np.array([[2.0, 0.0, 0.0],
                     [0.0, 1.0, 0.0],
                     [0.0, 0.0, 1.0]])
    hard = np.array([10.0, 0.0, 0.0])
    config = MagnetometerConfig(noise=SilentNoiseConfig(), soft_iron=soft)
    device = Magnetometer(config, sampling(aliasing=True))

    x = np.tile([20.0, 5.0, -40.0], (N, 1))
    out = device.measure(x, grid(), seeds(), offset=np.tile(hard, (N, 1)))

    correct = x[::4] @ soft.T + hard              # 20*2 + 10 = 50
    reversed_order = (x[::4] + hard) @ soft.T     # (20+10)*2 = 60
    np.testing.assert_allclose(out.values, correct, atol=1e-12)
    assert not np.allclose(out.values, reversed_order)


# ═══ Saturation (§8.5) ═════════════════════════════════════════════════════════

def test_saturation_clips_symmetrically():
    device = Accelerometer(silent_accel(saturation=12.0), sampling(aliasing=True))
    x = np.tile([20.0, -20.0, 5.0], (N, 1))
    out = device.measure(x, grid(), seeds())
    np.testing.assert_allclose(out.values, np.tile([12.0, -12.0, 5.0], (N // 4, 1)))


def test_clipped_count_is_per_axis():
    """
    §8.5 — per-axis, not per-magnitude. A +/-16 g part can read 16 g on all
    three axes at once, and a scalar count would discard exactly the axis
    information that makes the figure diagnostic.
    """
    device = Accelerometer(silent_accel(saturation=12.0), sampling(aliasing=True))
    x = np.tile([20.0, -20.0, 5.0], (N, 1))
    out = device.measure(x, grid(), seeds())
    assert out.clipped == (N, N, 0)


def test_clipped_count_is_zero_without_saturation():
    device = Accelerometer(silent_accel(), sampling(aliasing=True))
    out = device.measure(ideal(value=1e6), grid(), seeds())
    assert out.clipped == (0, 0, 0)


def test_clipped_count_is_on_the_oversampled_grid():
    """
    Counted BEFORE filtering and decimation. A sample that clipped and was then
    averaged away still clipped, and the count is what tells an author their
    profile does not suit their scenario.

    CONSEQUENCE, pinned deliberately: the count scales with oversampling, so it
    is NOT comparable across profiles with different oversampling factors. That
    is a property of counting honestly, not a defect — but it means the figure
    is read alongside the profile, never alone.
    """
    x = np.tile([20.0, 0.0, 0.0], (N, 1))
    low = Accelerometer(silent_accel(saturation=12.0),
                        sampling(oversampling=1, aliasing=True))
    high = Accelerometer(silent_accel(saturation=12.0),
                         sampling(oversampling=4, aliasing=True))

    assert low.measure(x, grid(), seeds()).clipped[0] == N
    assert high.measure(x, grid(), seeds()).clipped[0] == N
    # Same input length, so same count — but the OUTPUT lengths differ 4x.
    assert low.measure(x, grid(), seeds()).values.shape[0] == N
    assert high.measure(x, grid(), seeds()).values.shape[0] == N // 4


# ═══ Quantisation (§16.4) ══════════════════════════════════════════════════════

def test_quantisation_step_follows_bits_and_full_scale():
    config = silent_accel(saturation=160.0, quantisation_bits=12)
    assert config.quantisation_step == pytest.approx(2 * 160.0 / 4096)


def test_full_scale_defaults_to_saturation():
    """The common case is one field. A real ADC's range IS the clipping limit,
    so declaring both is only needed when an analog front end clips first."""
    config = silent_accel(saturation=160.0, quantisation_bits=12)
    assert config.full_scale == 160.0


def test_explicit_full_scale_may_exceed_saturation():
    """An analog front end clipping before the converter is a real
    arrangement."""
    config = silent_accel(saturation=100.0, quantisation_bits=12,
                          quantisation_full_scale=160.0)
    assert config.full_scale == 160.0


def test_full_scale_below_saturation_rejected():
    """Would quantise the top of the signal into nothing while saturation
    claimed to permit it."""
    with pytest.raises(ConfigurationError, match="below saturation"):
        silent_accel(saturation=160.0, quantisation_bits=12,
                     quantisation_full_scale=100.0)


def test_quantisation_without_a_range_rejected():
    """A converter without a range is not a thing."""
    with pytest.raises(ConfigurationError, match="no range"):
        silent_accel(quantisation_bits=12)


def test_quantisation_rounds_to_nearest():
    """
    Mid-tread, as a real converter does. Truncation would introduce a half-LSB
    DC offset — a bias no config declares, and §8.3 keeps bias as its own stage.
    """
    config = silent_accel(saturation=160.0, quantisation_bits=12)
    device = Accelerometer(config, sampling(aliasing=True))
    step = config.quantisation_step

    x = np.tile([step * 0.4, step * 0.6, -step * 0.6], (N, 1))
    out = device.measure(x, grid(), seeds())
    np.testing.assert_allclose(out.values[0], [0.0, step, -step], atol=1e-12)


def test_quantisation_output_lands_on_the_lattice():
    config = silent_accel(saturation=160.0, quantisation_bits=10)
    device = Accelerometer(config, sampling(aliasing=True))
    x = np.tile([9.8, -3.3, 0.7], (N, 1))
    out = device.measure(x, grid(), seeds())
    step = config.quantisation_step
    np.testing.assert_allclose(out.values / step,
                               np.round(out.values / step), atol=1e-9)


def test_saturation_runs_before_quantisation():
    """
    STAGE ORDER. Quantising first and clipping second would place the clipped
    value off the lattice; clipping first and quantising second keeps every
    output on it. The assertion is the lattice membership of a saturated sample.
    """
    config = silent_accel(saturation=10.0, quantisation_bits=8)
    device = Accelerometer(config, sampling(aliasing=True))
    out = device.measure(ideal(value=50.0), grid(), seeds())
    step = config.quantisation_step
    np.testing.assert_allclose(out.values[:, 2] / step,
                               np.round(out.values[:, 2] / step), atol=1e-9)
    assert abs(out.values[0, 2]) <= 10.0 + step


# ═══ Filtering — the two rulings ═══════════════════════════════════════════════

def test_filter_starts_settled_not_at_zero():
    """
    ═══ §8.3 RULING ═══

    sosfilt_zi scaled by the first sample: the state the filter would hold if
    fed x[0] forever. [VERIFIED: computed] On a constant 9.8 input, a 4th-order
    Butterworth at 0.1 fs starts at 9.8 exactly (deviation 3.6e-15), while a
    zero-state filter starts at 0.047 and takes dozens of samples to settle.

    That transient would otherwise appear at the start of EVERY run, on the
    accelerometer most visibly, and would look like a real physical settling.
    """
    device = Accelerometer(silent_accel(), sampling())
    out = device.measure(ideal(value=9.8), grid(), seeds())
    np.testing.assert_allclose(out.values[:, 2], 9.8, atol=1e-9)


def test_filtering_does_not_change_length():
    """
    NOT a discard prefix (§8.3). A prefix would change n, and §8.4.3 makes the
    noise realization a function of (seed, f_os, n) — so the prefix length would
    become a hidden parameter of every published array.
    """
    device = Accelerometer(silent_accel(), sampling(oversampling=1))
    out = device.measure(ideal(), grid(), seeds())
    assert out.values.shape[0] == N
    assert out.t.shape[0] == N


def test_group_delay_is_published_not_applied():
    """
    ═══ §16.5 RULING ═══

    Accepted, not compensated. t is the NOMINAL decimated grid, unshifted — so
    a measurement labelled t[i] reflects the ideal channel slightly before t[i],
    exactly as a real instrument does.

    The figure is published so a consumer who wants aligned comparison can
    shift; the choice stays with the analyst rather than being baked in.
    """
    device = Accelerometer(silent_accel(), sampling())
    t = grid()
    out = device.measure(ideal(), t, seeds())

    np.testing.assert_array_equal(out.t, t[::4])
    assert out.group_delay > 0.0
    assert out.group_delay < 1.0


def test_group_delay_is_zero_when_aliasing():
    """No filter runs, so there is nothing to delay."""
    device = Accelerometer(silent_accel(), sampling(aliasing=True))
    out = device.measure(ideal(), grid(), seeds())
    assert out.group_delay == 0.0


def test_group_delay_grows_with_filter_order():
    """More poles, more delay — the cost side of the aliasing trade."""
    low = Accelerometer(silent_accel(), sampling(filter_order=2))
    high = Accelerometer(silent_accel(), sampling(filter_order=8))
    assert high.group_delay > low.group_delay


def test_aliasing_flag_skips_the_filter():
    """
    §8.3 — the flag is named `aliasing`, and True means aliasing HAPPENS. The
    polarity is the whole reason for the name, so it is asserted rather than
    trusted: with a silent profile the filtered and unfiltered paths differ only
    in whether the filter ran, and on a constant signal they agree — so the test
    uses a signal with content the filter removes.
    """
    x = np.zeros((N, 3))
    x[:, 0] = np.sin(2 * np.pi * 180.0 * grid())   # above output Nyquist (50 Hz)

    filtered = Accelerometer(silent_accel(), sampling(aliasing=False))
    passed = Accelerometer(silent_accel(), sampling(aliasing=True))

    a = filtered.measure(x, grid(), seeds()).values
    b = passed.measure(x, grid(), seeds()).values
    assert np.abs(a[:, 0]).max() < np.abs(b[:, 0]).max()


def test_higher_order_attenuates_more():
    """
    The §8.3 argument for keeping filter_order declared: a 2nd-order Butterworth
    leaves ~27% of out-of-band noise power folding back, a 4th ~11%, an 8th
    ~4.8%.

    MEASURED IN STEADY STATE, over the second half. A higher-order filter RINGS
    HARDER on startup, so the max over the whole array is dominated by the
    transient and not by rejection — [VERIFIED: computed] at order 4 the overall
    max is 0.129 while the steady-state max is 0.008.

    That transient is the limitation §8.3's ruling named: sosfilt_zi scaled by
    x[0] removes it only where the signal STARTS CONSTANT. This tone starts at
    zero and immediately swings, so the filter is effectively zero-state. Real
    scenarios begin at rest (`clamped` endpoints), so it does not bite in
    practice — but it is worth seeing rather than assuming away.
    """
    x = np.zeros((N, 3))
    x[:, 0] = np.sin(2 * np.pi * 120.0 * grid())

    weak = Accelerometer(silent_accel(), sampling(filter_order=2))
    strong = Accelerometer(silent_accel(), sampling(filter_order=8))

    a = weak.measure(x, grid(), seeds()).values
    b = strong.measure(x, grid(), seeds()).values

    half = a.shape[0] // 2
    assert np.abs(b[half:, 0]).max() < np.abs(a[half:, 0]).max() / 100.0


# ═══ Decimation (§8.6) ═════════════════════════════════════════════════════════

def test_decimation_is_oversampling_times_rate_divisor():
    device = Accelerometer(silent_accel(decimation=3),
                           sampling(oversampling=4, aliasing=True))
    assert device.total_decimation == 12
    out = device.measure(ideal(n=120), grid(n=120), seeds())
    assert out.values.shape[0] == 10


def test_devices_may_decimate_differently():
    """
    §8.6 — per-device rate divisors, which is WHY t belongs to
    DeviceMeasurement rather than the IMU. Two devices on the same sampling
    config land on two different grids.
    """
    s = sampling(oversampling=2, aliasing=True)
    fast = Accelerometer(silent_accel(decimation=1), s)
    slow = Gyroscope(GyroscopeConfig(noise=SilentNoiseConfig(), decimation=4), s)

    t = grid()
    a = fast.measure(ideal(), t, seeds())
    b = slow.measure(np.zeros((N, 3)), t, seeds())

    assert a.t.shape != b.t.shape
    np.testing.assert_array_equal(a.t, t[::2])
    np.testing.assert_array_equal(b.t, t[::8])


def test_t_matches_values_length():
    for divisor in (1, 2, 5):
        device = Accelerometer(silent_accel(decimation=divisor),
                               sampling(oversampling=2, aliasing=True))
        out = device.measure(ideal(), grid(), seeds())
        assert out.values.shape[0] == out.t.shape[0]


# ═══ Structure ═════════════════════════════════════════════════════════════════

def test_channel_comes_from_the_config():
    """One declaration, not two. IMU wires devices to channels through this
    rather than three hardcoded assignments (§8.2)."""
    s = sampling()
    assert Accelerometer(silent_accel(), s).channel == "accelerometer"
    assert Gyroscope(GyroscopeConfig(noise=SilentNoiseConfig()), s).channel == "gyroscope"
    assert Magnetometer(MagnetometerConfig(noise=SilentNoiseConfig()), s).channel == "magnetometer"


def test_measurement_carries_its_channel():
    device = Accelerometer(silent_accel(), sampling())
    out = device.measure(ideal(), grid(), seeds())
    assert isinstance(out, DeviceMeasurement)
    assert out.channel == "accelerometer"


def test_f_ref_above_oversampled_nyquist_rejected():
    """
    THE VALIDATION THAT CROSSES A CONFIG BOUNDARY. It needs both the NoiseConfig
    and the SamplingConfig, and a NoiseConfig has no reference to sampling — so
    NoiseConfig.__post_init__ is NOT the complete statement of noise validity.
    """
    from emendo.sensors.noises import PinkNoiseConfig
    config = AccelerometerConfig(
        noise=PinkNoiseConfig(density=1e-3, f_ref=5000.0, f_low=0.1),
    )
    with pytest.raises(ValueError, match="oversampled Nyquist"):
        Accelerometer(config, sampling(frequency=100.0, oversampling=2))


def test_accelerometer_saturation_below_one_g_rejected():
    """
    §8.5 — a level, motionless body already clips. Legal in principle but almost
    always a units mistake: 16 entered as g rather than m/s^2 reads 1.63 g.
    Threshold is Gravity.NOMINAL, not the anchor value, so the same profile is
    not judged differently at different latitudes.
    """
    with pytest.raises(ConfigurationError, match="below one g"):
        silent_accel(saturation=physical.Gravity.NOMINAL - 0.1)



# ═══ C7: compound noise ════════════════════════════════════════════════════════

WHITE = WhiteNoiseConfig(density=1e-3)
PINK = PinkNoiseConfig(density=2e-3, f_ref=1.0, f_low=0.05)
WHITE_NOISE = NoiseRegistry.create(WHITE)


def test_a_compound_is_the_sum_of_its_components_streams():
    """
    One child per process, in declaration order, each spawning its own three
    axes. Every stage after the noise is linear here (no offsets, no
    saturation, no quantiser, no filter), so the compound reading is exactly
    the sum of each component measured alone from its child seed.
    """
    compound = Accelerometer(AccelerometerConfig(noises=(WHITE, PINK)),
                             sampling(aliasing=True))
    out = compound.measure(np.zeros((N, 3)), grid(), seeds()).values

    children = seeds().spawn(2)
    parts = [Accelerometer(AccelerometerConfig(noise=component),
                           sampling(aliasing=True))
             .measure(np.zeros((N, 3)), grid(), child).values
             for component, child in zip((WHITE, PINK), children)]
    np.testing.assert_allclose(out, parts[0] + parts[1], rtol=0, atol=1e-15)


def test_a_compound_adds_power():
    """Independent processes: variances add, to sampling error."""
    n = 1 << 16
    alone = Accelerometer(AccelerometerConfig(noise=WHITE),
                          sampling(aliasing=True))
    both = Accelerometer(AccelerometerConfig(noises=(WHITE, WHITE)),
                         sampling(aliasing=True))
    single = alone.measure(np.zeros((n, 3)), grid(n), seeds()).values.var()
    double = both.measure(np.zeros((n, 3)), grid(n), seeds()).values.var()
    assert double == pytest.approx(2.0 * single, rel=0.05)


def test_the_single_noise_path_is_unchanged():
    """`noise` draws straight from the device seed, as before compounds."""
    device = Accelerometer(AccelerometerConfig(noise=WHITE), sampling(aliasing=True))
    out = device.measure(np.zeros((N, 3)), grid(), seeds()).values
    axes = seeds().spawn(3)
    expected = np.stack([WHITE_NOISE.generate(N, 400.0, np.random.default_rng(axis))
                         for axis in axes], axis=-1)[::4]
    np.testing.assert_array_equal(out, expected)


@pytest.mark.parametrize("arguments, message", [
    (dict(), "neither"),
    (dict(noise=WHITE, noises=(WHITE, PINK)), "both"),
    (dict(noises=(WHITE,)), "at least 2"),
    (dict(noises=[WHITE, PINK]), "tuple"),
    (dict(noises=(WHITE, SilentNoiseConfig())), "adds nothing"),
    (dict(noises=(WHITE, WhiteNoiseConfig(density=1.0))), "density"),
])
def test_compound_declarations_that_are_refused(arguments, message):
    with pytest.raises(ConfigurationError, match=message):
        AccelerometerConfig(**arguments)


def test_every_component_is_checked_against_nyquist():
    late = PinkNoiseConfig(density=1e-3, f_ref=5000.0, f_low=0.1)
    config = AccelerometerConfig(noises=(WHITE, late))
    with pytest.raises(ValueError, match="oversampled Nyquist"):
        Accelerometer(config, sampling(frequency=100.0, oversampling=2))


# ═══ C7: gyroscope bias drift ══════════════════════════════════════════════════

def drifting(**kw):
    return Gyroscope(GyroscopeConfig(noise=SilentNoiseConfig(), **kw),
                     sampling(aliasing=True))


def test_drift_is_a_ramp_from_the_start_of_the_run():
    bias = np.array([0.01, 0.0, -0.02])
    drift = np.array([1e-4, -2e-4, 0.0])
    out = drifting(bias=bias, bias_drift=drift).measure(
        np.zeros((N, 3)), grid(), seeds())
    np.testing.assert_allclose(out.values, bias + np.outer(out.t, drift),
                               rtol=0, atol=1e-15)


def test_drift_without_a_constant_bias_starts_at_zero():
    drift = np.array([1e-4, 0.0, 0.0])
    out = drifting(bias_drift=drift).measure(np.zeros((N, 3)), grid(), seeds())
    np.testing.assert_array_equal(out.values[0], np.zeros(3))
    np.testing.assert_allclose(out.values[:, 0], 1e-4 * out.t, rtol=0, atol=1e-15)


def test_the_limit_stops_the_drift_on_every_axis():
    drift = np.array([1e-3, -1e-3, 5e-4])
    t = np.arange(N) / 0.4                        # a long run: 0 .. ~1277 s
    out = drifting(bias_drift=drift, bias_limit=0.2).measure(
        np.zeros((N, 3)), t, seeds())
    expected = np.clip(np.outer(out.t, drift), -0.2, 0.2)
    np.testing.assert_allclose(out.values, expected, rtol=0, atol=1e-15)
    assert np.abs(out.values).max() == pytest.approx(0.2)


def test_drift_is_deterministic():
    device = drifting(bias_drift=np.array([1e-4, 1e-4, 1e-4]))
    a = device.measure(np.zeros((N, 3)), grid(), seeds(1)).values
    b = device.measure(np.zeros((N, 3)), grid(), seeds(2)).values
    np.testing.assert_array_equal(a, b)


def test_a_constant_bias_reads_as_before():
    bias = np.array([0.01, 0.0, -0.02])
    out = drifting(bias=bias).measure(np.zeros((N, 3)), grid(), seeds())
    np.testing.assert_array_equal(out.values, np.tile(bias, (N // 4, 1)))


@pytest.mark.parametrize("arguments, message", [
    (dict(bias_drift=np.zeros(2)), r"\(3,\)"),
    (dict(bias_drift=np.array([2e-3, 0.0, 0.0])), "bias_drift"),
    (dict(bias_drift=np.zeros(3), bias_limit=2.0), "bias_limit"),
    (dict(bias_limit=0.1), "without bias_drift"),
    (dict(bias=np.array([0.3, 0.0, 0.0]), bias_drift=np.zeros(3),
          bias_limit=0.2), "exceeds bias_limit"),
])
def test_drift_declarations_that_are_refused(arguments, message):
    with pytest.raises(ConfigurationError, match=message):
        GyroscopeConfig(noise=SilentNoiseConfig(), **arguments)



def test_an_offset_of_the_wrong_shape_is_refused():
    device = Magnetometer(MagnetometerConfig(noise=SilentNoiseConfig()),
                          sampling(aliasing=True))
    with pytest.raises(ValueError, match="offset"):
        device.measure(np.zeros((N, 3)), grid(), seeds(), offset=np.zeros((N - 1, 3)))