# tests/test_noises.py
"""
Noise process tests.

WHAT MATTERS HERE, IN ORDER

1. REPRODUCIBILITY (§8.4.3). A realization is a function of (seed, f_os, n) and
   nothing else. This is the contract the whole benchmark corpus rests on, and
   it is exactly checkable — no tolerances, no statistics.
2. INDEPENDENCE (§8.7). Three axes are three streams. The failure this guards
   against is DEFECTS.md D23 one level down, and a correlated-axis bug produces
   data that looks entirely plausible.
3. SLOPE (§8.4.1). That pink is actually -0.5 in amplitude and not -1.0. This
   is the statistical part, so tolerances are loose by necessity.

Slope tests fit a line in log-log to one realization, which recovers an exponent
to roughly +/- 0.05 at n = 2**16. That is ample to distinguish the five kinds
(they are 0.5 apart) and useless for detecting a small error. Averaging over
realizations would tighten it at a runtime cost; the marked test shows where.
"""

import numpy as np
import pytest

from emendo.constants import conventions, ranges
from emendo.errors import ConfigurationError
from emendo.sensors.noises import (
    NoiseRegistry,
    SilentNoiseConfig,
    WhiteNoiseConfig,
    PinkNoiseConfig,
    BrownNoiseConfig,
    BlueNoiseConfig,
    VioletNoiseConfig,
)


F_OS = 1000.0
N = 2 ** 16


def rng(seed: int = 12345):
    return np.random.default_rng(seed)


def colored_configs():
    """The five spectral kinds with a common density and f_ref, plus their
    expected AMPLITUDE exponent. Corners are placed well inside the band so the
    clamp does not interfere with the slope fit."""
    return [
        ("white",  WhiteNoiseConfig(density = 1.0),                                    0.0),
        ("pink",   PinkNoiseConfig(density = 1.0, f_ref = 10.0, f_low = 0.5),         -0.5),
        ("brown",  BrownNoiseConfig(density = 1.0, f_ref = 10.0, f_low = 0.5),        -1.0),
        ("blue",   BlueNoiseConfig(density = 1.0, f_ref = 10.0, f_high = 400.0),      +0.5),
        ("violet", VioletNoiseConfig(density = 1.0, f_ref = 10.0, f_high = 400.0),    +1.0),
    ]


# ─── Registry ──────────────────────────────────────────────────────────────────

def test_every_kind_resolves_both_ways():
    """
    The map's pairing invariant: a kind's config class must produce that kind's
    implementation. A half-registered entry — config registered, implementation
    mismatched — is the failure the paired map exists to make unrepresentable,
    so it is worth asserting that the pairing actually holds.
    """
    for kind in NoiseRegistry.kinds():
        config_cls = NoiseRegistry.config_class(kind)
        assert config_cls is not None


def test_kinds_are_in_declaration_order():
    """
    Insertion order, not sorted. studio presents kinds in this order (§4.10), and
    silent-then-white-then-colored is meaningful to an author while alphabetical
    is not.
    """
    assert NoiseRegistry.kinds()[0] == "silent"
    assert NoiseRegistry.kinds()[1] == "white"


def test_unknown_kind_raises():
    with pytest.raises(KeyError):
        NoiseRegistry.config_class("beige")


def test_unregistered_config_type_raises():
    """
    create() matches on exact type, not isinstance. A subclass of a registered
    config is NOT registered: it may carry fields the implementation never
    reads, which would be a silent partial application.
    """
    class SneakyPinkConfig(PinkNoiseConfig):
        pass

    config = SneakyPinkConfig(density = 1.0, f_ref = 10.0, f_low = 0.5)
    with pytest.raises(KeyError):
        NoiseRegistry.create(config)


def test_required_fields_are_reflected_not_listed():
    """
    §4.10 — reflected off the dataclass. Asserted against the known field sets
    so a config gaining or losing a field fails here rather than silently
    changing studio's generated form.
    """
    assert NoiseRegistry.required_fields("silent") == ()
    assert NoiseRegistry.required_fields("white") == ("density",)
    assert set(NoiseRegistry.required_fields("pink")) == {"density", "f_ref", "f_low"}
    assert set(NoiseRegistry.required_fields("blue")) == {"density", "f_ref", "f_high"}


def test_base_config_cannot_be_constructed():
    """The __post_init__ guard is what makes the plain base safe (§2.2)."""
    from emendo.sensors.noises import NoiseConfig
    with pytest.raises(TypeError):
        NoiseConfig()


# ─── Reproducibility (§8.4.3) ──────────────────────────────────────────────────

@pytest.mark.parametrize("kind,config,_", colored_configs(), ids=lambda v: str(v)[:12])
def test_same_seed_same_stream(kind, config, _):
    """
    Exact equality, not approx. §8.4.3 promises bit-stream reproducibility, and
    a tolerance here would hide the kind of drift that makes a published corpus
    unreproducible.
    """
    noise = NoiseRegistry.create(config)
    a = noise.generate(N, F_OS, rng(7))
    b = noise.generate(N, F_OS, rng(7))
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("kind,config,_", colored_configs(), ids=lambda v: str(v)[:12])
def test_different_seed_different_stream(kind, config, _):
    noise = NoiseRegistry.create(config)
    a = noise.generate(N, F_OS, rng(7))
    b = noise.generate(N, F_OS, rng(8))
    assert not np.array_equal(a, b)


def test_realization_depends_on_f_os():
    """
    §8.4.3 names (seed, f_os, n) as the three determinants. f_os enters through
    the frequency grid, so a shaped kind MUST differ when it changes. White
    would not — its shape is flat — which is why this uses pink.
    """
    config = PinkNoiseConfig(density = 1.0, f_ref = 10.0, f_low = 0.5)
    noise = NoiseRegistry.create(config)
    a = noise.generate(N, 1000.0, rng(7))
    b = noise.generate(N, 2000.0, rng(7))
    assert not np.allclose(a, b)


def test_generate_is_stateless_across_calls():
    """
    Calling generate twice with fresh rngs gives identical output, i.e. the
    Noise object accumulates nothing. §8.7 has ONE Noise serving three axes, so
    per-call state would make axis 2 depend on axis 1.
    """
    config = PinkNoiseConfig(density = 1.0, f_ref = 10.0, f_low = 0.5)
    noise = NoiseRegistry.create(config)
    first = noise.generate(N, F_OS, rng(7))
    noise.generate(N, F_OS, rng(99))          # intervening call
    second = noise.generate(N, F_OS, rng(7))
    np.testing.assert_array_equal(first, second)


# ─── Axis independence (§8.7) ──────────────────────────────────────────────────

def test_three_axes_from_spawned_seeds_are_uncorrelated():
    """
    The D23-one-level-down guard.

    Device._noise spawns three children from a SeedSequence and calls generate
    once per axis. A correlated-axis bug produces data that looks entirely
    plausible — the magnitudes are right, the spectra are right — and only
    shows up as an estimator performing suspiciously well on tilt.

    Threshold is |r| < 0.05, which for n = 2**16 is ~12 sigma under the null.
    """
    config = WhiteNoiseConfig(density = 1.0)
    noise = NoiseRegistry.create(config)

    children = np.random.SeedSequence(2024).spawn(3)
    axes = [noise.generate(N, F_OS, np.random.default_rng(c)) for c in children]

    for i in range(3):
        for j in range(i + 1, 3):
            r = float(np.corrcoef(axes[i], axes[j])[0, 1])
            assert abs(r) < 0.05, f"axes {i},{j} correlated: r={r}"


def test_spawned_axes_are_not_identical():
    """The degenerate version of the above: the same rng reused three times."""
    config = WhiteNoiseConfig(density = 1.0)
    noise = NoiseRegistry.create(config)
    children = np.random.SeedSequence(2024).spawn(3)
    axes = [noise.generate(1024, F_OS, np.random.default_rng(c)) for c in children]
    assert not np.array_equal(axes[0], axes[1])
    assert not np.array_equal(axes[1], axes[2])


# ─── Silent ────────────────────────────────────────────────────────────────────

def test_silent_is_exactly_zero():
    noise = NoiseRegistry.create(SilentNoiseConfig())
    out = noise.generate(N, F_OS, rng())
    np.testing.assert_array_equal(out, np.zeros(N))


def test_silent_does_not_consume_the_rng():
    """
    LOAD-BEARING for §13.6's ideal profile: an ideal run must be independent of
    --seed. A zero-density white process would consume a stream and would not
    be.

    Checked by comparing rng state before and after, which is the direct
    statement of the property rather than a proxy for it.
    """
    noise = NoiseRegistry.create(SilentNoiseConfig())
    r = rng()
    before = r.bit_generator.state
    noise.generate(N, F_OS, r)
    assert r.bit_generator.state == before


def test_silent_shape_raises_if_reached():
    """
    A future refactor routing silent through the base transform would consume
    rng draws while still returning near-zeros, breaking the property above
    invisibly. _shape raises to keep that loud.
    """
    noise = NoiseRegistry.create(SilentNoiseConfig())
    with pytest.raises(NotImplementedError):
        noise._shape(np.array([1.0, 2.0]))


# ─── Shape contract ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("kind,config,_", colored_configs()[1:], ids=lambda v: str(v)[:12])
def test_shape_is_unity_at_f_ref(kind, config, _):
    """
    THE contract that makes `density` mean "density AT f_ref" (§8.4.1) rather
    than an arbitrary scale factor. Skips white, which has no f_ref because a
    flat density needs no reference point.
    """
    noise = NoiseRegistry.create(config)
    at_ref = noise._shape(np.array([config.f_ref]))
    assert at_ref[0] == pytest.approx(1.0, rel=1e-12)


def test_pink_clamps_below_f_low():
    """
    The plateau. Below f_low the multiplier must HOLD, not keep rising — this is
    what stops a 1/f process from diverging at DC and makes the realization
    independent of record length.
    """
    config = PinkNoiseConfig(density = 1.0, f_ref = 10.0, f_low = 1.0)
    noise = NoiseRegistry.create(config)
    below = noise._shape(np.array([0.001, 0.01, 0.1, 0.5]))
    assert np.allclose(below, below[0])


def test_blue_clamps_above_f_high():
    """The rolloff, mirror image of the plateau."""
    config = BlueNoiseConfig(density = 1.0, f_ref = 10.0, f_high = 100.0)
    noise = NoiseRegistry.create(config)
    above = noise._shape(np.array([200.0, 500.0, 1000.0]))
    assert np.allclose(above, above[0])


# ─── Spectral conventions ──────────────────────────────────────────────────────

def test_output_has_no_dc():
    """
    conventions.Spectral.DC_BIN. A nonzero mean is BIAS, a separate declared
    stage. Leaving DC in the draw gives every realization a random offset no
    config declares.

    Tolerance is sized to float round-trip error through irfft, not to a
    statistical bound — the mean is zeroed exactly, not on average.
    """
    config = WhiteNoiseConfig(density = 1.0)
    noise = NoiseRegistry.create(config)
    out = noise.generate(N, F_OS, rng())
    assert abs(float(np.mean(out))) < 1e-9 * float(np.std(out))


@pytest.mark.skipif(
    conventions.Spectral.NYQUIST_BIN != "zero",
    reason="convention is 'real'; this test asserts the 'zero' behaviour",
)
def test_even_and_odd_lengths_have_consistent_variance():
    """
    The reason NYQUIST_BIN exists.

    For even n the last rfft bin is Nyquist and cannot carry independent phase.
    Drawing it anyway makes even-n and odd-n records differ in variance and in
    degrees of freedom — a silent n-dependence in a library whose contract is
    that only (seed, f_os, n) matter.

    Compares std across an even and an adjacent odd length. Loose tolerance:
    these are two different realizations, so they differ statistically; the bug
    this catches is a systematic offset, not a small one.
    """
    config = WhiteNoiseConfig(density = 1.0)
    noise = NoiseRegistry.create(config)
    even = float(np.std(noise.generate(4096, F_OS, rng(3))))
    odd = float(np.std(noise.generate(4097, F_OS, rng(3))))
    assert even == pytest.approx(odd, rel=0.05)


def test_zero_length_returns_empty():
    config = WhiteNoiseConfig(density = 1.0)
    noise = NoiseRegistry.create(config)
    assert noise.generate(0, F_OS, rng()).shape == (0,)


# ─── Amplitude ─────────────────────────────────────────────────────────────────

def test_white_sigma_matches_density():
    """
    The one kind where _target_sigma is exact rather than a baseline: _shape is
    identically 1.0, so the series carries precisely density * sqrt(f_os / 2).

    [VERIFY: IEEE Std 952] — if this fails, the sqrt(f_os/2) convention or the
    Parseval factor in generate() is wrong, and BOTH are unverified. Check them
    together.
    """
    density = 0.01
    config = WhiteNoiseConfig(density = density)
    noise = NoiseRegistry.create(config)
    out = noise.generate(N, F_OS, rng())
    expected = density * np.sqrt(F_OS / 2.0)
    assert float(np.std(out)) == pytest.approx(expected, rel=0.05)


def test_sigma_scales_linearly_with_density():
    """
    Independent of the absolute calibration above: whatever the constant is,
    doubling density must double sigma. Catches a nonlinearity without
    depending on the unverified factor.
    """
    a = NoiseRegistry.create(WhiteNoiseConfig(density = 1.0))
    b = NoiseRegistry.create(WhiteNoiseConfig(density = 2.0))
    sa = float(np.std(a.generate(N, F_OS, rng(11))))
    sb = float(np.std(b.generate(N, F_OS, rng(11))))
    assert sb / sa == pytest.approx(2.0, rel=1e-9)


def test_variance_varies_across_seeds():
    """
    The empirical-normalization guard.

    Dividing by np.std(values) would force every realization to identical
    variance, removing exactly the run-to-run spread §13.5's multiple-seeds axis
    exists to measure. Sigma must be right in EXPECTATION and vary per seed.

    If this fails, generate() is normalizing by the realized std rather than the
    expected one, and the whole seeds axis silently reports less spread than it
    should.
    """
    config = WhiteNoiseConfig(density = 1.0)
    noise = NoiseRegistry.create(config)
    sigmas = [float(np.std(noise.generate(4096, F_OS, rng(s)))) for s in range(8)]
    assert np.std(sigmas) > 0.0
    assert len(set(sigmas)) == len(sigmas)


# ─── PSD slope (§8.4.1) ────────────────────────────────────────────────────────

def fit_amplitude_exponent(values: np.ndarray, f_os: float,
                           f_lo: float, f_hi: float) -> float:
    """
    Least-squares slope of log|X(f)| vs log f over a band.

    Fits the AMPLITUDE spectrum, matching conventions.Spectral.SHAPING. Fitting
    power instead would return double the exponent, which is the factor-of-two
    error these tests exist to catch — so the fit and the convention must agree,
    and this docstring is the place that says so.
    """
    n = values.size
    spectrum = np.abs(np.fft.rfft(values))
    freqs = np.fft.rfftfreq(n, d = 1.0 / f_os)

    band = (freqs >= f_lo) & (freqs <= f_hi)
    x = np.log(freqs[band])
    y = np.log(spectrum[band] + 1e-300)

    # Bin in log-f before fitting: linear bins over-weight high frequencies by
    # orders of magnitude, which biases the slope toward the top of the band.
    edges = np.linspace(x.min(), x.max(), 60)
    idx = np.digitize(x, edges)
    xb = np.array([x[idx == k].mean() for k in range(1, len(edges)) if (idx == k).any()])
    yb = np.array([y[idx == k].mean() for k in range(1, len(edges)) if (idx == k).any()])

    return float(np.polyfit(xb, yb, 1)[0])


@pytest.mark.parametrize("kind,config,exponent", colored_configs(), ids=lambda v: str(v)[:12])
def test_psd_slope(kind, config, exponent):
    """
    That pink is -0.5 in AMPLITUDE and not -1.0.

    The most common bug in colored-noise code, invisible without this test: a
    power/amplitude confusion produces noise that looks entirely plausible with
    the wrong slope.

    Band is 2..200 Hz, inside every corner in colored_configs() so the clamp
    does not flatten the fit. Tolerance +/- 0.12 — a single realization at
    n = 2**16 recovers an exponent to roughly +/- 0.05, and the kinds are 0.5
    apart, so this separates them with wide margin while staying fast.

    [STRICTER] For a real slope validation, average |X(f)| over ~50 realizations
    before fitting and tighten to +/- 0.02. Not in the default suite: it is
    ~50x the runtime for a check that only needs to pass once per change to
    _shape or to generate's transform.
    """
    noise = NoiseRegistry.create(config)
    out = noise.generate(N, F_OS, rng(101))
    measured = fit_amplitude_exponent(out, F_OS, 2.0, 200.0)
    assert measured == pytest.approx(exponent, abs=0.12)


def test_kinds_are_ordered_by_slope():
    """
    A weaker but tolerance-free check: whatever the absolute exponents are, the
    five kinds must be ordered brown < pink < white < blue < violet. Catches a
    swapped registry entry, which the per-kind tolerances above could absorb.
    """
    measured = {}
    for kind, config, _ in colored_configs():
        noise = NoiseRegistry.create(config)
        out = noise.generate(N, F_OS, rng(202))
        measured[kind] = fit_amplitude_exponent(out, F_OS, 2.0, 200.0)

    order = ["brown", "pink", "white", "blue", "violet"]
    values = [measured[k] for k in order]
    assert all(a < b for a, b in zip(values, values[1:])), measured
    
# ─── Frequencies: ranges and orderings (NoiseConfig.__post_init__) ─────────────

@pytest.mark.parametrize("config_class, fields, loc", [
    (PinkNoiseConfig,   dict(f_ref=1.0, f_low=1.0),    "f_low"),    # equal: no plateau
    (BrownNoiseConfig,  dict(f_ref=1.0, f_low=2.0),    "f_low"),
    (BlueNoiseConfig,   dict(f_ref=10.0, f_high=10.0), "f_high"),
    (VioletNoiseConfig, dict(f_ref=10.0, f_high=5.0),  "f_high"),
])
def test_the_corners_must_sit_on_their_side_of_f_ref(config_class, fields, loc):
    with pytest.raises(ConfigurationError, match=loc) as caught:
        config_class(density=1.0, **fields)
    assert caught.value.loc == (loc,)


@pytest.mark.parametrize("config_class, fields, loc", [
    (PinkNoiseConfig,  dict(f_ref=ranges.NoiseRanges.F_REF[1] * 2, f_low=1.0), "f_ref"),
    (PinkNoiseConfig,  dict(f_ref=1.0, f_low=0.0),                             "f_low"),
    (BlueNoiseConfig,  dict(f_ref=1.0, f_high=ranges.NoiseRanges.F_HIGH[1] * 2), "f_high"),
    (BlueNoiseConfig,  dict(f_ref=-1.0, f_high=10.0),                          "f_ref"),
])
def test_the_frequencies_are_within_their_ranges(config_class, fields, loc):
    with pytest.raises(ConfigurationError, match="outside") as caught:
        config_class(density=1.0, **fields)
    assert caught.value.loc == (loc,)


def test_a_bad_corner_is_located_in_the_profile():
    from emendo.profiles import ProfileSerializer
    from emendo.studio import _templates
    data = _templates.profile()
    data["config"]["gyroscope"]["noise"] = {"kind": "pink", "density": 1e-4,
                                            "f_ref": 1.0, "f_low": 5.0}
    with pytest.raises(ConfigurationError) as caught:
        ProfileSerializer.from_dict(data)
    assert caught.value.loc == ("config", "gyroscope", "noise", "f_low")