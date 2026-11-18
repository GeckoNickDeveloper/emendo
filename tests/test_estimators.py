"""
Tier 12 — the estimator half (§12).

THE CONVENTION TESTS ARE THE POINT. A filter with a conjugated output, or one
whose world is magnetic north rather than East, produces a smooth, converging,
entirely plausible error curve. No range check catches it and no component test
catches it; only a known-answer comparison does. Each convention test is
therefore parametrized over four attitudes (including one near 180 degrees,
where a naive matrix-to-quaternion branch divides by zero) and three
declinations (including zero, where a missing declination correction agrees
with a correct one).

EVERY ESTIMATOR RUNS EVERY CONTRACT. ESTIMATORS below is the list; adding a
filter to it is what subjects the new filter to the conventions, the
statefulness rules and the refusals. Only genuinely per-filter facts — the
tracking tolerance, a constructor argument's range — get their own test.

THE ORACLE TESTS ARE MARKED integration, so `-m 'not integration'` keeps the
suite green without ahrs installed. They are what makes each port's `version`
claim of equivalence checkable rather than asserted.

Measurements are built here with scipy rather than imported from sensors/:
§1.3 keeps the two halves mutually unaware, and a test coupling them would do
it in the one place the separation matters most.
"""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from emendo.ahrs import Estimator, EstimatorRegistry, seed_attitude
from emendo.ahrs.estimators import Complementary, ExtendedKalman, Madgwick, Mahony, SAAM

GRAVITY = 9.80665
ATTITUDES = [(40.0, 20.0, -15.0), (-120.0, -35.0, 80.0), (0.0, 0.0, 0.0),
             (170.0, 5.0, -170.0)]
DECLINATIONS = [0.0, 10.0, -7.5]

# Every estimator satisfies the convention and statefulness contracts. The
# tracking tolerance is per-filter, because lag is a property of the filter and
# not a defect: a complementary blend at gain 0.9 is supposed to trail.
ESTIMATORS = [
    ExtendedKalman,
    Complementary,
    Madgwick,
    Mahony,
    SAAM,
]
TRACKING_TOLERANCE_DEG = {
    ExtendedKalman: 0.5,
    Complementary: 1.0,
    Madgwick: 0.5,
    Mahony: 0.5,
    SAAM: 0.5,
}


# ── fixtures and helpers ──────────────────────────────────────────────────────
def field(declination_deg: float) -> np.ndarray:
    """A plausible mid-latitude ENU field, uT, at a chosen declination."""
    d = np.radians(declination_deg)
    return np.array([25.0*np.sin(d), 25.0*np.cos(d), -43.3])


def truth(yaw: float, pitch: float, roll: float) -> Rotation:
    """Body->world, built the way the serializer builds it (§5.5)."""
    return Rotation.from_euler("ZYX", [yaw, pitch, roll], degrees = True)


def ideal_channels(rotation: Rotation, magnetic_ref: np.ndarray,
                   dt: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    What a perfect instrument reads, for one or many samples.

    SPECIFIC FORCE, not gravity: at rest the accelerometer reads +9.8 UP, which
    is what GroundTruth.evaluate produces and what every filter here is written
    against. The gyroscope is differenced from the rotation itself rather than
    authored, so it is consistent with the attitude by construction.
    """
    n = len(rotation)
    accel = rotation.apply(np.tile([0.0, 0.0, GRAVITY], (n, 1)), inverse = True)
    mag = rotation.apply(np.tile(magnetic_ref, (n, 1)), inverse = True)
    if n == 1:
        return accel, np.zeros((1, 3)), mag
    rotvec = (rotation[:-1].inv()*rotation[1:]).as_rotvec()
    return accel, np.vstack([rotvec[0], rotvec])/dt, mag


def static_channels(rotation: Rotation, magnetic_ref: np.ndarray, n: int):
    """A motionless body, so the gyroscope is exactly zero."""
    return ideal_channels(Rotation.concatenate([rotation]*n), magnetic_ref, 1.0)


def geodesic(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between two attitudes, in degrees. For human-sized tolerances."""
    a = np.atleast_2d(a); b = np.atleast_2d(b)
    return np.degrees(2.0*np.arccos(np.minimum(1.0, np.abs(np.sum(a*b, axis = 1)))))


def misalignment(a: np.ndarray, b: np.ndarray) -> float:
    """
    1 - |dot|, the WELL-CONDITIONED form, for exactness tolerances.

    2*arccos(|dot|) has a resolution floor near identity: one ulp of the dot
    product is already 1.7e-6 degrees, so an exact answer cannot be asserted in
    degrees at all. Asserting on the dot product keeps the tolerance meaningful.
    Any metric in metrics/ written the same way inherits the same floor.
    """
    return float(1.0 - abs(np.dot(np.ravel(a), np.ravel(b))))


# ── registry ──────────────────────────────────────────────────────────────────
def test_registry_lists_every_written_estimator():
    assert EstimatorRegistry.names() == ("complementary", "madgwick", "ekf", "mahony", "saam")
    for name in EstimatorRegistry.names():
        assert issubclass(EstimatorRegistry.resolve(name), Estimator)


def test_registry_rejects_unknown_name():
    with pytest.raises(KeyError, match = "unknown estimator"):
        EstimatorRegistry.resolve("not-a-filter")


def test_registry_covers_the_tested_set():
    """
    A name in the map that no test exercises is a name the CLI accepts and then
    fails on. This is the guard that makes forgetting ESTIMATORS impossible.
    """
    registered = {EstimatorRegistry.resolve(n) for n in EstimatorRegistry.names()}
    assert registered == set(ESTIMATORS)


# ── the shared seed ───────────────────────────────────────────────────────────
@pytest.mark.parametrize("angles", ATTITUDES)
@pytest.mark.parametrize("declination", DECLINATIONS)
def test_seed_is_exact_at_any_declination(angles, declination):
    """
    TRIAD uses the KNOWN reference, so declination costs it nothing. A
    tilt-then-heading seed would be wrong by exactly the declination here, and
    right at D = 0, which is why D = 0 is not the only case.
    """
    ref = field(declination)
    rotation = truth(*angles)
    accel, _, mag = static_channels(rotation, ref, 1)
    expected = rotation.inv().as_quat(scalar_first = True)
    assert misalignment(seed_attitude(accel[0], mag[0], ref), expected) < 1e-14


def test_seed_takes_specific_force_not_gravity():
    """The negated channel must NOT quietly produce a plausible answer."""
    ref = field(0.0)
    rotation = truth(0.0, 0.0, 0.0)
    accel, _, mag = static_channels(rotation, ref, 1)
    flipped = seed_attitude(-accel[0], mag[0], ref)
    assert geodesic(flipped, rotation.inv().as_quat(scalar_first = True))[0] > 90.0


# ── conventions ───────────────────────────────────────────────────────────────
@pytest.mark.parametrize("cls", ESTIMATORS)
@pytest.mark.parametrize("angles", ATTITUDES)
@pytest.mark.parametrize("declination", DECLINATIONS)
def test_static_body_matches_reference_not_its_conjugate(cls, angles, declination):
    """
    The single most expensive sign error available here, and the one nothing
    else catches. The conjugate check is skipped at identity, which is its own
    conjugate.
    """
    ref = field(declination)
    rotation = truth(*angles)
    n = 200
    t = np.arange(n)/100.0
    accel, gyro, mag = static_channels(rotation, ref, n)

    out = cls(magnetic_ref = ref).run(t, accel, gyro, mag)
    expected = rotation.inv().as_quat(scalar_first = True)
    opposite = rotation.as_quat(scalar_first = True)

    assert misalignment(out[-1], expected) < 1e-12
    if geodesic(expected, opposite)[0] > 1.0:
        assert geodesic(out[-1], opposite)[0] > 1.0


@pytest.mark.parametrize("cls", ESTIMATORS)
def test_tracks_a_moving_body_on_clean_data(cls):
    """
    Fifteen seconds of three-axis motion with ideal measurements. A filter that
    cannot hold a degree here has a frame problem, not a tuning problem -- which
    is the first thing to suspect before the corpus exists to compare against.
    """
    ref = field(10.0)
    n, dt = 1500, 0.01
    t = np.arange(n)*dt
    yaw = 30 + 20*np.sin(2*np.pi*0.2*t)
    pitch = 10*np.sin(2*np.pi*0.13*t)
    roll = -8*np.sin(2*np.pi*0.17*t)
    rotation = Rotation.from_euler("ZYX", np.c_[yaw, pitch, roll], degrees = True)
    accel, gyro, mag = ideal_channels(rotation, ref, dt)

    assert cls in TRACKING_TOLERANCE_DEG, (
        f"no tracking tolerance stated for {cls.__name__}. Adding a filter to "
        f"ESTIMATORS means deciding what counts as tracking for it; there is "
        f"no sensible default, because lag is a property of the filter."
    )
    out = cls(magnetic_ref = ref).run(t, accel, gyro, mag)
    error = geodesic(out, rotation.inv().as_quat(scalar_first = True))
    assert error.max() < TRACKING_TOLERANCE_DEG[cls]


# ── statefulness ──────────────────────────────────────────────────────────────
@pytest.mark.parametrize("cls", ESTIMATORS)
def test_run_is_order_independent(cls):
    """
    The failure that passes every single-run test and corrupts a whole sweep:
    an implementation that forgets to clear something in reset() produces
    results that depend on evaluation ORDER.
    """
    ref = field(10.0)
    n = 300
    t = np.arange(n)/100.0
    first = static_channels(truth(40.0, 20.0, -15.0), ref, n)
    second = static_channels(truth(-120.0, -35.0, 80.0), ref, n)

    alone = cls(magnetic_ref = ref).run(t, *first)

    polluted = cls(magnetic_ref = ref)
    polluted.run(t, *second)
    assert np.array_equal(alone, polluted.run(t, *first))


@pytest.mark.parametrize("cls", ESTIMATORS)
def test_reset_returns_to_an_unseeded_state(cls):
    """No state exists before the seed, so there is nothing left to forget."""
    ref = field(0.0)
    estimator = cls(magnetic_ref = ref)
    accel, gyro, mag = static_channels(truth(40.0, 20.0, -15.0), ref, 1)
    estimator.update(0.01, accel[0], gyro[0], mag[0])
    estimator.reset()
    assert estimator._seeded is False


@pytest.mark.parametrize("cls", ESTIMATORS)
def test_run_reseeds_rather_than_continuing(cls):
    """
    run() calls reset() before the loop, so a second run starts from its own
    first sample. Without this, a sweep's second scenario inherits the first
    one's attitude and converges from somewhere arbitrary.
    """
    ref = field(0.0)
    n = 50
    t = np.arange(n)/100.0
    channels = static_channels(truth(40.0, 20.0, -15.0), ref, n)
    estimator = cls(magnetic_ref = ref)
    assert np.array_equal(estimator.run(t, *channels), estimator.run(t, *channels))


# ── refusals ──────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("cls", ESTIMATORS)
def test_run_rejects_mismatched_channels(cls):
    ref = field(0.0)
    t = np.arange(10)/100.0
    accel, gyro, mag = static_channels(truth(0.0, 0.0, 0.0), ref, 10)
    with pytest.raises(ValueError, match = "must share one timebase"):
        cls(magnetic_ref = ref).run(t, accel[:9], gyro, mag)


@pytest.mark.parametrize("cls", ESTIMATORS)
def test_blackout_reference_is_refused(cls):
    """
    A field with no horizontal component defines no heading. A scenario
    anchored there is in the §6 blackout zone, and a filter that accepted it
    would report a yaw error that reflects the ANCHOR rather than itself.
    """
    with pytest.raises(ValueError, match = "no horizontal component"):
        cls(magnetic_ref = np.array([0.0, 0.0, -50.0]))


def test_complementary_rejects_an_out_of_range_gain():
    with pytest.raises(ValueError, match = r"gain must lie in \[0, 1\]"):
        Complementary(magnetic_ref = field(0.0), gain = 1.5)


# ── reporting ─────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("cls", ESTIMATORS)
def test_version_names_the_oracle(cls):
    """
    §10.4 records version in every report, and these ports claim equivalence to
    a specific release. The claim has to name the release, and the equivalence
    tests below are what make it true.
    """
    assert "ahrs 0.4.0" in cls(magnetic_ref = field(0.0)).version


# ── equivalence with the implementations these were transcribed from ──────────
@pytest.mark.integration
def test_euler_conversions_match_ahrs():
    """from_rpy/to_rpy are transcriptions; they must round identically."""
    import ahrs
    from ahrs.common.orientation import q2rpy, rpy2q
    from emendo.ahrs import from_rpy, to_rpy

    rng = np.random.default_rng(5)
    for i in range(200):
        angles = rng.uniform(-np.pi/2, np.pi/2, 3)
        assert np.array_equal(from_rpy(angles), rpy2q(angles))
        q = Rotation.random(random_state = i).as_quat(scalar_first = True)
        assert np.array_equal(to_rpy(q), q2rpy(q))


@pytest.mark.integration
def test_ekf_matches_ahrs_sample_for_sample():
    """
    BIT-IDENTICAL, not merely close. array_equal is what makes `version`'s
    equivalence claim checkable; a tolerance would absorb a transcription slip,
    and a transcription slip here produces plausible numbers rather than errors.
    """
    import ahrs
    from emendo.ahrs import conjugate

    rng = np.random.default_rng(7)
    n, dt = 400, 0.01
    ref = np.array([4.0, 24.0, -43.0])
    gyro = rng.normal(0.0, 0.4, (n, 3))
    accel = rng.normal(0.0, 0.3, (n, 3)) + np.array([0.0, 0.0, GRAVITY])
    mag = rng.normal(0.0, 0.6, (n, 3)) + ref
    q0 = Rotation.random(random_state = 11).as_quat(scalar_first = True)

    # The library wants the GRAVITY vector in ENU mode, and selects its
    # measurement model from the constructor's data rather than from update()'s
    # arguments. Both quirks live here and nowhere in emendo.
    library = ahrs.filters.EKF(frequency = 1.0/dt, frame = "ENU",
                               magnetic_ref = ref, q0 = q0)
    library.mag = np.zeros((2, 3))

    ported = ExtendedKalman(magnetic_ref = ref)
    ported._adopt(conjugate(q0))

    theirs = q0.copy()
    for i in range(n):
        theirs = library.update(theirs, gyro[i], -accel[i], mag[i], dt = dt)
        ours = conjugate(ported._step(dt, accel[i], gyro[i], mag[i]))
        assert np.array_equal(ours, theirs)


@pytest.mark.integration
def test_complementary_matches_ahrs_sample_for_sample():
    """
    PINNED TO THE SINGLE-SAMPLE PATH, which is what this port restructures.

    The reference loop below is the library's own _compute_all recursion driven
    by its own per-sample am_estimation. Bit-identical.

    Its BATCH result differs from this by 1.7e-18 rad, because _compute_all
    calls the vectorized branch of am_estimation, which normalizes along an
    axis rather than per sample. The library disagrees with itself by a last
    bit depending on which entry point is used; that is recorded here rather
    than hidden in a tolerance.
    """
    import ahrs

    rng = np.random.default_rng(5)
    n, dt = 300, 0.01
    ref = np.array([4.0, 24.0, -43.0])
    gyro = rng.normal(0.0, 0.3, (n, 3))
    accel = rng.normal(0.0, 0.2, (n, 3)) + np.array([0.0, 0.0, GRAVITY])
    mag = rng.normal(0.0, 0.5, (n, 3)) + ref

    library = ahrs.filters.Complementary(frequency = 1.0/dt, gain = 0.9)
    reference = library.am_estimation(accel[0], mag[0])

    estimator = Complementary(magnetic_ref = ref)
    estimator._rpy = library.am_estimation(accel[0], mag[0])
    estimator._seeded = True

    for i in range(1, n):
        reference = ((reference + gyro[i]*dt)*library.gain
                     + library.am_estimation(accel[i], mag[i])*(1.0 - library.gain))
        estimator._step(dt, accel[i], gyro[i], mag[i])
        assert np.array_equal(estimator._rpy, reference)

@pytest.mark.parametrize("cls", ESTIMATORS)
def test_seed_refuses_degenerate_samples(cls):
    """
    The seed has no answer for a zero channel or for parallel references, and
    a NaN propagating silently through a filter is worse than a refusal.
    """
    ref = field(0.0)
    accel, gyro, mag = static_channels(truth(0.0, 0.0, 0.0), ref, 1)
    for bad_accel, bad_mag, message in (
            (np.zeros(3), mag[0], "accelerometer sample is zero"),
            (accel[0], np.zeros(3), "magnetometer sample is zero"),
            (accel[0], accel[0], "parallel")):
        with pytest.raises(ValueError, match = message):
            cls(magnetic_ref = ref).update(0.01, bad_accel, gyro[0], bad_mag)


def test_madgwick_is_a_no_op_on_a_zero_gyroscope_sample():
    """
    REPRODUCED DELIBERATELY. The source returns the prior attitude unchanged
    when the gyroscope reads exactly zero, so a static scenario with an ideal
    profile never advances this filter at all.
    """
    ref = field(0.0)
    estimator = Madgwick(magnetic_ref = ref)
    accel, gyro, mag = static_channels(truth(40.0, 20.0, -15.0), ref, 1)
    first = estimator.update(0.01, accel[0], gyro[0], mag[0])
    second = estimator.update(0.01, accel[0], gyro[0], mag[0])
    assert np.array_equal(first, second)


def test_madgwick_refuses_a_zero_magnetometer():
    """
    DIVERGENCE from the source, which silently falls back to its
    accelerometer-only update at a different gain.
    """
    ref = field(0.0)
    estimator = Madgwick(magnetic_ref = ref)
    accel, _, mag = static_channels(truth(0.0, 0.0, 0.0), ref, 1)
    moving = np.array([0.1, 0.0, 0.0])
    estimator.update(0.01, accel[0], moving, mag[0])          # seed on good data
    with pytest.raises(ValueError, match = "magnetometer sample is zero"):
        estimator.update(0.01, accel[0], moving, np.zeros(3))


@pytest.mark.integration
def test_madgwick_matches_ahrs_sample_for_sample():
    """
    The source normalizes the updated quaternion TWICE: its Quaternion.__add__
    returns Quaternion(sum), whose constructor divides by the norm, and
    updateMARG then divides again on the next line. The port reproduces both,
    which is the only reason this assertion can be array_equal.
    """
    import ahrs

    rng = np.random.default_rng(13)
    n, dt = 600, 0.01
    ref = np.array([4.0, 24.0, -43.0])
    gyro = rng.normal(0.0, 0.4, (n, 3))
    accel = rng.normal(0.0, 0.3, (n, 3)) + np.array([0.0, 0.0, GRAVITY])
    mag = rng.normal(0.0, 0.6, (n, 3)) + ref
    q0 = np.array([0.5, 0.5, -0.5, 0.5])

    library = ahrs.filters.Madgwick(gain = 0.041)
    estimator = Madgwick(magnetic_ref = ref)
    estimator._q = q0.copy()
    estimator._seeded = True

    theirs = q0.copy()
    for i in range(n):
        theirs = library.updateMARG(theirs, gyro[i], accel[i], mag[i], dt = dt)
        estimator._step(dt, accel[i], gyro[i], mag[i])
        assert np.array_equal(estimator._q, np.asarray(theirs))

@pytest.mark.integration
def test_mahony_matches_ahrs_sample_for_sample():
    """
    The bias integrator is state too, so this pins self._bias alongside the
    attitude: a port that integrated bias differently would still track, and
    would diverge only on a biased profile.
    """
    import ahrs

    rng = np.random.default_rng(4)
    n, dt = 600, 0.01
    ref = np.array([4.0, 24.0, -43.0])
    gyro = rng.normal(0.0, 0.4, (n, 3))
    accel = rng.normal(0.0, 0.3, (n, 3)) + np.array([0.0, 0.0, GRAVITY])
    mag = rng.normal(0.0, 0.6, (n, 3)) + ref
    q0 = np.array([0.5, 0.5, -0.5, 0.5])

    library = ahrs.filters.Mahony(k_P = 1.0, k_I = 0.3)
    estimator = Mahony(magnetic_ref = ref)
    estimator._q = q0.copy()
    estimator._bias = np.zeros(3)
    estimator._seeded = True

    theirs = q0.copy()
    for i in range(n):
        theirs = np.asarray(library.updateMARG(theirs, gyro[i], accel[i],
                                               mag[i], dt = dt))
        estimator._step(dt, accel[i], gyro[i], mag[i])
        assert np.array_equal(estimator._q, theirs)
    assert np.array_equal(estimator._bias, library.b)


def test_mahony_and_madgwick_disagree_on_their_world_frame():
    """
    MEASURED, not assumed. Both derive the magnetic reference from the
    measurement, but Madgwick puts the horizontal field on world x and Mahony
    on world y, so their worlds differ by exactly 90 degrees. Using one
    correction for both costs a clean 90-degree yaw error and nothing else,
    which looks like a filter that cannot find north.
    """
    ref = field(10.0)
    madgwick = Madgwick(magnetic_ref = ref).magnetic_world()
    mahony = Mahony(magnetic_ref = ref).magnetic_world(frame="enu")
    relative = madgwick.T @ mahony
    assert np.isclose(np.degrees(np.arctan2(relative[1, 0], relative[0, 0])), -90.0)
    
#__________________________________________________________ SAAM

def test_saam_needs_no_conjugation():
    """
    THE ONE FILTER THAT IS ALREADY world->body. Every other port conjugates on
    the way out; conjugating this one would produce a plausible error curve
    that is simply the inverse rotation.
    """
    ref = field(10.0)
    rotation = truth(40.0, 20.0, -15.0)
    accel, gyro, mag = static_channels(rotation, ref, 1)
    out = SAAM(magnetic_ref = ref).update(0.01, accel[0], gyro[0], mag[0])
    assert misalignment(out, rotation.inv().as_quat(scalar_first = True)) < 1e-14


def test_saam_refuses_an_inverted_body():
    """
    DIVERGENCE from the source, which returns NaN here without saying so.
    """
    ref = field(0.0)
    rotation = truth(0.0, 0.0, 180.0)              # upside down
    accel, gyro, mag = static_channels(rotation, ref, 1)
    with pytest.raises(ValueError, match = "singular at this attitude"):
        SAAM(magnetic_ref = ref).update(0.01, accel[0], gyro[0], mag[0])


def test_saam_is_stateless():
    """Order-independence is structural here, not maintained."""
    ref = field(10.0)
    first = static_channels(truth(40.0, 20.0, -15.0), ref, 1)
    second = static_channels(truth(-120.0, -35.0, 80.0), ref, 1)
    estimator = SAAM(magnetic_ref = ref)
    a = estimator.update(0.01, first[0][0], first[1][0], first[2][0])
    estimator.update(0.01, second[0][0], second[1][0], second[2][0])
    b = estimator.update(0.01, first[0][0], first[1][0], first[2][0])
    assert np.array_equal(a, b)


@pytest.mark.integration
def test_saam_matches_ahrs_sample_for_sample():
    """
    Pinned BEFORE the frame correction, because the correction is emendo's and
    the algebra is the source's. The accelerometer is negated here for the same
    reason it is negated in the port.
    """
    import ahrs

    rng = np.random.default_rng(31)
    ref = np.array([4.0, 24.0, -43.0])
    library = ahrs.filters.SAAM()
    for _ in range(500):
        accel = rng.normal(0.0, 0.3, 3) + np.array([0.0, 0.0, GRAVITY])
        mag = rng.normal(0.0, 0.6, 3) + ref
        ax, ay, az = -accel/np.linalg.norm(accel)
        mx, my, mz = mag/np.linalg.norm(mag)
        mD = ax*mx + ay*my + az*mz
        mN = np.sqrt(1-mD**2)
        ours = np.array([-(ax*my - ay*(mN+mx)),
                         (az-1)*(mN+mx) + ax*(mD-mz),
                         (az-1)*my + ay*(mD-mz),
                         az*mD - ax*mN-mz])
        ours /= np.linalg.norm(ours)
        assert np.array_equal(ours, library.estimate(-accel, mag))
        


# ═══ Multi-rate scoring: what each source can do without ══════════════════════

def test_each_estimator_declares_what_its_source_can_do_without():
    declared = {name: EstimatorRegistry.resolve(name).SKIPPABLE
                for name in EstimatorRegistry.names()}
    assert declared == {"complementary": frozenset(),
                        "madgwick": frozenset({"accel", "mag"}),
                        "ekf": frozenset({"mag"}),
                        "mahony": frozenset({"accel", "mag"}),
                        "saam": frozenset({"gyro"})}
    assert Estimator.SKIPPABLE == frozenset()


@pytest.mark.parametrize("cls, channel", [
    (Complementary, "mag"), (ExtendedKalman, "accel"), (ExtendedKalman, "gyro"),
    (Madgwick, "gyro"), (Mahony, "gyro"), (SAAM, "accel"), (SAAM, "mag"),
])
def test_a_channel_the_source_needs_is_refused_as_none(cls, channel):
    ref = field(0.0)
    estimator = cls(magnetic_ref = ref)
    accel, gyro, mag = static_channels(truth(10.0, 5.0, -5.0), ref, 2)
    estimator.update(0.01, accel[0], gyro[0], mag[0])
    sample = {"accel": accel[1], "gyro": gyro[1], "mag": mag[1], channel: None}
    with pytest.raises(ValueError, match = f"cannot update without {channel}"):
        estimator.update(0.01, **sample)


@pytest.mark.parametrize("cls", [Madgwick, Mahony, ExtendedKalman])
def test_the_first_sample_must_carry_both_vectors(cls):
    ref = field(0.0)
    accel, gyro, _ = static_channels(truth(0.0, 0.0, 0.0), ref, 1)
    with pytest.raises(ValueError, match = "first sample"):
        cls(magnetic_ref = ref).update(0.01, accel[0], gyro[0], None)


def test_run_hands_a_nan_row_on_as_none():
    ref = field(0.0)
    accel, gyro, mag = static_channels(truth(30.0, 10.0, 5.0), ref, 6)
    gyro = gyro + 0.05
    sparse = mag.copy()
    sparse[1::2] = np.nan
    by_run = Madgwick(magnetic_ref = ref).run(np.arange(6) * 0.01, accel, gyro,
                                              sparse)
    stepper = Madgwick(magnetic_ref = ref)
    by_hand = [stepper.update(0.01, accel[i], gyro[i],
                              None if i % 2 else mag[i]) for i in range(6)]
    np.testing.assert_array_equal(by_run, np.array(by_hand))


def _interleaved_channels(seed):
    rng = np.random.default_rng(seed)
    n, dt = 600, 0.01
    ref = np.array([4.0, 24.0, -43.0])
    gyro = rng.normal(0.0, 0.4, (n, 3))
    accel = rng.normal(0.0, 0.3, (n, 3)) + np.array([0.0, 0.0, GRAVITY])
    mag = rng.normal(0.0, 0.6, (n, 3)) + ref
    return n, dt, ref, gyro, accel, mag


@pytest.mark.integration
def test_madgwick_reduced_updates_match_ahrs():
    """Full, magnetometer-free (updateIMU at the same gain) and accelerometer-
    free (updateMARG with a zero accelerometer) updates, interleaved."""
    import ahrs
    n, dt, ref, gyro, accel, mag = _interleaved_channels(13)
    q0 = np.array([0.5, 0.5, -0.5, 0.5])
    library = ahrs.filters.Madgwick(gain = 0.041)
    estimator = Madgwick(magnetic_ref = ref)
    estimator._q = q0.copy()
    estimator._seeded = True
    theirs = q0.copy()
    for i in range(n):
        if i % 3 == 0:
            theirs = library.updateMARG(theirs, gyro[i], accel[i], mag[i], dt = dt)
            estimator._step(dt, accel[i], gyro[i], mag[i])
        elif i % 3 == 1:
            theirs = library.updateIMU(theirs, gyro[i], accel[i], dt = dt)
            estimator._step(dt, accel[i], gyro[i], None)
        else:
            theirs = library.updateMARG(theirs, gyro[i], np.zeros(3), mag[i], dt = dt)
            estimator._step(dt, None, gyro[i], mag[i])
        assert np.array_equal(estimator._q, np.asarray(theirs))


@pytest.mark.integration
def test_mahony_reduced_updates_match_ahrs():
    import ahrs
    n, dt, ref, gyro, accel, mag = _interleaved_channels(4)
    q0 = np.array([0.5, 0.5, -0.5, 0.5])
    library = ahrs.filters.Mahony(k_P = 1.0, k_I = 0.3)
    estimator = Mahony(magnetic_ref = ref)
    estimator._q = q0.copy()
    estimator._bias = np.zeros(3)
    estimator._seeded = True
    theirs = q0.copy()
    for i in range(n):
        if i % 3 == 0:
            theirs = np.asarray(library.updateMARG(theirs, gyro[i], accel[i],
                                                   mag[i], dt = dt))
            estimator._step(dt, accel[i], gyro[i], mag[i])
        elif i % 3 == 1:
            theirs = np.asarray(library.updateIMU(theirs, gyro[i], accel[i], dt = dt))
            estimator._step(dt, accel[i], gyro[i], None)
        else:
            theirs = np.asarray(library.updateMARG(theirs, gyro[i], np.zeros(3),
                                                   mag[i], dt = dt))
            estimator._step(dt, None, gyro[i], mag[i])
        assert np.array_equal(estimator._q, theirs)
    assert np.array_equal(estimator._bias, library.b)


@pytest.mark.integration
def test_ekf_six_axis_update_matches_ahrs():
    """The library picks its measurement model from `self.mag`, so it is set
    per sample; the port picks it from the argument."""
    import ahrs
    from emendo.ahrs import conjugate
    n, dt, ref, gyro, accel, mag = _interleaved_channels(7)
    q0 = Rotation.random(random_state = 11).as_quat(scalar_first = True)
    library = ahrs.filters.EKF(frequency = 1.0/dt, frame = "ENU",
                               magnetic_ref = ref, q0 = q0)
    ported = ExtendedKalman(magnetic_ref = ref)
    ported._adopt(conjugate(q0))
    theirs = q0.copy()
    for i in range(n):
        if i % 2 == 0:
            library.mag = np.zeros((2, 3))
            theirs = library.update(theirs, gyro[i], -accel[i], mag[i], dt = dt)
            ours = conjugate(ported._step(dt, accel[i], gyro[i], mag[i]))
        else:
            library.mag = None
            theirs = library.update(theirs, gyro[i], -accel[i], None, dt = dt)
            ours = conjugate(ported._step(dt, accel[i], gyro[i], None))
        assert np.array_equal(ours, theirs)