# emendo — user manual

For emendo **1.3.0**. The [README](README.md) says what emendo is and why it
exists; this manual says how to use it, from writing the two files to reading
a report.

1. [Getting started](#1-getting-started)
2. [Scenarios](#2-scenarios)
3. [Profiles](#3-profiles)
4. [Authoring with emendo studio](#4-authoring-with-emendo-studio)
5. [Simulating runs](#5-simulating-runs)
6. [Writing a filter](#6-writing-a-filter)
7. [Evaluating filters](#7-evaluating-filters)
8. [Reading the results](#8-reading-the-results)
9. [Metrics on your own data](#9-metrics-on-your-own-data)
10. [Conventions](#10-conventions)
11. [Common errors](#11-common-errors)

---

## 1. Getting started

```sh
pip install -e '.[dev]'        # from a clone; Python 3.12+
```

Every run starts from two JSON files: a **scenario** (what the body did) and a
**profile** (what measured it). With those, three lines give a run and a
report:

```python
from emendo.bench import simulate, evaluate, Cold

run = simulate("scenario.json", "profile.json", seed = 0)
result = evaluate(Complementary(k = 0.5), run, start = Cold())
print(result.summary())
```

`Complementary` is the filter written in [section 6](#6-writing-a-filter); any
subclass of `BaseEstimator` takes its place. The rest of this manual is those
three lines in detail.

---

## 2. Scenarios

A scenario is the whole situation: where on Earth, when, how the body moved,
what disturbed the field, and what the author would consider unacceptable.

### 2.1 The file

```json
{
  "schema_version": 1,
  "name": "figure-eight",
  "description": "a slow figure eight after a 5 s rest",
  "version": "1",
  "derived_from": "",
  "config": {
    "authored": {
      "anchor": [45.0, 9.0, 120.0],
      "date": 2026.5,
      "rest": {"before": 5.0, "after": 2.0},
      "position": {
        "t":      [0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
        "values": [[0, 0, 0], [2, 1, 0], [4, 0, 0], [2, -1, 0], [0, 0, 0], [0, 0, 0]]
      },
      "attitude": {
        "t":      [0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
        "values": [[0, 0, 0], [5, 0, 30], [0, 0, 0], [-5, 0, -30], [0, 0, 0], [0, 0, 0]]
      }
    },
    "kinematic": "quintic",
    "attitude": "clamped_spline",
    "magnetic": "anchor",
    "spline_order": 5,
    "endpoint_conditions": {"start": "clamped", "end": "clamped"}
  },
  "limits": {"max_velocity": 3.0, "max_angular_rate": 1.0, "enforce": "warn"}
}
```

`description`, `version` and `derived_from` are free text and may be omitted;
`limits` may be omitted too.

### 2.2 Timelines

The motion is authored as **keyframes**: times and values, joined by a spline.

| Timeline | Values | Unit, frame |
|---|---|---|
| `position` | `[x, y, z]` per keyframe | m, ENU, relative to the anchor |
| `attitude` | `[roll, pitch, yaw]` per keyframe | degrees, intrinsic ZYX of body → world |

- **Times** start at 0, increase strictly, and describe the **motion only**:
  rests are added around them (section 2.5). Position and attitude may use
  different keyframes, but both must **end at the same time**.
- **Yaw is measured from East, counter-clockwise** (ENU). A body facing North
  has yaw 90°. This is not a compass heading.
- A run lasts at most 3600 s, rests included; a timeline holds 2 to 10 000
  keyframes, but its generator may need more (below).

### 2.3 Generators

Three selectors say how the keyframes are read.

| `kinematic` | `spline_order` | min. keyframes | rest allowed | What it does |
|---|---|---|---|---|
| `cubic` | 3 | 4 | no | C² position spline; acceleration steps at a rest |
| `quintic` | 5 | 6 | yes | C⁴ position spline; starts and stops at rest |

| `attitude` | reads | rest allowed | What it does |
|---|---|---|---|
| `spline` | roll, pitch, yaw | no | rotation spline through the keyframes |
| `clamped_spline` | roll, pitch, yaw | yes | the same, with zero angular rate at both ends |
| `velocity_aligned` | roll only | no | nose along the velocity, the authored roll on top: the aircraft case |

`magnetic` is `anchor`: the World Magnetic Model (WMM2025) at the anchor, plus
any dipoles. `endpoint_conditions` is `clamped` at both ends, the only
condition currently supported; it may be omitted.

### 2.4 Anchor and date

`anchor` is `[latitude °, longitude °, altitude m]` on WGS-84: it fixes gravity
and the magnetic field for the whole run. `date` is a decimal year inside the
WMM2025 window, **2025.0 ≤ date < 2030.0**. Near the magnetic poles the field
is almost vertical and fixes no heading; the run's metadata says so
(`magnetic_blackout_zone`, `magnetic_caution_zone`).

### 2.5 Rests

```json
"rest": {"before": 5.0, "after": 2.0}
```

The first pose is held for `before` seconds and the last for `after`, with the
body exactly still while the instruments keep running. A **cold start needs a
rest before the motion** (section 7.2). A rest needs generators that stop at
their ends: `quintic` and `clamped_spline`. The [README](README.md#rest-phases)
explains why repeated keyframes are not a substitute.

### 2.6 Magnetic disturbances

**Hard iron** is a magnetised part of the vehicle itself: an offset added to
the magnetometer, in the body frame. It is a timeline like the others, on the
motion's times and ending with them, linear between keyframes and held
through the rests:

```json
"hard_iron": {"t": [0.0, 4.0, 6.0, 10.0],
              "values": [[0, 0, 0], [0, 0, 0], [30, -5, 0], [30, -5, 0]]}
```

Values are µT, each within ±500. Omit the key for no hard iron.

**Dipoles** are magnets in the world — a parked car, a steel beam — modelled as
uniformly magnetised cylinders:

```json
"dipoles": [{"centre": [3.0, 1.0, 0.0], "heading": 90.0, "dip": 0.0,
             "diameter": 0.05, "length": 0.2, "intensity": 2.0e5, "enabled": true}]
```

| Key | Meaning |
|---|---|
| `centre` | ENU m, relative to the anchor |
| `heading` | the south-to-north axis, **clockwise from North** like a compass, [0, 360) |
| `dip` | below the horizontal, [-90, 90] |
| `diameter`, `length` | m, 1 mm to 10 m |
| `intensity` | µT, \|B\| at the centre, > 0 and ≤ 5·10⁶ |
| `enabled` | `false` keeps the magnet in the file and out of the field |

At most 32 dipoles. Note that a dipole's heading is a compass heading, while
attitude yaw (section 2.2) is not.

### 2.7 Limits

Limits are what the author would consider an unacceptable trajectory. They are
checked exactly, on the splines themselves, not on samples.

| Key | Unit | Name in the report |
|---|---|---|
| `max_velocity` | m/s | `speed` |
| `max_acceleration` | m/s², kinematic | `accel` |
| `max_lateral_acceleration` | m/s², across the velocity | `lateral` |
| `max_jerk` | m/s³ | `jerk` |
| `max_angular_rate` | **rad/s** | `rate` |
| `zone` | `{"x": [min, max], "y": [...], "z": [...]}`, ENU m | `volume` |

Every limit is optional. `enforce` says what a violation means:

- `"warn"` (default): the run is built and marked violated (`run.violated`,
  `result.violated`, and a line in the summary).
- `"reject"`: nothing is built or scored; `simulate`, `truth` and `evaluate`
  raise `ConstraintViolationError`, whose `.report` holds the exact peaks.

---

## 3. Profiles

A profile is the instrument: how fast it samples and how each of its three
sensors errs. It is reusable: one profile runs against every scenario.

### 3.1 The file

```json
{
  "schema_version": 1,
  "name": "mems-consumer",
  "description": "",
  "version": "1",
  "config": {
    "sampling": {"frequency": 200.0, "oversampling": 4, "aliasing": false,
                 "filter_order": 4},
    "accelerometer": {
      "noise": {"kind": "white", "density": 2.0e-3},
      "bias": [0.02, -0.01, 0.03],
      "saturation": 156.9, "quantisation_bits": 16
    },
    "gyroscope": {
      "noises": [{"kind": "white", "density": 1.0e-4},
                 {"kind": "pink", "density": 5.0e-5, "f_ref": 1.0, "f_low": 0.01}],
      "bias": [0.002, 0.0, -0.001], "bias_drift": [1.0e-5, 0.0, 0.0],
      "bias_limit": 0.01
    },
    "magnetometer": {
      "noise": {"kind": "white", "density": 0.1},
      "soft_iron": [[1.02, 0.01, 0.0], [0.01, 0.98, 0.0], [0.0, 0.0, 1.0]],
      "decimation": 2
    }
  }
}
```

### 3.2 Sampling

| Key | Default | Meaning |
|---|---|---|
| `frequency` | — | Hz, 1 to 10 000: the output rate before per-sensor decimation |
| `oversampling` | 1 | 1 to 64: the internal rate is `frequency × oversampling` |
| `aliasing` | `false` | `true` **skips** the anti-alias filter, to study an instrument without one |
| `filter_order` | 4 | 1 to 10: Butterworth order of the anti-alias filter |

### 3.3 What happens to a channel

Every sensor applies the same stages, in this order, on the oversampled grid:

1. the ideal reading, from the ground truth;
2. noise, per axis;
3. linear offsets — bias, or for the magnetometer hard iron and soft iron;
4. saturation;
5. quantisation;
6. the anti-alias filter, unless `aliasing` is `true`;
7. decimation to the sensor's own rate, `frequency / decimation`.

The order matters: noise added after the filter would not be band-limited, and
quantising before clipping is a different signal. The filter also delays each
sensor slightly; that delay stays in the data and the metadata records it.

### 3.4 Noise

Each sensor declares exactly one of `noise` (one process) or `noises` (a list
of at least two, summed). Every process is independent and seeded from the
run's seed.

| `kind` | Fields | Spectrum |
|---|---|---|
| `silent` | — | no noise at all |
| `white` | `density` | flat |
| `pink` | `density`, `f_ref`, `f_low` | 1/f, flat below `f_low` |
| `brown` | `density`, `f_ref`, `f_low` | 1/f², flat below `f_low` |
| `blue` | `density`, `f_ref`, `f_high` | rising as f, flat above `f_high` |
| `violet` | `density`, `f_ref`, `f_high` | rising as f², flat above `f_high` |

`density` is in the channel's unit per √Hz — (m/s²)/√Hz, (rad/s)/√Hz, µT/√Hz —
and is the value at `f_ref` Hz for the coloured kinds. The corners must satisfy
`f_low < f_ref < f_high`, and `f_ref` must sit below the oversampled Nyquist
frequency. A misspelled field is refused with both halves of the diagnosis:
the field that is missing and the one that is unknown.

### 3.5 Sensor fields

| Key | Sensors | Default | Meaning |
|---|---|---|---|
| `decimation` | all | 1 | 1 to 64: this sensor samples at `frequency / decimation` |
| `saturation` | all | none | symmetric clipping, channel units |
| `quantisation_bits` | all | none | ADC resolution; needs a range: `saturation` or the next key |
| `quantisation_full_scale` | all | `saturation` | the ADC's range, when it differs from the clipping limit |
| `bias` | accelerometer, gyroscope | none | per-axis constant offset |
| `bias_drift` | gyroscope | none | rad/s², per axis: the bias becomes `bias + drift · t` |
| `bias_limit` | gyroscope | none | rad/s: the drifting bias is clamped at ± this |
| `soft_iron` | magnetometer | none | 3×3 matrix applied to the field |

Hard iron is not a profile field: it belongs to the vehicle in a situation,
so it is authored in the scenario (section 2.6). The gyroscope's bias is
published as truth (`gyro_bias_ref`) so a filter's bias estimate can be scored.

**Decimations should divide one another** (1, 2, 4… or 1, 3, 6…). An
evaluation runs on the fastest sensor's grid, and a slower sensor's samples
must fall on it exactly; one that does not nest is refused rather than
interpolated.

---

## 4. Authoring with emendo studio

Scenarios and profiles can be written by hand, or in emendo studio, the
authoring frontend: `emendo studio` serves it on 127.0.0.1. For how to use it,
see the [emendo studio manual](STUDIO_MANUAL_URL).

---

## 5. Simulating runs

```python
from emendo.bench import truth, simulate, load_run

run = simulate("scenario.json", "profile.json", seed = 42)   # ground truth + measurements
reference = truth("scenario.json", "profile.json")          # ground truth only
run.save("run.zip")
again = load_run("run.zip")
```

- `scenario` and `profile` are each a path or an object already loaded with
  `ScenarioSerializer` / `ProfileSerializer`. The same functions exist as
  `Run.simulate`, `Run.truth` and `Run.load`, and as `emendo.simulate`, etc.
- **The seed** is one non-negative integer; it fixes every noise process. The
  same files and seed give the same arrays **bit for bit** — on the same
  numpy and scipy versions, which the run's metadata records.
- **A run is read-only**: `run.arrays` maps each name to an array that cannot
  be written, and `run.metadata` returns a copy. `run.truth_only` and
  `run.violated` say what kind of run it is.
- **It says what it built**: one line on stderr, with the run's length and
  how long it took, and an orange `CONSTRAINTS VIOLATED` line if the
  trajectory broke a `warn` limit. `verbose = False` silences it.
- A refused file names itself and the offending field, e.g.
  `profile.json: gyroscope noise kind 'pinkk' is not registered; …`.

What a run contains is listed in the [README](README.md#output).

---

## 6. Writing a filter

A filter is a subclass of `emendo.ahrs.BaseEstimator`. emendo owns the loop:
it starts the filter, then hands it one sample at a time, in order.

### 6.1 The contract

| Declared on the class | Required | Meaning |
|---|---|---|
| `name` | yes | the algorithm; an instance may override it (`name=`) |
| `version` | yes | your implementation's version, recorded in every report |
| `USES` | yes | frozenset of `"accel"`, `"gyro"`, `"mag"`: what it reads |
| `SKIPPABLE` | no | subset of `USES` that may be missing at an instant |
| `WARM_START` | no | `True` if `start_warm` is implemented |
| `COVARIANCE_FRAME` | no | `"world"` (default) or `"body"` |

| Method | Required | Called with | Returns |
|---|---|---|---|
| `params` (property) | yes | — | your tuning, as a JSON dict |
| `start_cold(env, t, accel, gyro, mag)` | yes | the whole initial rest | the attitude at its end |
| `start_warm(env, q0)` | if `WARM_START` | the start attitude | nothing |
| `update(dt, accel, gyro, mag)` | yes | one sample | the attitude |
| `bias()` | no | after every start and update | gyroscope bias (3,), rad/s, or `None` |
| `covariance()` | no | after every start and update | attitude covariance (3, 3), rad², or `None` |

- **Attitudes** are `(4,)` quaternions, scalar first (w, x, y, z), **world →
  body**. A body → world answer gives a plausible-looking but wrong error.
- **Channels** are `(3,)` arrays in the body frame (FLU), in m/s², rad/s and µT.
  The accelerometer reads specific force: at rest it points **up**.
- **`None`** arrives for a channel outside `USES`, always; and, under
  `missing = "skip"`, for a channel in `SKIPPABLE` that has no sample now. In
  the cold-start block, a missing sample is a row of NaN instead.
- **`env`** has `magnetic_reference` (ENU, µT) and `gravity_magnitude` (m/s²)
  for the run. Never hard-code the place: one instance scores runs anywhere.
- **A start re-initialises everything.** One instance can be scored on many
  runs; there is no `reset()`.
- **Inputs are read-only.** Copy before modifying.
- **Tuning is a constructor argument, never a hidden default**, and `params`
  returns it so the report says exactly what was scored.

Mistakes in the declarations are caught when the class is defined: a
`SKIPPABLE` outside `USES`, `WARM_START` without `start_warm`, or an unknown
channel name raise `TypeError` at the `class` statement.

### 6.2 A complete filter

A complementary filter: integrate the gyroscope, and pull the estimate towards
the attitude the accelerometer and magnetometer imply, at `k` per second.

```python
import numpy as np
from scipy.spatial.transform import Rotation

from emendo.ahrs import BaseEstimator


def triad(accel, mag, field):
    """World -> body attitude from one specific force and one field reading."""
    up, east = np.array([0.0, 0.0, 1.0]), np.cross(np.array([0.0, 0.0, 1.0]), field)
    b1 = accel / np.linalg.norm(accel)            # at rest, specific force points up
    b2 = np.cross(b1, mag); b2 /= np.linalg.norm(b2)
    r2 = east / np.linalg.norm(east)
    body_to_world = (np.c_[up, r2, np.cross(up, r2)]
                     @ np.c_[b1, b2, np.cross(b1, b2)].T)
    return Rotation.from_matrix(body_to_world).inv()


class Complementary(BaseEstimator):
    """Integrate the gyroscope; pull towards accel + mag at `k` per second."""
    name = "complementary"
    version = "1.0"
    USES = frozenset({"accel", "gyro", "mag"})
    SKIPPABLE = frozenset({"accel", "mag"})       # no correction without them
    WARM_START = True

    def __init__(self, *, k, name = None):
        super().__init__(name = name)
        self.k = k

    @property
    def params(self):
        return {"k": self.k}

    def start_cold(self, env, t, accel, gyro, mag):
        self.field = env.magnetic_reference
        self.R = triad(np.nanmean(accel, axis = 0), np.nanmean(mag, axis = 0),
                       self.field)
        return self.R.as_quat(scalar_first = True)

    def start_warm(self, env, q0):
        self.field = env.magnetic_reference
        self.R = Rotation.from_quat(q0, scalar_first = True)

    def update(self, dt, accel, gyro, mag):
        self.R = Rotation.from_rotvec(gyro * dt).inv() * self.R     # predict
        if accel is not None and mag is not None:                    # correct
            pull = (self.R.inv() * triad(accel, mag, self.field)).as_rotvec()
            self.R = self.R * Rotation.from_rotvec(min(self.k * dt, 1.0) * pull)
        return self.R.as_quat(scalar_first = True)
```

The cold start averages the whole rest (`nanmean`, because under `"skip"` a
slower sensor's untaken samples are NaN rows). Scored at two gains on a moving
run, the higher gain does worse during the motion: it trusts an accelerometer
that also reads the body's acceleration. That is the kind of finding emendo is
for.

---

## 7. Evaluating filters

```python
import numpy as np
from emendo.bench import evaluate, Cold, Warm

result = evaluate(
    {"slow": Complementary(k = 0.5), "fast": Complementary(k = 5.0)},
    run,                                   # a Run, or the path to a saved one
    start = Cold(),                        # or Warm(...)
    missing = "repeat",                    # or "skip"
    dynamic_threshold = 1.0,               # m/s²
    dipole_threshold = 1.0,                # µT
    gimbal_limit = np.deg2rad(85.0),       # rad
    verbose = True,                        # progress on stderr
)
```

Every keyword is optional; the values above are the defaults, and the report
records the ones used.

While it runs, `evaluate` prints the run it is scoring, then each filter in
turn: a progress bar while it runs, then a result line — green with its time,
total error and convergence, or orange with the reason it was refused. The
bar and the colours appear only in a terminal (and colour not under
`NO_COLOR`); piped or logged, the same lines arrive as plain text. Output
goes to stderr, so whatever your script prints stays its own.

### 7.1 Labels

Filters are given as one estimator, a list, or a dict. In a dict the key is the
label; otherwise the filter's `name`. Labels must be unique and made of letters,
digits, `.`, `_` and `-`, without `__` (they name files in the series archive).
To score one filter at several tunings, use a dict or `name=`:

```python
evaluate([Complementary(k = 0.5, name = "slow"), Complementary(k = 5.0, name = "fast")], run)
```

Everything — labels, versions, params, thresholds, the start — is checked
before the first filter runs.

### 7.2 Starts

One start per evaluation, the same for every filter. Scoring begins at the end
of the scenario's initial rest (at 0 without one), and every time in the
report counts from there.

- **`Cold()`** (default): each filter receives the whole rest at once and
  initialises itself. The scenario must declare `rest.before`.
- **`Warm()`**: each filter receives the true attitude at `t = 0` and skips the
  rest. Needs `WARM_START = True`.
- **`Warm(offset = (axis, deg))`**: the same, wrong by `deg` about the world
  axis `axis`, so recovery from a known error can be measured. `[0, 0, 1]` is a
  pure heading error; `[1, 0, 0]` a pure tilt.

To compare both starts, evaluate twice.

### 7.3 Missing samples

Sensors may sample at different rates. The run is scored on the **fastest**
sensor's grid, and `missing` says what a slower sensor gives between its
samples: `"repeat"` its last sample again, `"skip"` nothing (`None`). On a run
where every sensor shares one rate, the two are identical.

### 7.4 Refusals

A filter that cannot be scored fairly is **refused**: its report entry carries
`name`, `version`, `params`, `start` and `refused`, and no scores.

| `refused` | Cause |
|---|---|
| `warm start unsupported` | a `Warm` start, without `WARM_START` |
| `skip unsupported: mag` | under `"skip"`, a gap in a channel in `USES` but not in `SKIPPABLE` |
| `invalid estimate at t=… s` | an answer that is not a finite, non-zero `(4,)` |
| `invalid bias at t=… s`, `invalid covariance …` | a malformed or singular claim |

A non-unit quaternion is normalised, not refused. A `bias()` or
`covariance()` that answers `None` even once simply skips that metric. An
**exception** raised by your filter is not caught: it is a bug, and the
traceback points at it.

---

## 8. Reading the results

```python
print(result.summary())                  # a table for the terminal
report = result.report                   # what report.json holds
errors = result.series["slow"]["total"]  # per-sample, radians
result.save("out/figure-eight")          # out/figure-eight.json + .series.zip
```

### 8.1 The report

Angles are in **degrees**, gyroscope bias in **deg/s**, times in **seconds**.
Every summary is the four reductions `{rms, median, p95, max}`, always in that
order.

| Top-level key | Meaning |
|---|---|
| `schema_version` | 2 |
| `run`, `scenario`, `profile`, `seed` | what was scored |
| `samples`, `rate` | scored samples, and the rate they are on |
| `constraints`, `enforce` | the scenario's constraint report |
| `missing`, `group_delay` | how slower sensors were filled; each sensor's filter delay |
| `start` | `{kind, offset, at}`; `at` is where scoring began, in run time |
| `thresholds` | `{dynamic, dipole, gimbal}` as used |
| `estimators` | one entry per label |

| Entry key | Meaning |
|---|---|
| `name`, `version`, `params` | the filter, exactly as scored |
| `total` | the angle between estimate and truth |
| `tilt`, `heading` | the part a level sees, and the rotation about the vertical |
| `blind_axis`, `corrected_axes`, `blind_axis_bias` | the error about the magnetic field — the axis a magnetometer cannot see — the rest, and the signed mean of the first |
| `roll`, `pitch`, `yaw` | Euler errors, leaving out the `gimbal_excluded` samples beyond the gimbal limit |
| `convergence_time` | first instant from which the error stays below 1° for 1 s; NaN if never |
| `steady_state` | mean error over the final 20 % |
| `static_error`, `dynamic_error` | mean error below and above the dynamic threshold |
| `disturbances` | for `dipole`, `hard_iron`, `dynamic`: `windows` (count), `duration`, `error` during them, `recovery` `{median, max}` |
| `bias` | if `bias()` answered: `{x, y, z, norm}` against the true bias |
| `nees` | if `covariance()` answered: `{mean, in_bounds}` |

**Disturbance windows** are read from the truth. A `dipole` window is where the
magnets add more than the dipole threshold; a `hard_iron` window is where the
offset differs from its value at the start, so a lasting change is one window
to the end of the run, with no recovery; a `dynamic` window is where the
kinematic acceleration exceeds the dynamic threshold. **Recovery** is the
convergence rule restarted at each window's end.

**NEES** checks a filter's covariance against its actual error. A consistent
filter averages 3 and stays inside the 95 % bounds about 95 % of the time
(`in_bounds ≈ 0.95`). Much higher: overconfident. Much lower: overcautious.

### 8.2 The series archive

`<path>.series.zip` holds, flat, in radians:

| Member | Shape | Meaning |
|---|---|---|
| `t.npy` | (M,) | the scored span, from the start |
| `<label>__q_est.npy` | (M, 4) | the filter's own estimates |
| `<label>__total.npy`, `__tilt`, `__heading`, `__blind`, `__corrected` | (M,) | the per-sample errors (`blind` signed) |
| `<label>__euler.npy` | (M, 3) | roll, pitch, yaw errors, signed |
| `<label>__bias_error.npy`, `__nees` | (M, 3), (M,) | only if claimed |
| `<kind>__windows.npy` | (K, 2) | `[start, end)` of each disturbance window |
| `gimbal__mask.npy` | (M,) | samples left out of roll, pitch and yaw |

Every number in the report can be recomputed from it, and with the run's
`quat_ref` beside `q_est`, so can any metric emendo does not ship:

```python
import zipfile
import numpy as np

with zipfile.ZipFile("out/figure-eight.series.zip") as archive:
    t = np.load(archive.open("t.npy"))
    total = np.degrees(np.load(archive.open("slow__total.npy")))
```

---

## 9. Metrics on your own data

`emendo.metrics` takes plain arrays and loads nothing from the generation half,
so the same definitions apply to recordings emendo did not make:

```python
from emendo import metrics

total = metrics.attitude_error(q_est, q_ref)        # (N, 4) each, wxyz, world -> body
print(metrics.summarize(total))                     # rms, median, p95, max (rad)
print(metrics.convergence_time(total, t))
```

It also has `tilt_error`, `heading_error`, `field_error_split`, `euler_error`,
`gimbal_mask`, the disturbance masks and windows, `recovery_time`,
`bias_error` and `nees`.

---

## 10. Conventions

| | |
|---|---|
| World frame | ENU — x East, y North, z Up |
| Body frame | FLU — x Forward, y Left, z Up |
| Quaternions | scalar first (w, x, y, z), world → body |
| Euler angles | intrinsic ZYX: yaw about Up from East, then pitch, then roll |
| Angles | degrees in authored files and reports; radians everywhere else |
| Units | m, s, m/s², rad/s, µT |

---

## 11. Common errors

| Message (abridged) | What to do |
|---|---|
| `a scenario with a rest needs a kinematic generator that stops at its ends` | use `quintic` and `clamped_spline` |
| `'quintic' at spline_order=5 needs at least 6 keyframes` | add keyframes, or use `cubic` with `spline_order` 3 |
| `date … outside the WMM2025 epoch` | a decimal year in [2025, 2030) |
| `noise kind 'white' takes ['density']; missing …, unknown …` | a misspelled noise field |
| `a cold start initialises on the scenario's initial rest …` | add `rest.before`, or evaluate with `Warm()` |
| `… does not nest … Use decimation values that divide one another` | pick decimations like 1, 2, 4 |
| `label 'x' is used twice` | give one filter `name=` or use a dict |
| `ConstraintViolationError: … exceeds its own limits: rate` | the trajectory breaks a `reject` limit: change it, or use `warn` |
| refused `skip unsupported: mag` | add the channel to `SKIPPABLE`, or use `missing = "repeat"` |
| `ValueError: assignment destination is read-only` in your filter | copy an input before modifying it |