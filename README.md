# emendo

Reproducible synthetic IMU data for AHRS and INS benchmarking.

emendo generates accelerometer, gyroscope and magnetometer measurements from
authored trajectories, together with the exact ground truth that produced them.
The point is not to simulate a sensor convincingly — it is to make two attitude
estimators comparable, by giving both the same data and a known answer.

```
scenario.json  ─┐
                ├─► trajectory ─► ground truth ─► measurements ─► run.zip
profile.json   ─┘                      │                              │
                                       └────► constraint report       │
                                                                      ▼
                          your filters (BaseEstimator) ──► evaluate ──► report.json
                                                                        report.series.zip
```

---

## Why it exists

Attitude estimation papers report error figures against private datasets. The
numbers are not comparable across papers, and usually not reproducible within
one — the recording is unavailable, the ground truth came from a motion capture
rig with its own error, and "RMS attitude error" means something slightly
different to each author.

`emendo` takes a different route: the ground truth is **exact by construction**,
because the trajectory is authored rather than measured. A cubic spline through
keyframes has an analytic position, velocity, acceleration and jerk, so the
attitude an estimator should have produced is known to machine precision rather
than to the accuracy of a reference instrument.

What that buys:

- **Reproducibility.** A scenario file, a profile file and one integer seed
  reproduce a run bit for bit, on any machine.
- **Controlled comparison.** The same trajectory through different instrument
  profiles, or the same instrument over different trajectories — one variable at
  a time.
- **Shared definitions.** "Convergence time" and "heading error" are defined in
  code, not in prose, so two results computed with emendo mean the same thing.

---

## What it is not

**Not a replacement for real data.** A synthetic accelerometer has exactly the
error model it was given and no others. emendo is a controlled environment, not
a substitute for field validation.

**Not a filter library.** It ships an estimator *interface* and no estimators,
so third-party filters are scored on the same footing. Every algorithm, and its
tuning, lives in your code; emendo neither ships a baseline nor searches for
gains.

**Not a trajectory optimiser.** It evaluates what you authored, reports whether
that trajectory exceeded the limits you declared, and does not attempt to fix it.

---

## The central idea

Two files, orthogonal on purpose:

| | describes | varies with |
|---|---|---|
| `scenario.json` | **what happened** — the trajectory, how to interpolate it, what would make it unacceptable | the motion under test |
| `profile.json` | **what measured it** — sampling, noise, bias, saturation, quantisation | the instrument |

Because they are separate, the same scenario runs against every profile in a
corpus and the same profile runs against every scenario. That is what makes
"this filter does better on tactical-grade hardware" a claim the data can
actually support.

The estimator appears in **neither file**. It is handed to `evaluate` as a
Python object at evaluation time, so scoring three filters — or one filter at
three tunings — against one run does not require regenerating anything.

---
## Rest phases

Most estimators need a still start, and a fair benchmark gives them one; a
cold start (see Writing a filter) requires it. A scenario declares it in
`config.authored.rest`:

```json
"rest": {"before": 5.0, "after": 2.0}
```

The rests sit **outside** the timelines, which still describe the motion alone:
the first authored pose is held for `before` seconds, the last for `after`, and
the run lasts `before + motion + after` (at most 3600 s). During a rest the
body is exactly still — position held, velocity, acceleration, jerk and angular
rate all zero — while the instruments keep running, so the measurements still
carry their noise. A hard-iron timeline holds its first and last values too.

**A rest needs generators that stop at their ends**: `quintic` position (its
clamped ends zero velocity and acceleration) and `clamped_spline` attitude
(zero angular rate at both ends). The junction is then smooth by construction;
only jerk steps, and the constraint report shows it. `cubic`, `spline` and
`velocity_aligned` are refused with a rest: cubic would step the acceleration,
and `spline` takes its end rates from the first and last chords, so it would
step the gyroscope.

**Faking a rest with repeated keyframes does not work.** Both interpolants are
global, so the motion rings back through every repeated keyframe. Measured on
an 11-keyframe motion with a 5 s fake rest in front of it, away from the
junction:

| keyframes every | peak \|v\| | peak \|a\| | peak \|ω\| |
|---|---|---|---|
| 0.5 s | 0.16 m/s | 0.86 m/s² | 0.49 °/s |
| 1.0 s | 0.84 m/s | 2.18 m/s² | 2.76 °/s |

A "rest" at 0.09 g is not a rest for a filter's start-up. The only exact fake
is a scenario whose keyframes are identical throughout, which is no motion at
all.

Every run with a rest reports how still it actually was: `rest_stillness` in
the metadata gives, per declared window, its length and the peak angular rate
and kinematic acceleration measured on the reference grid. With the primitive
both peaks are exactly zero.

---

## Install

Requires **Python 3.12+**.

```sh
git clone <repository> emendo
cd emendo
pip install -e '.[dev]'
```

Or, for the generation half only:

```sh
pip install -e .
```

### Dependencies

`numpy`, `scipy`, and `pygeomag` for the World Magnetic Model.

The two halves are independently usable and deliberately so:

```python
import emendo.metrics      # loads no generators, no scipy splines, no pygeomag
import emendo.ahrs         # loads nothing from emendo.sensors
```

If you have your own recordings, you want `emendo.metrics` and `emendo.ahrs`. If
you have your own filter, you want the published `run.zip` and nothing else.
Neither half imports the other, and `evaluate` taking a run — never a scenario
or a profile — is that separation made observable in the API.

---

## Quick start

```python
from emendo.bench import simulate, load_run, evaluate, Cold, Warm

run = simulate("scenario.json", "profile.json", seed = 42)   # ground truth + measurements
run.save("run.zip")

result = evaluate({"mahony_a": Mahony(k_p = 1.0, k_i = 0.3),     # your filters,
                   "mahony_b": Mahony(k_p = 2.0, k_i = 0.1)},    # labelled
                  load_run("run.zip"),
                  start = Warm(offset = ([0, 0, 1], 5.0)))      # 5° of heading error
print(result.summary())
result.save("report")        # report.json and report.series.zip
```

`truth(scenario, profile)` builds the ground truth alone, with no devices.
`scenario` and `profile` are each a path or a loaded object. The same API is
reachable from the root — `emendo.simulate`, `emendo.evaluate` — without
`import emendo` loading anything until it is used. All three report on stderr
as they go — in a terminal, a live progress bar and coloured results — and
`verbose = False` silences them.

The only command line left is the authoring frontend, where scenarios and
profiles are made:

```sh
emendo studio            # served on 127.0.0.1:4242
```

A run's parameters live in the two files, where they are versioned, hashed and
published. What an evaluation chooses — the start, how slower sensors fill the
fastest one's grid (`missing = "repeat" | "skip"`), the dynamic, dipole and
gimbal thresholds — is a keyword argument, and the report records it.

### Writing a filter

Subclass `BaseEstimator`. emendo owns the loop: samples arrive one at a time,
in order, and no filter sees the future.

```python
import numpy as np
from emendo.ahrs import BaseEstimator

class Mahony(BaseEstimator):
    name = "mahony"
    version = "1.0"
    USES = frozenset({"accel", "gyro", "mag"})   # anything else arrives as None
    SKIPPABLE = frozenset({"mag"})               # may be None at an instant
    WARM_START = True

    def __init__(self, *, k_p, k_i, name = None):   # tuning is required, never hidden
        super().__init__(name = name)
        self.k_p, self.k_i = k_p, k_i

    @property
    def params(self):                             # stored verbatim in the report
        return {"k_p": self.k_p, "k_i": self.k_i}

    def start_cold(self, env, t, accel, gyro, mag):
        ...   # the whole initial rest at once; return the attitude at its end

    def start_warm(self, env, q0):
        ...   # start from q0, the truth at t[0] with any offset applied

    def update(self, dt, accel, gyro, mag):
        ...   # one sample; return (4,) wxyz, world -> body
```

Channels are `(3,)` FLU vectors in m/s², rad/s and µT. `env` carries the run's
magnetic reference (ENU, µT) and gravity: a filter reads the place from emendo
and never hard-codes it. Optionally, `bias()` returns the gyroscope bias
estimate and `covariance()` the attitude covariance (`COVARIANCE_FRAME` says
whether it is world or body); each enables its metric.

**Two starts, one per evaluation, the same for every filter.** `Cold()` hands
each filter the scenario's whole initial rest to initialise from. `Warm()`
hands it the truth at `t[0]` and skips the rest; `Warm(offset = (axis, deg))`
starts it wrong by a known world-frame rotation, so convergence from a known
distance can be measured. Either way, scoring starts at the end of the rest.

A filter that cannot be scored fairly is **refused**, not scored badly: a warm
start without `WARM_START`, a gap in a channel it cannot skip, an answer that
is not an attitude.

### What a report holds

Per filter, in degrees: the total, tilt and heading errors; the split about the
magnetic field (the axis a magnetometer is blind to, and its signed bias); roll,
pitch and yaw, with samples near ±90° of pitch left out and counted;
convergence time, steady-state error, and the error under static and dynamic
motion. For each disturbance — the dipoles' field, a hard-iron change, dynamic
motion — the number and duration of its windows, the error during them, and
how long the filter took to recover after each. If the filter claims them,
the gyroscope-bias error and its consistency (NEES).

`report.series.zip` holds every per-sample quantity these were reduced from,
and each filter's own estimates: enough to redraw any number in the report, or
to compute one emendo does not ship. `metrics` defines them all over plain
arrays, so the same definitions apply to your own recordings.

---

## Output

One artifact per run: `run.zip`, containing `metadata.json` and one `.npy` per
array.

```
run.zip
├── metadata.json
├── t_reference.npy   position.npy   velocity.npy
├── quat_ref.npy      acc_kinematic_body.npy
├── ideal_specific_force.npy  ideal_angular_rate.npy  ideal_magnetic_field.npy
├── hard_iron.npy  dipole_magnetic_field.npy  gyro_bias_ref.npy  (when declared)
├── flags.npy
├── t_accelerometer.npy  accelerometer.npy
├── t_gyroscope.npy      gyroscope.npy
└── t_magnetometer.npy   magnetometer.npy
```


The three `ideal_*` arrays are the noiseless body-frame channels on the
reference grid: what each device would read before noise, offsets, saturation,
quantisation, filtering and decimation. They are truth, like `quat_ref`, and an
estimator never sees them.

Three more truth arrays appear only when the scenario or the profile declares
what they record: `hard_iron.npy`, the hard-iron timeline sampled on the
reference grid (body frame, µT); `dipole_magnetic_field.npy`, what the
scenario's enabled dipoles add to the field at the body (ENU, µT); and
`gyro_bias_ref.npy`, the gyroscope bias the profile declares, drift and clamp
included (rad/s). A scenario with a rest also gets `rest_stillness` in
`metadata.json` (see Rest phases).

Reading one channel does not materialise the rest:

```python
import json, zipfile
import numpy as np

with zipfile.ZipFile("run.zip") as archive:
    metadata = json.loads(archive.read("metadata.json"))
    with archive.open("gyroscope.npy") as member:
        gyro = np.load(member)
```

**The arrays have different lengths, deliberately.** The reference lives on the
oversampled grid; each device lives on its own decimated one, because a profile
may sample the magnetometer more slowly than the accelerometer. Every device
grid divides the reference grid exactly, so aligning them is subsampling rather
than interpolation. Each `t_*` array is written beside its data, so the factors
are recoverable without consulting metadata.

`metadata.json` carries everything needed to read the arrays correctly — frames,
quaternion order and sign rule, gravity magnitude at the anchor, per-device group
delay and clipped-sample counts, the constraint report, the seed, and the
library versions that produced it.

---

## Conventions

These are in every output's metadata, because assuming the wrong one produces
numbers of the right magnitude pointing somewhere plausible.

| | |
|---|---|
| World frame | **ENU** — x East, y North, z Up |
| Body frame | **FLU** — x Forward, y Left, z Up |
| Quaternions | **scalar first** (w, x, y, z), **world → body** |
| Angles | radians internally and in output; degrees in authored files |
| Units | m/s² · rad/s · µT |

**An aerospace reader will expect FRD** (Forward-Right-Down) and will read every
gyro sign backwards if they assume it. FLU is chosen to match the ENU world
frame: both are z-up and right-handed, so a level east-facing body has an
identity rotation, and the mixed z-up-world/z-down-body arrangement — a reliable
source of silent sign errors — never arises.

---

## Architecture

```
emendo/
├── constants/     conventions, physical constants, ranges, schema versions
├── errors.py
├── capabilities.py    reflection surface for frontends
│
├── sensors/           the generation half
│   ├── generators/    keyframes → trajectory, attitude, field   (world frame)
│   ├── _ground_truth  the ONE world→body crossing
│   ├── devices/       ideal channels → measurements
│   └── constraints/   a parallel consumer of the generator
│
├── metrics/       attitude error. Plain arrays. Imports neither half.
├── ahrs/          the estimator interface, and no estimators. Never imports sensors/.
│
├── scenarios/     ─┐
├── profiles/      ─┴ file ↔ object
│
├── bench/         simulate runs, score filters on them. Nothing imports it.
├── studio/        the authoring server
└── cli/           `emendo studio`
```

Three invariants hold the design together:

**One frame crossing.** Every world→body conversion happens in
`GroundTruth.evaluate` and nowhere else — four calls, one block. A `.apply`
anywhere else in the codebase is a defect by inspection.

**Generators are pure maps.** No sample rate, no grid, no output length. The
caller owns `t`, which is what lets a browser-based editor evaluate the same
trajectory at four different densities without re-solving.

**Constraints are checked exactly.** A maximum taken over samples is
grid-dependent — a peak between two samples is invisible, and refining the grid
only moves the threshold at which you notice. The checker root-finds on the
spline's own polynomial coefficients instead, so the verdict is the same at every
resolution. On one test trajectory the true peak speed is 4.03 m/s and a
five-point grid reports 2.4.

---

## Status

The machinery is complete and tested: configuration, generation, ground truth,
devices, constraints, metrics, serialization, the estimator interface, the
benchmark, the reflection surface and the studio.

What remains is content rather than architecture:

- the scenario corpus
- the profile corpus

Two sets of constants are marked `[UNSOURCED]` and need a survey before anything
is published — the metric definitions (convergence threshold and window, and
the dynamic, dipole and gimbal thresholds) and the noise density bounds. Both
are greppable.

---

## Further reading

- **[`user_manual.md`](user_manual.md):** authoring scenarios and profiles,
  simulating runs, writing and scoring filters, and reading the results.
- **The module docstrings:** the reference. Each says not only what the code
  does but why it was chosen.
- **[emendo studio manual](https://github.com/GeckoNickDeveloper/emendo-studio/blob/main/user_manual.md):** the authoring frontend.

---

## Name

*emendo* — Latin, "to correct". An estimator's job is correcting drift; a
benchmark's job is correcting claims about how well it does.