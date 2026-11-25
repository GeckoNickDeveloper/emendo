"""
The run artifact (§13.2), moved from cli/_output.py in v1.3.0.

ONE FILE, FLAT. A run is a `.zip` containing metadata.json and one .npy per
array:

    run.zip
    ├── metadata.json
    ├── t_reference.npy      position.npy    velocity.npy
    ├── quat_ref.npy         acc_kinematic_body.npy
    ├── flags.npy
    ├── t_accelerometer.npy  accelerometer.npy
    ├── t_gyroscope.npy      gyroscope.npy
    ├── t_magnetometer.npy   magnetometer.npy
    └── hard_iron.npy  dipole_magnetic_field.npy  gyro_bias_ref.npy
                             truth on the reference grid, each only when the
                             scenario or the profile declares it

WHY ONE FILE. Metadata and arrays travelling separately can be separated, and a
report describing the wrong run is a failure that looks like a result. A single
artifact makes the pairing structural rather than a convention plus a checksum.

WHY FLAT RATHER THAN A NESTED .npz. An .npz is already a zip of .npy members, so
putting one inside another archive costs a second unpack and defeats np.load's
laziness — a consumer wanting one channel would materialize every array to reach
it. Flattening keeps each member independently readable:

    with zipfile.ZipFile("run.zip") as z:
        meta = json.loads(z.read("metadata.json"))
        with z.open("gyroscope.npy") as f:
            gyro = np.load(f)                    # just this one

THREE GRIDS, NOT ONE, and this is the thing that surprises a first-time reader.
Reference lives on the OVERSAMPLED grid; each device lives on its own decimated
one (§8.6). So the arrays have different lengths, deliberately:

  - Reference is a SUPERSET. Every device grid is oversampled_rate / integer, so
    aligning is exact subsampling rather than interpolation. Decimating on write
    would throw that away and force a resample later.
  - The three devices may differ from each other, so there is no single "output
    grid" to normalise to.
  - Each t_* array is written beside its data, so the factors are recoverable
    without consulting metadata.

GROUP DELAY IS PUBLISHED, NOT APPLIED (§16.5). Every t_* array is the NOMINAL
grid; the measurements lag it by each device's filter delay. That lag is a
deterministic function of (profile, scenario), so within a comparison it is
common-mode and rankings are unaffected — but an absolute figure needs it, and
it is in the metadata per device.

[§16.2 DEFERRED] This is the JOINED form: Reference travels with the
measurements. The split form — a blind file with the answer key withheld —
exists so an evaluation cannot peek, and matters once runs are handed to third
parties. Adding it bumps OUTPUT_CURRENT; the layout here is designed so it can,
since withholding is deleting members rather than restructuring.
"""

# Imports
import io
import json
import zipfile
from pathlib import Path

import numpy as np

from ..capabilities import Capabilities
from ..constants import schema
from ..errors import ConfigurationError

# Implementation
METADATA_MEMBER = "metadata.json"


def write(path: Path, arrays: dict[str, np.ndarray], metadata: dict) -> Path:
    """
    Write one run artifact. Returns the path actually written.

    DEFLATED, not stored. Trajectory arrays are smooth and highly compressible —
    typically 3-5x — and a corpus is hundreds of runs. np.savez defaults to
    stored for speed; here the archive is written once and read many times, so
    the trade goes the other way.

    allow_pickle = False on every save. A .npy holding a pickled object is
    arbitrary code execution on load, and a published corpus is exactly the
    thing a stranger downloads. Nothing here needs it — every array is numeric.
    """
    path = Path(path).with_suffix(".zip")
    path.parent.mkdir(parents = True, exist_ok = True)

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        # Metadata FIRST, so a reader scanning the central directory finds it
        # without seeking past megabytes of arrays.
        archive.writestr(METADATA_MEMBER, json.dumps(metadata, indent = 2))

        for name, array in arrays.items():
            buffer = io.BytesIO()
            np.save(buffer, np.asarray(array), allow_pickle = False)
            archive.writestr(f"{name}.npy", buffer.getvalue())

    return path


def read_metadata(path: Path) -> dict:
    """
    Just the metadata, without touching an array.

    What a corpus index uses: §13.5's sweep over scenarios, profiles, estimators
    and seeds needs to know what each run IS before deciding whether to load it.
    """
    with zipfile.ZipFile(path) as archive:
        return json.loads(archive.read(METADATA_MEMBER))


def read_array(path: Path, name: str) -> np.ndarray:
    """
    One array, by name.

    The property the flat layout exists for: reading `gyroscope` does not
    materialize `quat_ref`.
    """
    with zipfile.ZipFile(path) as archive:
        with archive.open(f"{name}.npy") as member:
            return np.load(member, allow_pickle = False)


def read(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    """
    Everything. Returns (arrays, metadata).

    Used by Run.load, which needs the measurements and the reference
    together. A consumer wanting one channel should use read_array instead.
    """
    path = Path(path)
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if METADATA_MEMBER not in names:
            raise ConfigurationError(
                f"{path}: not an emendo run — no {METADATA_MEMBER}"
            )

        metadata = json.loads(archive.read(METADATA_MEMBER))
        _check_schema(path, metadata)

        arrays = {}
        for member in names:
            if not member.endswith(".npy"):
                continue
            with archive.open(member) as handle:
                arrays[member[:-4]] = np.load(handle, allow_pickle = False)

    return arrays, metadata


def _check_schema(path: Path, metadata: dict) -> None:
    """
    EQUALITY, not a range (§4.5). Major-only versioning means every layout
    change is breaking, so a newer file is refused for the same reason as an
    older one: this reader does not know its layout.
    """
    version = metadata.get("schema_version")
    if version != schema.Schema.OUTPUT_CURRENT:
        raise ConfigurationError(
            f"{path}: output schema_version {version} != "
            f"{schema.Schema.OUTPUT_CURRENT}. This emendo reads only the "
            f"current layout."
        )


# ── Assembly ──────────────────────────────────────────────────────────────────

def truth_arrays(sample) -> dict[str, np.ndarray]:
    """
    Arrays from a GroundTruthSample. What a truth-only run carries.

    BOTH HALVES (§7.2). ideal is what a perfect instrument would read; reference
    is what actually happened. `truth` keeps both because it has no devices to
    degrade the ideal with — it IS the ideal case, and a consumer comparing an
    estimator against ideal inputs is a legitimate use.
    """
    arrays = {
        "t_reference": sample.t,
        "position": sample.reference.position,
        "velocity": sample.reference.velocity,
        "quat_ref": sample.reference.quat_ref,
        "acc_kinematic_body": sample.reference.acc_kinematic_body,
        "ideal_specific_force": sample.ideal.specific_force,
        "ideal_angular_rate": sample.ideal.angular_rate,
        "ideal_magnetic_field": sample.ideal.magnetic_field,
    }
    # The scenario's hard iron, as truth, only when it declares one: without
    # it the artifact is file for file what it was before the timeline existed.
    if sample.ideal.hard_iron is not None:
        arrays["hard_iron"] = sample.ideal.hard_iron
    # Likewise the dipoles' share of the field, ENU, whenever the scenario
    # declares any (zeros when all are disabled).
    if sample.reference.dipole_magnetic_field is not None:
        arrays["dipole_magnetic_field"] = sample.reference.dipole_magnetic_field
    return arrays


def measurement_arrays(measurement) -> dict[str, np.ndarray]:
    """
    Arrays from an IMUMeasurement, each with its OWN grid.

    Named by channel rather than by index, and each t_* written beside its data
    — so a consumer never has to consult metadata to learn which grid a channel
    is on, and the decimation factor is recoverable by comparing lengths.
    """
    out = {}
    for device in measurement.devices:
        out[device.channel] = device.values
        out[f"t_{device.channel}"] = device.t
    return out


def metadata(*, scenario, profile, truth, report, seed: int,
             measurement = None, sample = None) -> dict:
    """
    Everything §4.8 and §13.4 require, collected from objects that already
    compute it.

    NOTHING IS RECOMPUTED HERE. Every value below is a property somewhere else —
    gravity on GroundTruth, group delay on a DeviceMeasurement, the conventions
    in constants. A second computation would be a second source of truth for
    numbers whose whole purpose is to let a consumer reproduce the run.

    THE CONVENTIONS ARE NOT OPTIONAL (§4.8). A consumer who assumes FRD instead
    of FLU, or scalar-last instead of scalar-first, reads every array backwards
    and gets plausible numbers doing it. An aerospace reader WILL assume FRD.
    That is why these travel with the data rather than living only in the docs.
    """

    block = {
        "schema_version": schema.Schema.OUTPUT_CURRENT,

        # Provenance — what produced this (§13.4).
        "scenario": {
            "name": scenario.name,
            "version": scenario.version,
            "authored_hash": scenario.authored_hash,
            "kinematic": scenario.config.kinematic,
            "attitude": scenario.config.attitude,
            "magnetic": scenario.config.magnetic,
            "spline_order": scenario.config.spline_order,
        },
        "profile": {
            "name": profile.name,
            "version": profile.version,
            "frequency": profile.config.sampling.frequency,
            "oversampling": profile.config.sampling.oversampling,
        },
        "seed": int(seed),
        "library_versions": Capabilities.library_versions(),

        # Conventions — how to read the arrays (§4.8).
        "conventions": Capabilities.conventions(),

        # Physical context the arrays cannot carry themselves.
        "gravity_magnitude": truth.gravity_magnitude,
        "anchor": list(scenario.config.authored.anchor),
        "date": scenario.config.authored.date,
        # ENU uT at the anchor: what evaluate hands each filter in its
        # Environment, since it may not compute it (§1.3).
        "magnetic_reference": [float(v) for v in truth.magnetic_reference],
        "magnetic_blackout_zone": truth.in_blackout_zone,
        "magnetic_caution_zone": truth.in_caution_zone,

        # Feasibility (§6.5). Carried whole rather than reduced to a boolean:
        # the exact peaks and spans are what tell an author HOW a scenario
        # failed, and `violated` alone would make that unrecoverable.
        "constraints": report.to_dict(),
        "enforce": scenario.limits.enforce,
    }

    # C5. How still the rests are, measured: only when the scenario has one.
    stillness = None if sample is None else truth.stillness(sample)
    if stillness is not None:
        block["rest_stillness"] = stillness

    if measurement is not None:
        # Per device (§8.6, §16.5): the three can decimate differently and
        # therefore lag differently.
        block["devices"] = {
            device.channel: {
                "group_delay_seconds": device.group_delay,
                "clipped_per_axis": list(device.clipped),
                "clipped_total": int(sum(device.clipped)),
                "samples": int(device.values.shape[0]),
            }
            for device in measurement.devices
        }

    return block