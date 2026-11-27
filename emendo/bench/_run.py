"""
A run: measurements plus the truth that produced them (§13.2), in memory.

THREE WAYS TO GET ONE, each a classmethod and a free function:

    Run.truth(scenario, profile)          truth(...)       §9 steps 1–5
    Run.simulate(scenario, profile, seed) simulate(...)    §9 steps 1–8
    Run.load(path)                        load_run(path)   a saved run

`scenario` and `profile` are each a path to the JSON file or the loaded
object. Run.save writes the flat zip of §13.2; evaluate takes a Run or a path.

VERBOSE BY DEFAULT. truth and simulate print one line to stderr — what was
built, how long it lasts, how long it took — and say so when the trajectory
exceeds its own limits; verbose=False silences them. Loading is silent.

READ-ONLY. Every array is marked unwriteable and the mapping cannot be
assigned to: one run is shared by every filter scored on it, and a filter that
wrote into its input would change the data for the filters after it.
"""

# Imports
import json
import time
from os import PathLike
from pathlib import Path
from types import MappingProxyType

import numpy as np

from ..errors import ConfigurationError
from ..profiles import Profile, ProfileSerializer
from ..scenarios import Scenario, ScenarioSerializer
from . import _artifact, _pipeline
from ._display import Display

# Implementation
class Run:
    """One run's arrays and metadata. Build it with truth, simulate or load."""

    def __init__(self, arrays: dict, metadata: dict, *, path: Path | None = None):
        frozen = {}
        for name, array in arrays.items():
            array = np.array(array)                 # owned, so freezing is safe
            array.setflags(write = False)
            frozen[name] = array
        self._arrays = MappingProxyType(frozen)
        self._metadata = json.loads(json.dumps(metadata))     # a private copy
        self._path = None if path is None else Path(path)

    @classmethod
    def truth(cls, scenario: "Scenario | str | PathLike",
              profile: "Profile | str | PathLike", *,
              verbose: bool = True) -> "Run":
        """Ground truth only: no devices, no noise (§9 steps 1–5)."""
        began = time.perf_counter()
        run = cls(*_pipeline.truth(_scenario(scenario), _profile(profile)))
        Display(verbose).built(run, time.perf_counter() - began)
        return run

    @classmethod
    def simulate(cls, scenario: "Scenario | str | PathLike",
                 profile: "Profile | str | PathLike", seed: int = 0, *,
                 verbose: bool = True) -> "Run":
        """A full run: ground truth and measurements (§9 steps 1–8)."""
        began = time.perf_counter()
        run = cls(*_pipeline.simulate(_scenario(scenario), _profile(profile),
                                      _seed(seed)))
        Display(verbose).built(run, time.perf_counter() - began)
        return run

    @classmethod
    def load(cls, path: "str | PathLike") -> "Run":
        """A run saved by Run.save. The schema version must match (§13.4)."""
        arrays, metadata = _artifact.read(Path(path))
        return cls(arrays, metadata, path = path)

    def save(self, path: "str | PathLike") -> Path:
        """Write the flat zip (§13.2). The suffix is always .zip."""
        written = _artifact.write(Path(path), dict(self._arrays), self._metadata)
        self._path = written
        return written

    @property
    def arrays(self) -> MappingProxyType:
        """Name -> read-only array, as in the zip."""
        return self._arrays

    @property
    def metadata(self) -> dict:
        """A copy of metadata.json (§13.4)."""
        return json.loads(json.dumps(self._metadata))

    @property
    def path(self) -> Path | None:
        """Where it was loaded from or last saved to; None if never."""
        return self._path

    @property
    def truth_only(self) -> bool:
        """No measurements: built by truth, nothing to evaluate."""
        return "accelerometer" not in self._arrays

    @property
    def violated(self) -> bool:
        """The trajectory exceeded its own limits. Only possible under "warn"."""
        return bool(self._metadata["constraints"]["violated"])

    def __repr__(self) -> str:
        scenario = self._metadata["scenario"]["name"]
        profile = self._metadata["profile"]["name"]
        kind = "truth" if self.truth_only else f"seed {self._metadata['seed']}"
        return f"Run({scenario!r} x {profile!r}, {kind})"


def truth(scenario, profile, *, verbose: bool = True) -> Run:
    """Run.truth, as a function."""
    return Run.truth(scenario, profile, verbose = verbose)


def simulate(scenario, profile, seed: int = 0, *, verbose: bool = True) -> Run:
    """Run.simulate, as a function."""
    return Run.simulate(scenario, profile, seed, verbose = verbose)


def load_run(path) -> Run:
    """Run.load, as a function."""
    return Run.load(path)


def _scenario(source) -> Scenario:
    """A Scenario, or the path to one. The file is named in any refusal."""
    if isinstance(source, Scenario):
        return source
    if isinstance(source, (str, PathLike)):
        return ScenarioSerializer.from_dict(_read_json(source), source = str(source))
    raise TypeError(f"scenario must be a Scenario or a path; got {type(source).__name__}")


def _profile(source) -> Profile:
    """A Profile, or the path to one. The file is named in any refusal."""
    if isinstance(source, Profile):
        return source
    if isinstance(source, (str, PathLike)):
        return ProfileSerializer.from_dict(_read_json(source), source = str(source))
    raise TypeError(f"profile must be a Profile or a path; got {type(source).__name__}")


def _read_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding = "utf-8"))


def _seed(seed) -> int:
    """One non-negative integer (§8.7). A bool is not one."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ConfigurationError(f"seed must be a non-negative integer; got {seed!r}",
                                 loc = ("seed",))
    return int(seed)