# Imports
from dataclasses import dataclass
import numpy as np

from .generators._generator import Generator

# Implementation
@dataclass(frozen = True, kw_only = True)
class IdealChannels:                       # uniformly body frame
    specific_force_body: np.ndarray        # (N,3)
    omega_body: np.ndarray
    field_body: np.ndarray


@dataclass(frozen = True, kw_only = True)
class Reference:                           # mixed frame — the answer key
    quat_ref: np.ndarray                   # (N,4) world→body
    pos: np.ndarray                        # (N,3) ENU
    vel: np.ndarray                        # (N,3) ENU
    acc_world: np.ndarray                  # (N,3) ENU, gravity-free


@dataclass(frozen = True, kw_only = True)
class GroundTruthSample:
    t: np.ndarray
    ideal: IdealChannels
    reference: Reference
    meta: dict


class GroundTruth:
    def __init__(self, generator: Generator):
        self.generator: Generator = generator
        pass
    def evaluate(self, t) -> GroundTruthSample:
        pass
    @property
    def duration(self) -> float:
        pass