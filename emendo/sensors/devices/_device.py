# Imports
from abc import ABC
from typing import TypeVar, Generic

from .. import SensorConfig

# Implementation
TConfig = TypeVar("TConfig", bound = SensorConfig)

class Device(ABC, Generic[TConfig]):
    config: TConfig