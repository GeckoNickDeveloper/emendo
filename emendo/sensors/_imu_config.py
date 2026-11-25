"""
The complete instrument declaration (§4.3, §8.6).

FIELD ORDER IS LOAD-BEARING. Accelerometer, gyroscope, magnetometer — this
declaration is what determines §8.7's level-2 seed spawn order and the order
IMUMeasurement reports in. Reordering these three fields changes every published
array in the corpus, silently. It is not alphabetical and must not be sorted.

ONE SAMPLING CONFIG, THREE SENSORS. All three devices share the output rate and
the oversampling factor, which is what lets a single GroundTruth evaluation feed
all of them. They differ only in their own decimation divisors (§8.6).
"""

# Imports
from dataclasses import dataclass

from ._accelerometer_config import AccelerometerConfig
from ._gyroscope_config import GyroscopeConfig
from ._magnetometer_config import MagnetometerConfig
from ._sampling_config import SamplingConfig

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class IMUConfig:
    """
    §16.6 applies: frozen with eq defaulting to True, and the sensor configs
    below may hold ndarrays (bias, hard iron, soft iron), so `==` raises rather
    than comparing. This is a CONFIG, so unlike the measurement types it is the
    side where provenance matters and the ruling is still open.
    """
    sampling: SamplingConfig

    # ORDER IS THE SEED SPAWN ORDER (§8.7). Do not reorder.
    accelerometer: AccelerometerConfig
    gyroscope: GyroscopeConfig
    magnetometer: MagnetometerConfig

    @property
    def sensors(self) -> tuple:
        """The three sensor configs, in spawn order."""
        return (self.accelerometer, self.gyroscope, self.magnetometer)