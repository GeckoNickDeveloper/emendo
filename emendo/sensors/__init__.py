# emendo/sensors/__init__.py
"""
Synthetic sensor generation and measurement.

§1.3 — this package and `ahrs` never import each other. Someone with their own
recordings uses the harness and metrics without ever loading this; someone with
their own filter consumes published arrays without loading `ahrs`. That
separation is why `emendo/__init__.py` imports nothing eagerly.

READING ORDER, which is also the pipeline order (§9.1):
    generators/                     config -> trajectory, attitude, field.
                                    World frame throughout.
    _gravity_model, _ground_truth   the ONE world->body crossing (§7.1)
    devices/, _imu                  ideal body channels -> measurements
    constraints/                    a PARALLEL consumer of the generator;
                                    never touches ground truth (§7.3)
"""

# API
## Modules
from . import constraints
from . import devices
from . import generators
from . import noises
## Config
from ._sampling_config import SamplingConfig
from ._sensor_config import SensorConfig
from ._accelerometer_config import AccelerometerConfig
from ._gyroscope_config import GyroscopeConfig
from ._magnetometer_config import MagnetometerConfig
from ._imu_config import IMUConfig
## Ground truth
from ._gravity_model import GravityModel
from ._ground_truth import (
    IdealChannels,
    Reference,
    GroundTruthSample,
    GroundTruth
)
## Measurement
from ._imu import IMU, IMUMeasurement

# Export
__all__ = [
    # Modules
    'constraints',
    'devices',
    'generators',
    'noises',

    # Classes
    ## Config
    'SamplingConfig',

    'SensorConfig',
    'AccelerometerConfig',
    'GyroscopeConfig',
    'MagnetometerConfig',

    'IMUConfig',

    ## Ground truth
    'GravityModel',

    'IdealChannels',
    'Reference',
    'GroundTruthSample',
    'GroundTruth',

    ## Measurement
    'IMU',
    'IMUMeasurement'
]