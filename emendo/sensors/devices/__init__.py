"""
Device transfer functions.

EXPORT SURFACE — Device is exported as a TYPE (IMU annotates with it, and
subclassing it is how a fourth sensor would be written); DeviceMeasurement
because it is the return type callers handle. The three concretes ARE exported,
unlike the noise implementations and the generators: there is no registry here,
because §8.6 fixes the IMU's three devices in ImuConfig field order rather than
resolving them from a string. Nothing selects a device by name, so nothing needs
to be protected from doing it wrongly.

§8.1 — nothing in this package imports generators/. A device is a transfer
function over an ideal channel and has no idea where the channel came from.
"""

# API
## Abstract
from ._device import Device, DeviceMeasurement
## Concrete
from ._accelerometer import Accelerometer
from ._gyroscope import Gyroscope
from ._magnetometer import Magnetometer

# Export
__all__ = [
    # Classes
    ## Abstract
    'Device',
    'DeviceMeasurement',

    ## Concrete
    'Accelerometer',
    'Gyroscope',
    'Magnetometer',
]