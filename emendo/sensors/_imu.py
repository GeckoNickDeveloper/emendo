"""
The three-sensor container.

WHAT AN IMU IS HERE (§8.6): a bundle of three devices and the seed tree that
feeds them. It holds no physics, applies no transform, and sees no quaternion —
every stage of the measurement pipeline lives on the devices (§8.3), and the one
frame crossing already happened in GroundTruth (§7.1).

That thinness is deliberate. An IMU that did anything to the channels would be a
fourth place the pipeline order could be wrong, and the whole point of §8.3's
fixed stage sequence is that there is exactly one.

TAKES .ideal, NEVER .reference (§7.2). measure() accepts an IdealChannels, which
structurally cannot carry the answer key. Accepting a GroundTruthSample would put
.reference one attribute access from the estimator path, and the separation is
worth more than the convenience.

THREE GRIDS, NOT ONE. §8.6 lets each sensor decimate by its own divisor, so the
three DeviceMeasurements can land on three different t arrays. IMUMeasurement
therefore carries no shared t: there is nothing true to put in it. A consumer
aligning channels reads each device's own grid.
"""

# Imports
from dataclasses import dataclass

import numpy as np

from ._imu_config import IMUConfig
from ._ground_truth import IdealChannels
from .devices import Accelerometer, DeviceMeasurement, Gyroscope, Magnetometer

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class IMUMeasurement:
    """
    What the three devices recorded.

    NAMED FIELDS, NOT A DICT. IdealChannels is the precedent (§7.2): three
    named channels rather than a mapping, so a consumer never depends on a
    channel-name string being spelled the same way in two places. The cost is
    that a fourth sensor would need a field; ImuConfig has exactly three and
    §8.7's spawn order is defined against them, so a fourth is a coordinated
    change anyway.

    FIELD ORDER IS THE SPAWN ORDER (§8.7). Accelerometer, gyroscope,
    magnetometer — matching IMUConfig, which is what determines which level-2
    seed child each device receives. Reordering either declaration changes every
    published array.

    eq = False, for the same reason as DeviceMeasurement: it holds arrays, so a
    generated __eq__ would raise rather than compare, and this is an output
    rather than a cache key.
    """
    accelerometer: DeviceMeasurement
    gyroscope: DeviceMeasurement
    magnetometer: DeviceMeasurement

    @property
    def devices(self) -> tuple[DeviceMeasurement, ...]:
        """The three, in IMUConfig field order. For iteration and assembly."""
        return (self.accelerometer, self.gyroscope, self.magnetometer)


class IMU:
    """
    Three devices sharing one sampling config and one seed tree.

    SAMPLING IS SHARED, DECIMATION IS NOT. All three run at the same oversampled
    rate — that is what makes a single ideal evaluation serve all of them — but
    each applies its own rate divisor afterwards (§8.6).
    """

    def __init__(self, config: IMUConfig):
        self.config = config

        # Constructed in IMUConfig field order, which is §8.7's level-2 spawn
        # order. The pairing of device to seed child is positional, so this list
        # and the spawn below must stay in step; they are adjacent for that
        # reason.
        self.accelerometer = Accelerometer(config.accelerometer, config.sampling)
        self.gyroscope = Gyroscope(config.gyroscope, config.sampling)
        self.magnetometer = Magnetometer(config.magnetometer, config.sampling)

    @property
    def devices(self) -> tuple:
        """The three, in IMUConfig field order."""
        return (self.accelerometer, self.gyroscope, self.magnetometer)

    @property
    def oversampled_rate(self) -> float:
        """
        Hz the caller must evaluate GroundTruth at.

        THE GRID CONTRACT. measure() takes ideal channels on the OVERSAMPLED
        grid, because that is where noise is injected, quantisation applied and
        the anti-alias filter run (§8.3). Decimation is the last stage, so the
        caller evaluates high and receives low:

            N = floor(duration * imu.oversampled_rate) + 1
            sample = truth.evaluate(np.linspace(0.0, duration, N))
            measurement = imu.measure(sample.ideal, sample.t, seeds)

        The IMU does NOT resample. Handing it an output-rate channel and asking
        it to interpolate up would invent information the spline could have
        produced exactly, and would band-limit the noise to the wrong Nyquist.
        """
        return self.config.sampling.oversampled_rate

    def measure(self, ideal: IdealChannels, t: np.ndarray, seeds) -> IMUMeasurement:
        """
        Ideal body channels on the oversampled grid -> three measurements.

        seeds is the SCENARIO's SeedSequence — §8.7's level-1 child. Three
        children are spawned here (level 2, one per device), and each device
        spawns three more inside _noise (level 3, one per axis). Nine streams
        per scenario from one integer, and the tree is what makes them
        independent rather than merely different.

        SPAWN ORDER IS POSITIONAL and matches IMUConfig's field order. There is
        no dict, no channel lookup, no sorting — child 0 goes to the
        accelerometer because the accelerometer is declared first. That is the
        whole mechanism, and it is why reordering IMUConfig's fields changes
        every published array.

        Each device returns its OWN t (§8.6), so the three may differ. Nothing
        is reconciled here; there is no single output grid to reconcile to.
        """
        accelerometer_seed, gyroscope_seed, magnetometer_seed = seeds.spawn(3)

        return IMUMeasurement(
            accelerometer = self.accelerometer.measure(
                ideal.specific_force, t, accelerometer_seed,
            ),
            gyroscope = self.gyroscope.measure(
                ideal.angular_rate, t, gyroscope_seed,
            ),
            magnetometer = self.magnetometer.measure(
                ideal.magnetic_field, t, magnetometer_seed,
                offset = ideal.hard_iron,
            ),
        )