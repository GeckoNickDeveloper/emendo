# emendo/sensors/devices/_device.py
"""
The measurement pipeline.

A DEVICE IS A TRANSFER FUNCTION (§8.1). It takes one ideal body-frame channel
and returns what an instrument would have recorded. It never sees a quaternion,
never sees a world-frame quantity, and never rotates anything — by the time an
ideal channel reaches it, GroundTruth has already done the single frame crossing
(§7.1). That is what makes a Device testable in isolation and a profile portable
across scenarios.

THE BASE OWNS THE STAGE ORDER (§8.3). measure() is never overridden. Subclasses
supply two hooks — _apply_offsets and _apply_nonlinear — and nothing else. The
ordering is not a style choice: quantisation after saturation is a different
signal from saturation after quantisation, and noise injected after filtering
would not be band-limited at all.

    1  ideal body channel, on the OVERSAMPLED grid
    2  + noise, per axis, at the oversampled rate           §8.4
    3  linear offsets    (bias; hard+soft iron)             _apply_offsets
    4  saturate          -> values, per-axis clipped count  §8.5
    5  nonlinear         (quantisation)                     _apply_nonlinear
    6  anti-alias LPF    only when sampling.aliasing is False
    7  decimate          -> the output grid

NOISE BEFORE THE FILTER. Injecting it afterwards would leave full-band noise on
a decimated signal — the aliasing the filter exists to prevent — and would make
the declared density meaningless, since the density is specified over the
oversampled band.

FOUR FIXED STAGES, TWO HOOKS. _noise, _saturate, _quantise and _antialias are
concrete and are not overridden. Quantisation sits among them rather than in a
subclass because every device returning a digital value quantises, and they all
quantise identically — the only per-channel difference is the step size, which
comes off the config. Only _apply_offsets and _apply_nonlinear are abstract,
which is the whole statement of what a subclass may vary.
"""

# Imports
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from scipy import signal

from .._sampling_config import SamplingConfig
from .._sensor_config import SensorConfig
from ..noises import Noise, NoiseRegistry

# Implementation
@dataclass(frozen = True, kw_only = True, eq = False)
class DeviceMeasurement:
    """
    One device's output (§16.7).

    WHY A TYPE AND NOT AN ARRAY. §8.5 makes the clipped-sample count mandatory
    output metadata, and a bare array has nowhere to put it. Both alternatives
    are worse: storing it on the device makes measure() stateful, and a device
    that accumulates across calls is not a transfer function (§8.1); recomputing
    it downstream means the saturation test exists in two places and the second
    copy must reproduce this file's stage ordering exactly.

    t IS OWNED BY THE DEVICE, not the IMU. §8.6 permits a different decimation
    per sensor, so the three devices can land on three different grids, and an
    IMU computing t centrally would duplicate arithmetic only the device knows.
    §16.5's accepted group delay reinforces it: delay depends on this device's
    cutoff, so if it were ever compensated, this is the only place it could be.

    clipped IS PER AXIS. §8.5 is explicit that clipping is per-axis, not
    per-magnitude — a +/-16 g part can read 16 g on all three axes at once. A
    single scalar would discard exactly the axis information that makes the
    count diagnostic. The scalar §8.5 asks for in metadata is a reduction of
    this.

    eq = False: holds ndarrays, so a generated __eq__ would raise rather than
    compare. This is an output, never a cache key — identity equality is the
    honest semantics. (§16.6 remains open for the CONFIG side, where provenance
    actually matters.)
    """
    channel: str                           # conventions.Channels.ALL
    values: np.ndarray                     # (M,3) channel units
    t: np.ndarray                          # (M,) seconds, this device's grid
    clipped: tuple[int, int, int]          # per-axis saturated-sample counts
    group_delay: float                     # seconds, §16.5 — published, not applied


class Device[TConfig: SensorConfig](ABC):
    """
    One sensor's transfer function over one ideal channel.

    TConfig ties an implementation to the config it consumes, so an
    Accelerometer cannot be constructed against a GyroscopeConfig without the
    type checker objecting.
    """

    def __init__(self, config: TConfig, sampling: SamplingConfig):
        self.config: TConfig = config
        self.sampling: SamplingConfig = sampling

        # ONE Noise object per declared process, THREE streams each (§8.7).
        # The config is per-device; the rng is per-axis and arrives per call.
        # A compound (`noises`, C7) holds several; `noise` holds one.
        self.noises: tuple[Noise, ...] = tuple(
            NoiseRegistry.create(component) for component in config.components
        )

        # f_ref <= oversampled Nyquist. THE VALIDATION THAT CROSSES A CONFIG
        # BOUNDARY: it needs both the NoiseConfig and the SamplingConfig, and a
        # NoiseConfig has no reference to sampling, so it cannot live in
        # NoiseConfig.__post_init__. The first and so far only check with that
        # shape — NoiseConfig.__post_init__ is therefore NOT the complete
        # statement of noise validity.
        nyquist = self.oversampled_rate / 2.0
        for component in config.components:
            f_ref = getattr(component, "f_ref", None)
            if f_ref is not None and f_ref > nyquist:
                raise ValueError(
                    f"{config.CHANNEL} noise f_ref {f_ref} Hz exceeds the "
                    f"oversampled Nyquist {nyquist} Hz. Either lower f_ref or "
                    f"raise sampling.oversampling."
                )

        self._sos: np.ndarray | None = None

    # ── Declared by the config ────────────────────────────────────────────────

    @property
    def channel(self) -> str:
        """
        Which channel this device measures.

        Read off the config rather than hardcoded per subclass, so the string is
        declared once. §8.2's point stands either way: IMU wires devices to
        channels through this property instead of three hardcoded assignments.
        """
        return self.config.CHANNEL

    @property
    def oversampled_rate(self) -> float:
        """Hz the pipeline runs at internally, before decimation."""
        return self.sampling.oversampled_rate

    @property
    def total_decimation(self) -> int:
        """
        Oversampling times this device's own rate divisor (§8.6).

        Per device, not global — which is why t belongs to DeviceMeasurement.
        """
        return self.sampling.oversampling * self.config.decimation

    # ── Subclass hooks ────────────────────────────────────────────────────────

    @abstractmethod
    def _apply_offsets(self, x: np.ndarray, t: np.ndarray) -> np.ndarray:
        """
        LINEAR instrument errors. (M,3) -> (M,3), on the oversampled grid t.

        t is here for errors that change over the run (the gyroscope's bias
        drift, C7); a constant offset ignores it.

        Bias for the inertial sensors; soft iron then hard iron for the
        magnetometer. Linear means the stage is a matrix and a vector, which is
        also why axis misalignment and scale-factor error belong here rather
        than in _apply_nonlinear when they are added — they are linear too, and
        adding them is a config field plus a line, not a new stage.
        """

    @abstractmethod
    def _apply_nonlinear(self, x: np.ndarray) -> np.ndarray:
        """
        NONLINEAR instrument errors. (M,3) -> (M,3).

        v1 (§16.4) is quantisation only, so every concrete implementation is
        `return self._quantise(x)`. The hook exists anyway because the set of
        nonlinearities is what §16.4 leaves open, and a future one (dead zone,
        hysteresis, thermal drift) would go here without touching the pipeline.

        Saturation was split into its own stage because it must also report a
        count, and widening this hook to return one would burden every future
        nonlinearity with a statistic it does not produce.
        """

    # ── Fixed stages ──────────────────────────────────────────────────────────

    def _noise(self, n: int, seeds) -> np.ndarray:
        """
        (n,3) noise on the oversampled grid.

        THE THIRD SPAWN LEVEL (§8.7). seeds is this device's SeedSequence — the
        level-2 child. Three children are spawned here, one per axis, and each
        axis draws from its own stream.

        Per-axis streams are not fastidiousness: a single (n,3) draw from one
        stream correlates the axes, producing data whose magnitudes and spectra
        are all correct and whose tilt an estimator resolves suspiciously well.
        DEFECTS.md D23, one level down.

        A COMPOUND (`noises`, C7) adds a level: one child per process, in
        declaration order, each spawning its own three axes; the realizations
        add. A single `noise` keeps the path above exactly, so every profile
        written before compounds existed reproduces its arrays bit for bit.
        """
        if self.config.noise is not None:
            return self._realize(self.noises[0], n, seeds)
        total = np.zeros((n, 3))
        for noise, child in zip(self.noises, seeds.spawn(len(self.noises))):
            total += self._realize(noise, n, child)
        return total

    def _realize(self, noise: Noise, n: int, seeds) -> np.ndarray:
        """(n,3): one process, three per-axis streams spawned from seeds."""
        children = seeds.spawn(3)
        return np.stack(
            [noise.generate(n, self.oversampled_rate,
                            np.random.default_rng(child))
             for child in children],
            axis = -1,
        )

    def _saturate(self, x: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int]]:
        """
        Clip to +/-saturation and count, PER AXIS (§8.5).

        Counted on the OVERSAMPLED grid, before filtering and decimation — which
        is the honest place: a sample that clipped and was then averaged away by
        the anti-alias filter still clipped, and the count is what tells an
        author their profile does not suit their scenario.
        """
        limit = self.config.saturation
        if limit is None:
            return x, (0, 0, 0)

        exceeded = np.abs(x) > limit
        counts = tuple(int(c) for c in exceeded.sum(axis = 0))
        return np.clip(x, -limit, limit), counts

    def _quantise(self, x: np.ndarray) -> np.ndarray:
        """
        Round to the config's LSB. (M,3) -> (M,3).

        Concrete and never overridden, alongside _saturate and _antialias. Every
        device returning a digital value quantises, and all three quantise
        identically — the only per-channel difference is the step size, which
        comes off the config.

        RETURNS THE INPUT UNTOUCHED when no quantiser is declared — the same
        array object, not a copy and not a multiply by one. §8.4.3's
        reproducibility contract is exact, and an identity multiply is a float
        round-trip that can perturb the last bit.

        ROUND-TO-NEAREST, which is what a real converter does with a mid-tread
        characteristic. Truncation would introduce a half-LSB DC offset — a bias
        no config declares, and §8.3 keeps bias as its own declared stage.

        NO RE-CLIPPING. Saturation already ran (stage 4), so |x| <= saturation,
        and full_scale is never below saturation (SensorConfig validates it). A
        value can land at most one LSB outside +/-full_scale after rounding,
        which is the converter's own top code rather than an error.

        APPLIED ON THE OVERSAMPLED GRID, before the anti-alias filter.
        Deliberate and physical: a real ADC quantises what it samples, and the
        decimation filter then averages several quantised samples together. The
        consequence is that oversampling genuinely reduces quantisation noise in
        the output, exactly as in hardware — so `oversampling` affects content
        here, not just fidelity. That is correct behaviour rather than the
        artefact a weak anti-alias filter would produce.
        """
        step = self.config.quantisation_step
        if step is None:
            return x
        return np.round(x / step) * step

    def _filter_sos(self) -> np.ndarray:
        """
        Memoized anti-alias filter, in SECOND-ORDER SECTIONS.

        SOS, never transfer-function (b, a) form. Total decimation reaches 4096
        (SamplingRanges.MAX_TOTAL_DECIMATION), and a high-order Butterworth in
        ba form loses its poles to float error well below that — producing a
        filter that is numerically unstable while looking correctly specified.
        The bound and the SOS requirement are one decision seen from two sides.

        Cutoff is the OUTPUT Nyquist: the filter exists to make decimation safe,
        so it must remove everything the output grid cannot represent.
        """
        if self._sos is None:
            output_rate = self.oversampled_rate / self.total_decimation
            cutoff = 0.5 * output_rate
            self._sos = signal.butter(
                self.sampling.filter_order, cutoff,
                btype = "low", fs = self.oversampled_rate, output = "sos",
            )
        return self._sos

    def _antialias(self, x: np.ndarray) -> np.ndarray:
        """
        Causal low-pass. (M,3) -> (M,3), same length.

        SKIPPED WHEN total_decimation == 1. There is nothing to protect
        against: the filter exists to remove content the OUTPUT grid cannot
        represent, and with no decimation the output grid is the oversampled
        grid. Both inputs are already band-limited to that Nyquist — the ideal
        channel because it is a spline, the noise because it is synthesized from
        an rfft that stops there.

        Not merely degenerate: the cutoff would land exactly at Nyquist, and
        scipy.signal.butter rejects Wn == fs/2 outright.

        [initial conditions and causality notes unchanged]
        """
        if self.total_decimation == 1:
            return x

        sos = self._filter_sos()
        zi = signal.sosfilt_zi(sos)                       # (n_sections, 2)

        out = np.empty_like(x)
        for axis in range(x.shape[1]):
            state = zi * x[0, axis]
            out[:, axis], _ = signal.sosfilt(sos, x[:, axis], zi = state)
        return out

    @property
    def group_delay(self) -> float:
        """
        The anti-alias filter's DC group delay, in seconds (§16.5).

        Published in metadata, never applied. Reported at DC because a
        Butterworth's group delay is not flat — it rises toward cutoff — so a
        single figure is necessarily the low-frequency one, which is where a
        trajectory's content lives.

        Zero when aliasing is True, since no filter runs.

        Note the sos2tf round-trip: signal.group_delay takes (b, a). That is the
        ba form _filter_sos deliberately avoids, and it is safe here only
        because the result is one number at one frequency rather than a filtered
        signal. Do not reuse the converted form for filtering.
        """
        if self.sampling.aliasing or self.total_decimation == 1:
            return 0.0
        
        sos = self._filter_sos()
        _, gd = signal.group_delay(signal.sos2tf(sos), w = [0.0],
                                   fs = self.oversampled_rate)
        return float(gd[0] / self.oversampled_rate)

    def _decimate(self, x: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Keep every total_decimation-th sample. (M,3) -> (M//d, 3).

        Plain slicing, not scipy.signal.decimate — that would apply its own
        filter, which this pipeline has already done with a cutoff chosen from
        the declared sampling config rather than from a library default.
        """
        step = self.total_decimation
        return x[::step], t[::step]

    # ── The pipeline ──────────────────────────────────────────────────────────

    @staticmethod
    def _offset(offset: np.ndarray, shape: tuple) -> np.ndarray:
        """
        An additive body-frame term the SCENARIO supplies, (M,3) on the
        oversampled grid: today the magnetometer's hard iron (IdealChannels).
        Added at stage 3, after the device's own offsets, so the magnetometer
        reads S·B + h(t).
        """
        offset = np.asarray(offset, dtype = float)
        if offset.shape != shape:
            raise ValueError(
                f"offset has shape {offset.shape}; the channel is {shape}"
            )
        return offset

    def measure(self, ideal_body: np.ndarray, t: np.ndarray, seeds,
                offset: np.ndarray | None = None) -> DeviceMeasurement:
        """
        (M,3) ideal body channel on the oversampled grid -> DeviceMeasurement.

        NEVER OVERRIDDEN. The stage order is the contract (§8.3), and a subclass
        that reordered it would produce a plausible signal no profile describes.

        seeds is a SeedSequence, not an rng (§8.7). This device's level-2 child;
        the three axis streams are spawned inside _noise.
        """
        x = np.asarray(ideal_body, dtype = float)
        t = np.asarray(t, dtype = float)

        x = x + self._noise(x.shape[0], seeds)            # 2
        x = self._apply_offsets(x, t)                     # 3
        if offset is not None:                            # 3, scenario's
            x = x + self._offset(offset, x.shape)
        x, clipped = self._saturate(x)                    # 4
        x = self._apply_nonlinear(x)                      # 5

        if not self.sampling.aliasing:                    # 6
            x = self._antialias(x)

        values, t_out = self._decimate(x, t)              # 7

        return DeviceMeasurement(
            channel = self.channel,
            values = values,
            t = t_out,
            clipped = clipped,
            group_delay = self.group_delay,
        )