"""
Noise process base.

THE BASE OWNS THE TRANSFORM. Every colored kind is the same algorithm — draw
white in the frequency domain, multiply by a per-bin amplitude curve, inverse
transform — differing only in that curve. Writing the rfft/DC/Nyquist/scaling
machinery once is not deduplication for its own sake: conventions.Spectral
declares three conventions every kind must honour identically, and §8.4.3's
contract says a realization depends on (seed, oversampled rate, n) and nothing
else. Five copies of that machinery is five chances for one kind to consume the
rng differently from the others — a reproducibility break no single-kind test
would catch.

Subclasses supply `_shape(f)`: a pure function from frequency to amplitude
multiplier. It is the only thing that varies, it is trivially testable in
isolation, and a new kind cannot accidentally change how the rng is drawn.

ONE OBJECT, THREE STREAMS (§8.7). A Device holds ONE Noise and calls generate()
three times, once per axis, each with its own rng. Config is per-object; rng is
per-call.

ONE AXIS PER CALL. generate returns (n,), not (n,3). A shape-taking signature
invites a single (n,3) draw, which is DEFECTS.md D23 one level down — the three
axes would share a stream and be correlated.
"""

# Imports
from abc import ABC, abstractmethod

import numpy as np

from ...constants import conventions
from ._noise_config import NoiseConfig

# Implementation
class Noise[TConfig: NoiseConfig](ABC):
    """
    A noise process bound to one declaration.

    TConfig ties an implementation to the config subclass it consumes, so
    NoiseRegistry.create cannot pair a PinkNoise with a WhiteNoiseConfig
    without the type checker objecting.
    """

    def __init__(self, config: TConfig):
        self.config: TConfig = config

    # ── The varying part ──────────────────────────────────────────────────────

    @abstractmethod
    def _shape(self, f: np.ndarray) -> np.ndarray:
        """
        Amplitude multiplier per frequency bin. Returns the shape of `f`.

        `f` is the rfft frequency grid in Hz, STRICTLY POSITIVE — DC is excluded
        by the caller, so an implementation never divides by zero and never has
        to special-case bin 0.

        MUST return 1.0 at f_ref. That is what makes `density` mean "amplitude
        spectral density AT f_ref" (§8.4.1) rather than an arbitrary scale.
        Subclasses get it by construction, since (f/f_ref)**e is 1.0 at f_ref,
        but it is a contract rather than an accident and is asserted per kind.
        """

    # ── The invariant part ────────────────────────────────────────────────────

    def generate(self, n: int, f_os: float, rng) -> np.ndarray:
        """
        One axis of noise. Returns (n,) in the channel's units.

        `f_os` is the OVERSAMPLED rate (frequency * oversampling), not the
        output rate — noise is injected before decimation (§8.3), so the
        spectrum is synthesized on the oversampled grid.

        §8.4.3 — the realization is a function of (rng state, f_os, n) and
        nothing else. It does not depend on how many times generate has been
        called, because each axis receives its own rng from Device._noise's
        spawn(3).
        """
        if n <= 0:
            return np.zeros(0, dtype = float)

        # Draw in the FREQUENCY domain, not the time domain. Shaping a
        # time-domain draw needs a filter whose transient depends on record
        # length; shaping a spectrum does not, which is what keeps the
        # realization a function of n rather than of history.
        n_bins = n // 2 + 1
        spectrum = (rng.standard_normal(n_bins)
                    + 1j * rng.standard_normal(n_bins))

        freqs = np.fft.rfftfreq(n, d = 1.0 / f_os)

        # DC — conventions.Spectral.DC_BIN. A nonzero mean is BIAS, a separate
        # stage with its own declared parameters (§8.3 _apply_offsets, §8.4.5).
        # Leaving DC in the draw would give every realization a random offset
        # no config declares.
        spectrum[0] = 0.0

        # Shaping, on strictly-positive bins only.
        spectrum[1:] *= self._shape(freqs[1:])

        # Nyquist — conventions.Spectral.NYQUIST_BIN. For even n the last bin is
        # Nyquist and must be REAL for the inverse transform to be real, so it
        # cannot carry independent phase like every other bin. Drawing it anyway
        # makes even-n and odd-n records differ in variance and in degrees of
        # freedom — a silent n-dependence in a library whose contract is that
        # only (seed, f_os, n) matter. Zeroing costs one bin at the extreme band
        # edge, which the §8.3 anti-alias filter removes in the next stage.
        if n % 2 == 0 and conventions.Spectral.NYQUIST_BIN == "zero":
            spectrum[-1] = 0.0

        values = np.fft.irfft(spectrum, n = n)

                # Scale to the declared density.
        #
        # Normalize by the EXPECTED std of the draw, NOT the realized one.
        # Dividing by np.std(values) would force every realization to identical
        # variance, removing exactly the run-to-run spread §13.5's
        # multiple-seeds axis exists to measure. Sigma must be correct in
        # EXPECTATION and vary per seed, as a real instrument does.
        #
        # THE FACTOR — irfft carries a 1/n, so by Parseval
        #     var(x) = (1/n^2) * sum|X_k|^2   over the FULL spectrum.
        # With DC and Nyquist zeroed, the remaining ~n/2 bins each appear twice
        # (k and n-k) and E|X_k|^2 = 2 for a unit complex normal, giving
        #     sum|X_k|^2 ~ 2n   ->   var(x) = 2/n   ->   std(x) = sqrt(2/n).
        # Holds for odd n as well: no Nyquist bin, same sum.
        #
        # Note this is the flat-spectrum factor. A shaped kind inherits whatever
        # its curve does to it, which is intended — see _target_sigma.
        #
        # [VERIFIED: measured] raw irfft std at n=2**16 is 5.512e-3 against a
        # predicted 5.524e-3; ratio holds to ~0.5% across n = 1024..65537, even
        # and odd. tests/test_noises.py::test_white_sigma_matches_density is the
        # standing check.
        expected = np.sqrt(2.0 / n)
        values *= (self._target_sigma(f_os) / expected)

        return values

    def _target_sigma(self, f_os: float) -> float:
        """
        Time-domain standard deviation for a FLAT spectrum at the declared
        density, at the oversampled rate.

        A shaped kind inherits whatever its curve does to this, which is the
        intended behaviour: two processes with the same density and f_ref carry
        equal power AT f_ref and differ in how it is distributed. Consequence —
        pink at density D does NOT have the same time-domain sigma as white at
        density D. "Sigma" is therefore not a stable property across kinds; if
        a sigma figure is ever wanted in metadata it must be measured, not
        derived.

        [VERIFY: IEEE Std 952] — sqrt(f_os / 2) is the standard one-sided
        density convention.

        ASSUMES `config.density` EXISTS. The TConfig bound does not enforce it:
        SilentNoiseConfig has no such field. SilentNoise never reaches here
        because it overrides generate entirely, but the base is relying on a
        property its own type bound does not guarantee. Fixing it properly
        means a _DensityNoiseConfig intermediate, which was declined for the
        reasons in _noise_config.py. Documented rather than fixed.
        """
        return self.config.density * np.sqrt(f_os / 2.0)