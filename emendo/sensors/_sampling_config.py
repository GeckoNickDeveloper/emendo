"""
Sampling declaration — the grid and the pipeline's fidelity knobs (§4.3, §8.3).

NOT SCENARIO DATA. A scenario knows nothing about sample rates; a profile
declares them. That split is what makes the same trajectory reproducible at any
rate (§0.1).
"""

# Imports
from dataclasses import dataclass

from ..constants import ranges
from ..errors import ConfigurationError

# Implementation
@dataclass(frozen = True, kw_only = True)
class SamplingConfig:
    """
    OUTPUT rate, internal oversampling, and the anti-alias filter.

    THE FLAG IS NAMED `aliasing`, NOT `anti_aliasing` (§8.3). True means
    aliasing HAPPENS — the filter is skipped. A field named anti_aliasing
    carrying the opposite polarity, reconciled only inside a serializer, is a
    silent sign error of exactly the class §5.8 exists to prevent.

    Default False: the filter runs. Aliasing is something an author opts INTO,
    normally to study what an instrument without a decent decimation filter
    does.
    """
    frequency: float                       # Hz, the OUTPUT rate
    oversampling: int = 1                  # internal rate = frequency * this
    aliasing: bool = False                 # True -> skip the anti-alias filter

    #: Butterworth order for the anti-alias filter.
    #:
    #: DECLARED, NOT FIXED, because Butterworth is a gentle filter and the
    #: residual aliasing is large enough to matter. [VERIFIED: computed] For
    #: white noise with cutoff at the output Nyquist, the power folding back
    #: into the passband is:
    #:     order 2  ~27%     (-12.5 dB at 2x Nyquist)
    #:     order 4  ~11%     (-24.4 dB)
    #:     order 6  ~6.7%    (-36.6 dB)
    #:     order 8  ~4.8%    (-48.8 dB)
    #:
    #: At order 2 roughly a quarter of the declared noise power folds back, so
    #: the realized density runs ~13% high AND the excess is spectrally coloured
    #: — which contradicts §8.4.1's promise that a profile declares the density
    #: its output carries. The ratio also shifts with oversampling, so a fixed
    #: low order would make noise content depend on a field meant to control
    #: fidelity.
    #:
    #: Default 4 as the practical knee. Note even order 8 leaves ~4.8%: this is
    #: a choice of where to stop, not a threshold to clear. An author studying
    #: aliasing artefacts specifically should set `aliasing = True` rather than
    #: lowering this.
    #:
    #: (2nd order is conventional for the ANALOG filter ahead of an ADC, where
    #: each pole costs op-amps and board area. A digital decimation filter has
    #: no such constraint.)
    filter_order: int = 4

    def __post_init__(self):
        low, high = ranges.SamplingRanges.FREQUENCY
        if not (low <= self.frequency <= high):
            raise ConfigurationError(
                f"sampling frequency {self.frequency} outside [{low}, {high}] Hz"
            )

        low, high = ranges.SamplingRanges.OVERSAMPLING
        if not (low <= self.oversampling <= high):
            raise ConfigurationError(
                f"oversampling {self.oversampling} outside [{low}, {high}]"
            )

        low, high = ranges.SamplingRanges.FILTER_ORDER
        if not (low <= self.filter_order <= high):
            raise ConfigurationError(
                f"filter_order {self.filter_order} outside [{low}, {high}]"
            )

    @property
    def oversampled_rate(self) -> float:
        """Hz the device pipeline runs at internally, before decimation."""
        return self.frequency * self.oversampling