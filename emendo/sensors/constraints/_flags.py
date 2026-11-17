"""
Violation bits.

ONE BIT PER CONSTRAINT, packed into an IntFlag over uint8. A sample violating
three limits carries three bits, so the published flag array stays (N,) rather
than (N,6) — six times the bytes for the same information (§13.2).

VALUES ARE PART OF THE PUBLISHED ARTIFACT. A consumer decoding a flags array
from a .npz uses these numbers, so reassigning a bit silently reinterprets every
file already published. They are written explicitly rather than with auto() for
that reason: auto() makes the values implicit, and inserting a member would
renumber everything after it.
"""

# Imports
from enum import IntFlag

# Implementation
class Violation(IntFlag):
    """
    The constraints of §6.2.

    RATE IS CHECKED ON SAMPLES (C12). Angular rate comes from the ATTITUDE
    generator, which has no structural interface — §5.2.1's segment_poly exists
    only on the kinematic side, and |omega|^2 is not a polynomial anyway. So
    RATE's verdict, peak and spans come from the caller's grid, unlike the
    other five; ConstraintReport says which figures are which.

    Bit 16 kept its value: it was reserved so adding the check would not
    renumber VOLUME.
    """
    NONE    = 0
    SPEED   = 1 << 0
    ACCEL   = 1 << 1
    LATERAL = 1 << 2
    JERK    = 1 << 3
    RATE    = 1 << 4        # grid-bound (C12)
    VOLUME  = 1 << 5

    @staticmethod
    def checked() -> tuple["Violation", ...]:
        """
        The constraints ConstraintChecker actually evaluates.

        The ONE place the checked scope is declared. Reports key their counts
        off this, and §4.10 reflects it, so a hand-written second list anywhere
        else is the §5.3 mistake in a new location. All six, in bit order.
        """
        return (Violation.SPEED, Violation.ACCEL, Violation.LATERAL,
                Violation.JERK, Violation.RATE, Violation.VOLUME)

    @staticmethod
    def sampled() -> tuple["Violation", ...]:
        """
        The checked constraints whose verdict, peak and spans come from the
        caller's grid rather than from segment_poly. A subset of checked().
        """
        return (Violation.RATE,)

    @staticmethod
    def names() -> tuple[str, ...]:
        """Lowercase names of the checked constraints, in bit order."""
        return tuple(v.name.lower() for v in Violation.checked())