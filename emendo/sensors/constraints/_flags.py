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

    RATE IS RESERVED BUT NOT SET IN v1. Angular rate comes from the ATTITUDE
    generator, which has no structural interface — §5.2.1's segment_poly exists
    only on the kinematic side. So RATE cannot be checked exactly the way the
    other five are, and ConstraintChecker deliberately leaves it clear rather
    than mixing an exact verdict with a sampled one under the same bit.

    The bit stays allocated so adding the check later does not renumber VOLUME.
    """
    NONE    = 0
    SPEED   = 1 << 0
    ACCEL   = 1 << 1
    LATERAL = 1 << 2
    JERK    = 1 << 3
    RATE    = 1 << 4        # reserved, not set in v1
    VOLUME  = 1 << 5

    @staticmethod
    def checked() -> tuple["Violation", ...]:
        """
        The constraints ConstraintChecker actually evaluates.

        The ONE place the v1 scope is declared. Reports key their counts off
        this, and §4.10 reflects it, so a hand-written second list anywhere else
        is the §5.3 mistake in a new location.
        """
        return (Violation.SPEED, Violation.ACCEL, Violation.LATERAL,
                Violation.JERK, Violation.VOLUME)

    @staticmethod
    def names() -> tuple[str, ...]:
        """Lowercase names of the checked constraints, in bit order."""
        return tuple(v.name.lower() for v in Violation.checked())