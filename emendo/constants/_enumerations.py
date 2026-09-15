# Imports

# Implementation
class Enumerations:                         # namespace, no instantiation
    ORIENTATION_MODES   = ("independent", "velocity_aligned")
    ENDPOINT_CONDITIONS = ("clamped", "natural")
    ENFORCEMENT         = ("warn", "reject")
    TIERS               = ("live", "authoritative")
    SPLINE_ORDERS       = (3, 5)