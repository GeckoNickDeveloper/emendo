# Imports

# Implementation
class LimitRanges:                         # namespace, no instantiation
    VELOCITY         = (0.0, 1000.0)
    ACCELERATION     = (0.0, 500.0)
    LATERAL          = (0.0, 500.0)
    JERK             = (0.0, 10_000.0)
    ANGULAR_RATE     = (0.0, 100.0)
    ZONE_EXTENT      = (1.0, 10_000.0)
    ANCHOR_LATITUDE  = (-90.0, 90.0)
    ANCHOR_LONGITUDE = (-180.0, 180.0)
    ANCHOR_ALTITUDE  = (0.0, 50_000.0)

class Enumerations:
    ORIENTATION_MODES   = ("independent", "velocity_aligned")
    ENDPOINT_CONDITIONS = ("clamped", "natural")
    ENFORCEMENT         = ("warn", "reject")
    TIERS               = ("live", "authoritative")
    SPLINE_ORDERS       = (3, 5)