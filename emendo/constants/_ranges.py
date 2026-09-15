# Imports

# Implementation
class Limits:                         # namespace, no instantiation
    VELOCITY         = (0.0, 1000.0)
    ACCELERATION     = (0.0, 500.0)
    LATERAL          = (0.0, 500.0)
    JERK             = (0.0, 10_000.0)
    ANGULAR_RATE     = (0.0, 100.0)
    
class Zone:                         # namespace, no instantiation
    ZONE_EXTENT      = (1.0, 10_000.0)

class Anchor:                         # namespace, no instantiation
    ANCHOR_LATITUDE  = (-90.0, 90.0)
    ANCHOR_LONGITUDE = (-180.0, 180.0)
    ANCHOR_ALTITUDE  = (0.0, 50_000.0)