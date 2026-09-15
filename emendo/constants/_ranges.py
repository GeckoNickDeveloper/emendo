# Imports

# Implementation
class LimitsRanges:                         # namespace, no instantiation
    VELOCITY        = (0.0, 1000.0)
    ACCELERATION    = (0.0, 500.0)
    LATERAL         = (0.0, 500.0)
    JERK            = (0.0, 10_000.0)
    ANGULAR_RATE    = (0.0, 100.0)
    
class ZoneRanges:                         # namespace, no instantiation
    EXTENT          = (1.0, 10_000.0)

class AnchorRanges:                         # namespace, no instantiation
    LATITUDE        = (-90.0, 90.0)
    LONGITUDE       = (-180.0, 180.0)
    ALTITUDE        = (0.0, 50_000.0)