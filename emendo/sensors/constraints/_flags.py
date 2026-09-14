# Imports
from enum import IntFlag, auto

# Implementation
class Violation(IntFlag):
    NONE    = 0
    SPEED   = auto()
    ACCEL   = auto()
    LATERAL = auto()
    JERK    = auto()
    RATE    = auto()
    VOLUME  = auto()