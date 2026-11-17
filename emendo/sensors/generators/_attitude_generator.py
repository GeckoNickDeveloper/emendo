"""
Attitude generation interface.

THE FRAME IS IN THE NAME (§5.5). `angular_rate_world`, not `angular_rate` — a
bare name is DEFECTS.md D3's exact shape, and the cost of getting it wrong is a
sign error that produces plausible data.

KINEMATIC DEPENDENCY. Under orientation_mode = "velocity_aligned" (§5.6),
attitude is DERIVED from the trajectory: heading comes from the velocity
direction, with roll authored on top. That makes the attitude generator depend
on the kinematic one, which no other generator does.

It is an OPTIONAL constructor argument rather than a separate interface:
implementations that do not need it ignore it, implementations that do require
it. The alternative — a second ABC for trajectory-dependent attitude — would
make Generator branch on which kind it resolved, and the branch would live in
the facade rather than in the implementation that cares.

CONSEQUENCE, and it is a real ordering constraint: Generator.__init__ MUST
construct the kinematic generator before the attitude generator. That order is
not incidental and is asserted in the facade.
"""

# Imports
from __future__ import annotations
from typing import TYPE_CHECKING
from abc import ABC, abstractmethod

import numpy as np
from scipy.spatial.transform import Rotation

from ._authored_data import AuthoredData
from ._kinematic_generator import KinematicGenerator

if TYPE_CHECKING:
    # Annotation only. GeneratorConfig imports GeneratorRegistry, which imports
    # this module — a real import here would close that loop. No generator ever
    # CALLS into the config, so the dependency was never real.
    from ._generator_config import GeneratorConfig

# Implementation
class AttitudeGenerator(ABC):
    """
    Body orientation and angular rate, in the ENU world frame.

    Rate-free and stateless, on the same terms as KinematicGenerator.
    """

    #: Whether this implementation requires the kinematic generator. Declared
    #: rather than inferred so Generator can fail loudly at construction with a
    #: clear message, instead of an AttributeError deep inside a rotation call.
    REQUIRES_KINEMATIC: bool = False
    #: Which columns of AuthoredData.attitude this generator actually READS.
    #: Subset of ("roll", "pitch", "yaw"), in that order.
    #:
    #: DECLARED, NOT INFERRED. A generator that ignores pitch and yaw looks
    #: identical from outside to one that reads them — the unused columns simply
    #: have no effect — so without this, studio would have to hardcode which
    #: selector ignores what, which is the second source of truth §4.1 exists to
    #: prevent. Reflected through Capabilities.selectors().
    #:
    #: Ignoring a column is not an error: an author may leave it at zero or
    #: leave stale values there. This exists so the editor can SAY so rather
    #: than letting them spend time on keyframes that do nothing.
    AUTHORED_COLUMNS: tuple[str, ...] = ("roll", "pitch", "yaw")

    #: Whether a rest phase may be glued to this generator's ends (C5): only
    #: one whose angular rate is zero at both ends joins a held pose without a
    #: step. Checked by GeneratorConfig, reflected by Capabilities.
    SUPPORTS_REST: bool = False

    def __init__(self, data: AuthoredData, config: GeneratorConfig,
                 kinematic: KinematicGenerator | None = None):
        self.data: AuthoredData = data
        self.config: GeneratorConfig = config
        self.kinematic: KinematicGenerator | None = kinematic

    @abstractmethod
    def rotation(self, t) -> Rotation:
        """
        BODY -> WORLD rotation at each t.

        NOTE THE DIRECTION, and note that it is the INVERSE of what is
        published. Reference.quat_ref is world->body (conventions.Quaternions.
        DIRECTION), because that is what an estimator produces and therefore
        what it must be compared against. The inversion happens in GroundTruth,
        not here.

        Returned as a scipy Rotation, not as an array, so the caller cannot
        misread the quaternion order. Order and sign conventions apply only when
        it is serialized.
        """

    @abstractmethod
    def angular_rate_world(self, t) -> np.ndarray:
        """
        (N,3) ENU rad/s. WORLD frame.

        THE TRAP (§5.5): scipy's RotationSpline(t, 1) returns a BODY-frame rate.
        That behaviour is undocumented and was confirmed empirically. An
        implementation built on RotationSpline MUST convert, inside itself, and
        the conversion must not leak into the interface — which is what the
        `_world` suffix is enforcing.

        GroundTruth then rotates this into the body frame along with everything
        else, in the single frame-crossing block (§7.1). A generator returning a
        body-frame rate would be rotated a second time and the error would look
        like a plausible gyro bias.
        """