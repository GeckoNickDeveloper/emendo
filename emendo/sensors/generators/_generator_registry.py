"""
Generator selector resolution.

THE SINGLE SOURCE OF TRUTH for which generators exist (§5.3). A selector string
in scenario.json is valid if and only if it appears in a map below — there is no
parallel enumeration, and constants/enumerations.py deliberately carries none.

WHY A SEPARATE MODULE, not class attributes on Generator. GeneratorConfig.
__post_init__ must validate its selectors, which means importing whatever holds
the maps; Generator's constructor takes a GeneratorConfig. Maps on Generator
would therefore be a genuine import cycle. Extracting them matches what
NoiseRegistry and EstimatorRegistry already do, and it leaves Generator as a
true facade rather than a facade that also happens to own the lookup tables.

Dependency order is then acyclic:
    _authored_data  ->  _generator_config  ->  _generator_registry  ->  ABCs
                                                                    ->  concretes
    _generator (facade)  ->  _generator_registry, _generator_config

FORWARD LOOKUP, unlike NoiseRegistry. A noise kind is carried by the CONFIG'S
TYPE, so NoiseRegistry.create reverse-looks-up from an instance. A generator
selector is a STRING FIELD on GeneratorConfig, so resolution is dict access by
name. The asymmetry is deliberate: a noise declaration's fields differ per kind
and need a subclass, while every generator reads the same AuthoredData and needs
only a name.

THREE MAPS, NOT ONE. The three roles take different constructor arguments —
attitude may require the kinematic generator (§5.6) — so a single map would
need a branch at every call site. Three maps and three create methods put that
branch in exactly one place, where the REQUIRES_KINEMATIC contract is also
enforced.

§5.3 — every map is a class attribute WITH A VALUE. A bare annotation does not
exist at runtime, so neither the validator nor §4.10's reflection would find
anything to read.
"""

# Imports
from ._attitude_generator import AttitudeGenerator
from ._authored_data import AuthoredData
from ._kinematic_generator import KinematicGenerator
from ._magnetic_generator import MagneticGenerator

from ._cubic_kinematic_generator import CubicKinematicGenerator
from ._quintic_kinematic_generator import QuinticKinematicGenerator
from ._spline_attitude_generator import SplineAttitudeGenerator
from ._velocity_aligned_attitude_generator import VelocityAlignedAttitudeGenerator
from ._clamped_spline_attitude_generator import ClampedSplineAttitudeGenerator
from ._anchor_magnetic_generator import AnchorMagneticGenerator

# Implementation
class GeneratorRegistry:
    """
    Selector string -> implementation class, for each of the three roles.

    All methods static: no instance state, and a module-level function would put
    the maps and their accessors in different places.
    """

    _kinematic_map: dict[str, type[KinematicGenerator]] = {
        "cubic":            CubicKinematicGenerator,
        "quintic":          QuinticKinematicGenerator,
    }

    _attitude_map: dict[str, type[AttitudeGenerator]] = {
        "spline":           SplineAttitudeGenerator,
        "velocity_aligned": VelocityAlignedAttitudeGenerator,
        "clamped_spline":   ClampedSplineAttitudeGenerator,
    }

    _magnetic_map: dict[str, type[MagneticGenerator]] = {
        "anchor":           AnchorMagneticGenerator,
    }

    # ── Class resolution ──────────────────────────────────────────────────────
    #
    # Separate from instantiation because GeneratorConfig.__post_init__ needs
    # the CLASS — to read SUPPORTED_ORDERS and call minimum_keyframes — at a
    # point where no instance can exist yet (§5.4).

    @staticmethod
    def kinematic_class(selector: str) -> type[KinematicGenerator]:
        try:
            return GeneratorRegistry._kinematic_map[selector]
        except KeyError:
            raise KeyError(
                f"unknown kinematic selector {selector!r}. "
                f"Registered: {GeneratorRegistry.kinematic_selectors()}"
            ) from None

    @staticmethod
    def attitude_class(selector: str) -> type[AttitudeGenerator]:
        try:
            return GeneratorRegistry._attitude_map[selector]
        except KeyError:
            raise KeyError(
                f"unknown attitude selector {selector!r}. "
                f"Registered: {GeneratorRegistry.attitude_selectors()}"
            ) from None

    @staticmethod
    def magnetic_class(selector: str) -> type[MagneticGenerator]:
        try:
            return GeneratorRegistry._magnetic_map[selector]
        except KeyError:
            raise KeyError(
                f"unknown magnetic selector {selector!r}. "
                f"Registered: {GeneratorRegistry.magnetic_selectors()}"
            ) from None

    # ── Instantiation ─────────────────────────────────────────────────────────

    @staticmethod
    def create_kinematic(selector: str, data: AuthoredData,
                         config) -> KinematicGenerator:
        return GeneratorRegistry.kinematic_class(selector)(data, config)

    @staticmethod
    def create_attitude(selector: str, data: AuthoredData, config,
                        kinematic: KinematicGenerator | None = None
                        ) -> AttitudeGenerator:
        """
        Build the attitude generator, wiring the kinematic dependency.

        THE ORDERING CONSTRAINT LIVES HERE (§5.6). velocity_aligned derives
        heading from the velocity direction, so it needs a constructed
        KinematicGenerator. Generator.__init__ must therefore build kinematic
        FIRST — and this is where that requirement is enforced rather than
        assumed.

        Checking REQUIRES_KINEMATIC before construction turns what would
        otherwise be an AttributeError deep inside a rotation call into a
        legible failure naming the selector.
        """
        cls = GeneratorRegistry.attitude_class(selector)
        if cls.REQUIRES_KINEMATIC and kinematic is None:
            raise ValueError(
                f"attitude selector {selector!r} requires a KinematicGenerator; "
                f"none was supplied. Generator must construct the kinematic "
                f"generator before the attitude generator."
            )
        return cls(data, config, kinematic)

    @staticmethod
    def create_magnetic(selector: str, data: AuthoredData,
                        config) -> MagneticGenerator:
        return GeneratorRegistry.magnetic_class(selector)(data, config)

    # ── Reflection (§4.10) ────────────────────────────────────────────────────
    #
    # Insertion order, not sorted. The maps are written simplest-first, which is
    # the order studio should present them in; alphabetical would put
    # "velocity_aligned" before "spline" and lead an author with the special
    # case.

    @staticmethod
    def kinematic_selectors() -> tuple[str, ...]:
        return tuple(GeneratorRegistry._kinematic_map.keys())

    @staticmethod
    def attitude_selectors() -> tuple[str, ...]:
        return tuple(GeneratorRegistry._attitude_map.keys())

    @staticmethod
    def magnetic_selectors() -> tuple[str, ...]:
        return tuple(GeneratorRegistry._magnetic_map.keys())

    @staticmethod
    def supported_orders(selector: str) -> tuple[int, ...]:
        """
        Spline orders a kinematic selector supports.

        §5.3 — the class that resolves the selector is the thing that knows its
        own capabilities, which is why there is no global SPLINE_ORDERS list.
        studio's order dropdown reads this and changes when the generator
        selector changes; a global list would offer 5 for a generator that only
        does cubic.

        Kinematic only. spline_order is a TEMPORAL b-spline degree on the
        position keyframes. The attitude generators interpolate rotations with
        their own fixed scheme, and a magnetic generator interpolating in SPACE
        (over zone vertices, say) would have its own parameter, not this one.
        """
        return GeneratorRegistry.kinematic_class(selector).SUPPORTED_ORDERS
    
    @staticmethod
    def supported_endpoints(selector: str) -> tuple[str, ...]:
        """Endpoint conditions a kinematic selector supports. Kinematic only,
        for the same reason as supported_orders."""
        return GeneratorRegistry.kinematic_class(selector).SUPPORTED_ENDPOINTS