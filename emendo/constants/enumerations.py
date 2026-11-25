"""
Closed string vocabularies.

WHAT BELONGS HERE — a fixed set of permitted strings with NO registry behind
it. If a name is resolved by something that instantiates a class, it does not
belong here: §5.3 requires that names validate against the registry that
resolves them, never against a parallel list. That excludes noise kinds
(NoiseRegistry), generator selectors (Generator's three maps) and spline orders
— the last because supported orders are a property of each KinematicGenerator
subclass, not a global set, so a cubic and a quintic generator do not share one
list.

The test: if adding a new value would require writing a class, it is a registry.
If it would require only editing this file, it is an enumeration.

AUTHORED vs INTERNAL — marked per class. Authored vocabularies appear in
scenario.json or profile.json and are rendered by studio as dropdowns;
Capabilities.enumerations() exposes those and only those (§4.10). Internal
vocabularies never appear in an authored file and are not part of the external
listing surface.

All values are structural identifiers, not measurements — no provenance
markers apply.
"""

# Imports

# Implementation
class Endpoints:                        # namespace, no instantiation
    """
    GeneratorConfig.endpoint_start / .endpoint_end (§4.2). AUTHORED.

    Spline boundary conditions. Applied independently at each end, which is why
    the config carries two fields rather than one — a trajectory may start from
    rest and end in motion.
    """
    CONDITIONS = (
        "clamped",              # zero first derivative at the endpoint
        "natural",              # zero second derivative at the endpoint
    )


class Enforcement:                      # namespace, no instantiation
    """
    Limits.enforce (§4.2, §6.9). AUTHORED.

    What a constraint violation MEANS for this scenario — a property of the
    scenario's intent, not of the checker.

    §6.3 — neither value causes an exception at generation time. Violations are
    always per-sample flags. "reject" governs what a CONSUMER does with the
    result: studio hard-blocks export (§4.1 of the studio directives), and the
    CLI marks the run unusable. A scenario deliberately probing an estimator's
    behaviour past its envelope is legitimate and declares "warn".
    """
    ACTIONS = (
        "warn",                 # violations recorded; the run stands
        "reject",               # violations invalidate the run; export blocked
    )


class Tiers:                            # namespace, no instantiation
    """
    ConstraintReport.tier (§6.5, §6.6). INTERNAL.

    Not authored — the tier is chosen by the CALLER at check time, from the
    grid it is checking on. The same ConstraintChecker produces both by being
    called twice with different t arrays (§6.6).

    Recorded in the report because a violation count is meaningless without the
    grid density that produced it: a coarse live check and a fine authoritative
    check legitimately disagree, and the tier is what makes that disagreement
    interpretable rather than a contradiction.
    """
    LEVELS = (
        "live",                 # coarse grid, interactive feedback
        "authoritative",        # output grid, the recorded verdict
    )


class Missing:                          # namespace, no instantiation
    """
    How evaluate fills the samples a slower sensor did not take (multi-rate
    scoring, ruling of 17 November 2026). INTERNAL: chosen at evaluation time,
    recorded in the report, never authored.

    The run is scored on the FASTEST sensor's grid. "repeat" hands every
    estimator the last sample of a slower channel; "skip" hands it None, and an
    estimator that cannot do without that channel is REFUSED, not scored
    (BaseEstimator.SKIPPABLE).
    """
    MODES = (
        "repeat",               # the last sample of a slower channel, again
        "skip",                 # None; refused outside the filter's SKIPPABLE
    )

class CovarianceFrames:                 # namespace, no instantiation
    """
    BaseEstimator.COVARIANCE_FRAME (§12). INTERNAL: declared by a filter's
    code, never authored.

    The frame a filter's covariance() is expressed in. NEES is computed in the
    world frame (§11.1's error rotation is world -> world), so a "body"
    covariance is rotated into it by the harness with the filter's own
    estimate; the filter is never asked to convert.
    """
    FRAMES = (
        "world",                # default: already the frame NEES uses
        "body",                 # rotated to world by the harness
    )


class Disturbances:                     # namespace, no instantiation
    """
    The disturbance windows a report counts (§11.7). INTERNAL: chosen by the
    library, recorded in the report and the series archive, never authored.

    Each is read from the run's truth: the dipoles' share of the field, the
    hard-iron offset, and the kinematic acceleration. In this order in every
    report, so two reports line up without inspecting keys.
    """
    KINDS = (
        "dipole",               # |dipole_magnetic_field| above a threshold
        "hard_iron",            # the offset differs from its value at sample 0
        "dynamic",              # |acc_kinematic_body| above a threshold
    )