# emendo/constants/_schema.py
"""
File format versions.

Three independent version numbers, one per file type that crosses a
compatibility boundary. Independent because a change to scenario.json's layout
must not force profile.json to be rewritten (§4.5) — they are parsed by
different serializers with no shared fields.

Schema version is NOT the emendo version. emendo 0.0.1 and emendo 0.4.0 may
both read and write schema 1; a schema bump and a release are unrelated events.
§13.4 records both in output metadata, separately, for exactly this reason.
Library versions are NOT here — pyproject.toml declares them and
Capabilities.library_versions() queries them at runtime. Constants and runtime
lookups have different lifetimes.

READER RULE (current)
    version != CURRENT  ->  reject

    Major-only versioning, so every layout change is breaking and the test is
    equality. MINIMUM_SUPPORTED is present at the same value as CURRENT and is
    NOT yet consulted; it exists so the first backward-compatible read is a
    one-line change rather than a refactor.

READER RULE (future, if adopted)
    version < MINIMUM_SUPPORTED  ->  reject   (too old; support dropped)
    version > CURRENT            ->  reject   (written by a newer emendo)
    otherwise                    ->  accept   (defaults fill absent fields)

    Under that rule the version number carries no meaning alone — the PAIR
    does. CURRENT=3, MINIMUM_SUPPORTED=1 means "three layouts, all still
    readable"; CURRENT=3, MINIMUM_SUPPORTED=3 means "three layouts, only the
    newest readable".

    The test for which number a change may bump:
        A change is ADDITIVE (bump CURRENT only) if and only if every field it
        adds has a default, AND that default reproduces the previous version's
        behaviour exactly. If a new field has no sensible default, or its
        default changes what an old file MEANS, the change is not additive and
        both numbers move.

    Deferred deliberately: the pair rule is only worth its complexity once
    files are exchanged between parties on different emendo versions. Until
    then equality is simpler and strictly safer.

All values here are structural — they are counts of layout revisions, not
measurements — so no provenance markers apply.
"""

# Imports

# Implementation
class Schema:                           # namespace, no instantiation
    """
    Current and minimum-supported versions per file type.

    CURRENT is what a serializer WRITES. MINIMUM_SUPPORTED is the oldest a
    reader would accept under the future rule above; today the reader tests
    equality against CURRENT and ignores it.

    Bump CURRENT when the corresponding file's LAYOUT changes — a field added,
    removed, renamed, restructured, or given a new meaning. Do NOT bump it when
    a permitted RANGE changes: that is a _ranges.py edit, and a file that no
    longer validates is not a file the reader failed to understand. The two
    failures are different and the version should not conflate them.
    """

    # scenario.json — §4.2. The complete physical situation: authored data,
    # generation selectors, constraint limits, provenance.
    SCENARIO_CURRENT            = 1
    SCENARIO_MINIMUM_SUPPORTED  = 1

    # profile.json — §4.3. The reusable instrument declaration: sampling,
    # per-sensor noise, bias, saturation, decimation.
    PROFILE_CURRENT             = 1
    PROFILE_MINIMUM_SUPPORTED   = 1

    # Generated output — §13.2, §13.4. The .npz payload plus its metadata
    # block. Versioned because it is a published artifact a third party parses
    # without ever seeing the two files above; §16.2's split-vs-joined ruling
    # will change its layout and must bump this.
    OUTPUT_CURRENT              = 1
    OUTPUT_MINIMUM_SUPPORTED    = 1

    # The evaluation report — bench.Result.save (v1.3.0). The v1.2.0 report
    # carried no version; this one starts at 2. Written, never read back by
    # emendo, so it has no minimum and no SchemaKeys entry: studio never sees
    # a report.
    REPORT_CURRENT              = 2

    # §4.5 — the file key and the dataclass field are both `schema_version`.
    # The name matches in both places so a serializer never translates it, and
    # a grep for the key finds every site that touches it.
    FIELD_NAME                  = "schema_version"


class SchemaKeys:                       # namespace, no instantiation
    """
    Stable identifiers for the three file types.

    Used as dict keys by Capabilities.schema_versions() (§4.10), which studio
    reads to check compatibility BEFORE attempting to parse a file — so these
    strings are part of the studio/library contract and are as version-relevant
    as the numbers themselves. Renaming one is a breaking change to that
    contract even though no file format moved.
    """
    SCENARIO                    = "scenario"
    PROFILE                     = "profile"
    OUTPUT                      = "output"