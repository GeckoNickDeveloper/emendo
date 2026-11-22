"""
The server's state: one ACTIVE scenario and one ACTIVE profile (api v2 §2).

Each lives in a Slot, with the file it came from and whether it has changes not
yet saved. One lock guards both: werkzeug serves requests on threads, and an
edit, a save and a load must never interleave on the same document.

Nothing is active at start. State is in memory only: when the server stops it is
gone, and the client finds nothing active and loads from the workspace again.

UNSAVED (api v2 §2): load -> false, new -> true, any edit -> true, save ->
false. v2's fifth rule — deleting the active document's file -> true — does not
apply here: that delete is refused instead (divergence D-a), so an active
document's file always exists while it is active.

THE KIND IS THE REGISTRY (§5.3). What differs between scenarios and profiles —
its name in a URL, its folder, its serializer — is written once, here, and the
v2 endpoints are generated from it rather than spelled out twice. The folder
name is also the key the list endpoint answers under (`scenarios`, `profiles`),
one value with two uses rather than two values to keep in step.
"""

# Imports
import threading
from dataclasses import dataclass
from pathlib import Path

from ..profiles import ProfileSerializer
from ..scenarios import ScenarioSerializer
from ._files import Workspace

# Implementation
@dataclass(frozen = True)
class Kind:
    """What differs between scenarios and profiles: serializer and folder."""

    name: str              # "scenario" | "profile", as used in the API paths
    folder: str            # subfolder of the workspace, and the list key
    serializer: type


SCENARIO = Kind(name = "scenario", folder = "scenarios",
                serializer = ScenarioSerializer)
PROFILE = Kind(name = "profile", folder = "profiles",
               serializer = ProfileSerializer)

KINDS = (SCENARIO, PROFILE)


@dataclass
class Slot:
    """One active document. `path` is None until it has been loaded or saved."""

    kind: Kind
    document: object | None = None
    path: Path | None = None
    unsaved: bool = False

    @property
    def is_active(self) -> bool:
        return self.document is not None

    @property
    def file(self) -> str | None:
        """The name of the file the document was loaded from or last saved to,
        as `files/<name>` takes it; None after `new` until the first save.
        Not `document.name`: that follows a rename, the file does not."""
        return None if self.path is None else self.path.stem

    def activate(self, document, path: Path | None, unsaved: bool) -> None:
        """Make `document` the active working copy. The one place the three
        fields move together, so they can never disagree."""
        self.document = document
        self.path = path
        self.unsaved = unsaved

    def replace(self, document) -> None:
        """An edit: the working copy changes, its file does not."""
        self.document = document
        self.unsaved = True

    def owns(self, path: Path) -> bool:
        """Whether the active document came from (or was last saved to) `path`.
        False when nothing is active, and when it has never been saved."""
        return self.path is not None and self.path == path


class Store:
    def __init__(self, workspace: Workspace):
        self.workspace = workspace
        self.lock = threading.Lock()
        self.slots = {kind.name: Slot(kind = kind) for kind in KINDS}

    def slot(self, kind: Kind) -> Slot:
        return self.slots[kind.name]

    def owner(self, path: Path) -> Slot | None:
        """The slot whose active document owns `path`, if any. What the delete
        endpoint asks before removing a file (403, divergence D-a)."""
        for slot in self.slots.values():
            if slot.owns(path):
                return slot
        return None