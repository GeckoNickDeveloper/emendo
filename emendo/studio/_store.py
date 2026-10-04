"""
The server's state: one open scenario and one open profile (ruling).

Each lives in a Slot, with the file it came from and whether it has changes not
yet saved. One lock guards both: werkzeug serves requests on threads, and an
edit, a save and a load must never interleave on the same document.

State is in memory only. When the server stops it is gone; the client finds
nothing open and loads from the workspace again.
"""

# Imports
import threading
from dataclasses import dataclass
from pathlib import Path

from ..profiles import ProfileSerializer
from ..scenarios import ScenarioSerializer
from ._files import Workspace

# Implementation
@dataclass
class Kind:
    """What differs between scenarios and profiles: serializer and folder."""

    name: str              # "scenario" | "profile", as used in the API paths
    folder: str            # subfolder of the workspace
    serializer: type


SCENARIO = Kind(name = "scenario", folder = "scenarios",
                serializer = ScenarioSerializer)
PROFILE = Kind(name = "profile", folder = "profiles",
               serializer = ProfileSerializer)


@dataclass
class Slot:
    """One open document. `path` is None until it has been loaded or saved."""

    kind: Kind
    document: object | None = None
    path: Path | None = None
    unsaved: bool = False


class Store:
    def __init__(self, workspace: Workspace):
        self.workspace = workspace
        self.lock = threading.Lock()
        self.slots = {kind.name: Slot(kind = kind) for kind in (SCENARIO, PROFILE)}