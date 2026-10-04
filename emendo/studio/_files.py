"""
The workspace: where scenarios and profiles live on disk.

    <workspace>/scenarios/<name>.json
    <workspace>/profiles/<name>.json

A DOCUMENT'S FILE NAME IS ITS `name` FIELD (ruling). There is no save-as:
renaming a document and saving writes a new file and leaves the old one.

NAMES ARE FILE-NAME-SAFE: letters, digits, `_` and `-`. That one pattern is what
keeps every path inside the workspace — no separator, no `..`, no dot at all —
so no path is ever joined from text that has not matched it.

emendo's serializers do the reading and writing of the documents themselves;
this module only moves bytes and names files.
"""

# Imports
import json
import os
import re
import tempfile
from pathlib import Path

# Implementation
NAME_PATTERN = r"^[A-Za-z0-9_-]+$"
SUFFIX = ".json"

_NAME = re.compile(NAME_PATTERN)


def is_file_name_safe(name: str) -> bool:
    return _NAME.fullmatch(name) is not None


class Workspace:
    """One root directory with one subfolder per document kind."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def folder(self, kind: str) -> Path:
        return self.root / kind

    def names(self, kind: str) -> list[str]:
        """Document names in a subfolder, sorted. A missing folder is empty."""
        folder = self.folder(kind)
        if not folder.is_dir():
            return []
        return sorted(path.stem for path in folder.glob(f"*{SUFFIX}")
                      if path.is_file() and is_file_name_safe(path.stem))

    def path(self, kind: str, name: str) -> Path:
        """The file for `name`. Callers have already checked the name."""
        if not is_file_name_safe(name):
            raise ValueError(f"not a file-name-safe document name: {name!r}")
        return self.folder(kind) / f"{name}{SUFFIX}"

    @staticmethod
    def read(path: Path) -> dict:
        return json.loads(path.read_text(encoding = "utf-8"))

    @staticmethod
    def write(path: Path, document: dict) -> None:
        """
        Write through a temporary file and rename it into place, so a failure
        halfway (disk full, a crash) never leaves a truncated document where a
        good one was. The folder is created on first save.
        """
        path.parent.mkdir(parents = True, exist_ok = True)
        handle, temporary = tempfile.mkstemp(dir = path.parent, suffix = ".tmp")
        try:
            with os.fdopen(handle, "w", encoding = "utf-8") as stream:
                json.dump(document, stream, indent = 2)
                stream.write("\n")
            os.replace(temporary, path)
        except BaseException:
            Path(temporary).unlink(missing_ok = True)
            raise