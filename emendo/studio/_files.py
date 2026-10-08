"""
The workspace: where scenarios and profiles live on disk.

    <workspace>/scenarios/<name>.json
    <workspace>/profiles/<name>.json

A DOCUMENT'S FILE NAME IS ITS `name` FIELD (ruling). There is no save-as:
renaming a document and saving writes a new file and leaves the old one.

NAMES ARE FILE-NAME-SAFE: letters, digits, `_` and `-`. That one pattern is what
keeps every path inside the workspace — no separator, no `..`, no dot at all —
so no path is ever joined from text that has not matched it. In v2 a name also
arrives in the URL (`/api/<kind>/files/<name>`), where the same pattern decides
it, as a 400 whose `path` is "name" (api v2 §3).

SUMMARIES ARE READ RAW, NOT THROUGH emendo (divergence D-b). Listing a folder
must not cost a full parse of every document, and a file emendo would reject
must still appear so it can be deleted: a file that will not parse yields an
entry whose fields are null rather than vanishing from the list.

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

SUMMARY_FIELDS = ("description", "version", "schema_version")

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

    def summaries(self, kind: str) -> list[dict]:
        """
        One entry per document: the file's stem plus the few fields a chooser
        shows (api v2 §4, divergence D-b).

        `name` is the FILE's stem, never the document's own `name` field: it is
        what every other endpoint addresses the file by, and the two can differ
        in a hand-edited file.
        """
        return [self._summary(self.path(kind, name)) for name in self.names(kind)]

    @classmethod
    def _summary(cls, path: Path) -> dict:
        """A summary of one file. Unreadable, non-JSON or non-object content
        leaves every field null; the entry itself is never dropped."""
        try:
            data = cls.read(path)
        except (OSError, ValueError):
            data = None
        if not isinstance(data, dict):
            data = {}
        return {"name": path.stem,
                **{key: data.get(key) for key in SUMMARY_FIELDS}}

    def path(self, kind: str, name: str) -> Path:
        """The file for `name`. Callers have already checked the name."""
        if not is_file_name_safe(name):
            raise ValueError(f"not a file-name-safe document name: {name!r}")
        return self.folder(kind) / f"{name}{SUFFIX}"

    @staticmethod
    def read(path: Path) -> dict:
        return json.loads(path.read_text(encoding = "utf-8"))

    @staticmethod
    def delete(path: Path) -> None:
        """Remove a document. The caller has already established that the file
        exists (404) and that no active document came from it (403)."""
        path.unlink()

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