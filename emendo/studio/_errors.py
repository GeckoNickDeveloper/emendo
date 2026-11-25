"""
Error bodies (studio §4.8).

ONE SHAPE FOR EVERY ERROR: {"error": code, "message": text, "detail": ...}.
`error` is the machine-readable code bridge/ branches on; `message` is the
human sentence; `detail` is structured and per code (for a 422, the
{path, message} findings list).

THE REGISTRY IS THE ONLY PLACE a code, its status and its message are written
(§5.3). Call sites name a code through ErrorCode, never as a string literal.
The messages are provisional wording: improving one is an edit here and
nowhere else.

Statuses: 400 the request's structure is wrong; 403 the request would remove
the active document's own file; 404 no such document; 409 the request conflicts
with the server's state (unsaved work, an existing file, nothing active); 418 no
such endpoint; 422 emendo rejected the document; 500 a bug.
"""

# Imports
from flask import jsonify

# Implementation
class ErrorCode:
    """The wire codes. Their strings are part of the studio/server contract."""

    MALFORMED_REQUEST = "malformed_request"
    DOCUMENT_ACTIVE = "document_active"
    UNKNOWN_DOCUMENT = "unknown_document"
    NO_DOCUMENT = "no_document"
    UNSAVED_CHANGES = "unsaved_changes"
    FILE_EXISTS = "file_exists"
    UNKNOWN_ENDPOINT = "unknown_endpoint"
    INVALID_DOCUMENT = "invalid_document"
    INTERNAL_ERROR = "internal_error"


ERRORS: dict[str, tuple[int, str]] = {
    ErrorCode.MALFORMED_REQUEST: (400, "The request is malformed."),
    ErrorCode.DOCUMENT_ACTIVE:   (403, "That file belongs to the active "
                                       "document and cannot be deleted."),
    ErrorCode.UNKNOWN_DOCUMENT:  (404, "No document with that name in the "
                                       "workspace."),
    ErrorCode.NO_DOCUMENT:       (409, "No document is active."),
    ErrorCode.UNSAVED_CHANGES:   (409, "The active document has unsaved "
                                       "changes. "
                                       "Save it, or repeat with discard."),
    ErrorCode.FILE_EXISTS:       (409, "Another file already has this name. "
                                       "Rename the document, or repeat with "
                                       "overwrite."),
    ErrorCode.UNKNOWN_ENDPOINT:  (418, "I'm a teapot: there is no such endpoint "
                                       "under /api/."),
    ErrorCode.INVALID_DOCUMENT:  (422, "The document is invalid."),
    ErrorCode.INTERNAL_ERROR:    (500, "Internal server error."),
}


def error_response(code: str, detail = None):
    """(response, status) for `code`, in the one error shape."""
    status, message = ERRORS[code]
    return jsonify(error = code, message = message, detail = detail), status