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

All five statuses of studio §4.8's table are registered, because the table is
fixed by the spec; step 1 raises only UNKNOWN_ENDPOINT and INTERNAL_ERROR.
"""

# Imports
from flask import jsonify

# Implementation
class ErrorCode:
    """The wire codes. Their strings are part of the studio/server contract."""

    MALFORMED_REQUEST = "malformed_request"
    UNKNOWN_HANDLE = "unknown_handle"
    UNKNOWN_ENDPOINT = "unknown_endpoint"
    INVALID_DOCUMENT = "invalid_document"
    INTERNAL_ERROR = "internal_error"


ERRORS: dict[str, tuple[int, str]] = {
    ErrorCode.MALFORMED_REQUEST: (400, "The request is malformed."),
    ErrorCode.UNKNOWN_HANDLE:    (404, "Unknown generator handle."),
    ErrorCode.UNKNOWN_ENDPOINT:  (418, "I'm a teapot: there is no such endpoint "
                                       "under /api/."),
    ErrorCode.INVALID_DOCUMENT:  (422, "The document is invalid."),
    ErrorCode.INTERNAL_ERROR:    (500, "Internal server error."),
}


def error_response(code: str, detail = None):
    """(response, status) for `code`, in the one error shape."""
    status, message = ERRORS[code]
    return jsonify(error = code, message = message, detail = detail), status