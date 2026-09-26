"""
Bodiless responses (ruling: the server emits no HTML).

THE SERVER IS API ONLY, except for the Angular bundle it will ship. Every
response it makes itself is either the JSON error shape under /api/ (_errors)
or BARE: a status, an empty body, and a text/plain label. Flask, werkzeug and
Python's HTTP server all default to HTML pages for errors and to a text/html
label on empty responses [VERIFIED: probed]; every one of those defaults is
overridden to use what is defined here.

BARE_CONTENT_TYPE is written once (§5.3): the server layer's request handler
(_serve) reads it too.
"""

# Imports
from flask import Response

# Implementation
BARE_CONTENT_TYPE = "text/plain; charset=utf-8"


def bare(status: int, headers = ()) -> Response:
    """An empty response. `headers` carries protocol headers, e.g. Allow on 405."""
    response = Response(status = status, content_type = BARE_CONTENT_TYPE)
    for key, value in headers:
        response.headers[key] = value
    return response