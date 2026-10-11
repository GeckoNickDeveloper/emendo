"""
`emendo studio --dev`: CORS for the Angular dev server (studio §3.5).

LOOPBACK ORIGINS ONLY, ANY PORT: http://localhost:* and http://127.0.0.1:*.
Never `*`, which would let any page the author visits read the API. The pattern
is anchored at both ends, so http://localhost.evil.com and
http://127.0.0.1.nip.io do not match [VERIFIED: probed].

HAND-ROLLED, NOT flask-cors (ruling). flask-cors answers preflights through
Flask's automatic OPTIONS, which _app switches off so a wrong method stays 418;
with it off, flask-cors's preflight gets 418, and a browser rejects a non-2xx
preflight [VERIFIED: probed; VERIFY: Fetch Standard, CORS-preflight fetch].

NOT INSTALLED WITHOUT --dev. Production is same-origin (studio §3.5) and sends
no CORS header at all.

HEADERS GO ON ERROR RESPONSES TOO. after_request runs for a 418 or a 500 as for
a 200 [VERIFIED: probed], so the dev client sees studio's structured error
instead of an opaque network failure.

No credentials header: the API has no cookies or auth to share.
"""

# Imports
import re

from flask import Flask, Response, request
from ._bare import bare

# Implementation
LOOPBACK_ORIGIN = re.compile(r"^http://(localhost|127\.0\.0\.1)(:\d{1,5})?$")
ALLOWED_METHODS = "GET, POST, PUT, DELETE"
ALLOWED_HEADERS = "Content-Type"


def install(app: Flask, *, prefix: str) -> None:
    """Register the preflight answer and the response headers under `prefix`."""

    def allowed() -> bool:
        return (request.path.startswith(prefix)
                and LOOPBACK_ORIGIN.match(request.headers.get("Origin", ""))
                is not None)

    def preflight():
        # A preflight is OPTIONS carrying Access-Control-Request-Method. A bare
        # OPTIONS is not one, and falls through to the wrong-method 418.
        if (request.method == "OPTIONS"
                and "Access-Control-Request-Method" in request.headers
                and allowed()):
            return bare(204)
        return None

    def headers(response: Response) -> Response:
        if request.path.startswith(prefix):
            response.vary.add("Origin")
        if allowed():
            response.headers["Access-Control-Allow-Origin"] = request.headers["Origin"]
            response.headers["Access-Control-Allow-Methods"] = ALLOWED_METHODS
            response.headers["Access-Control-Allow-Headers"] = ALLOWED_HEADERS
        return response

    app.before_request(preflight)
    app.after_request(headers)