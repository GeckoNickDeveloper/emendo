"""
The studio server (studio §3.4).

A FRONTEND, like cli/ (§2.1): it reaches into the library and nothing reaches
back except cli/_studio.py, the launcher. tests/test_import_graph.py enforces
both directions, and the boundary: studio never imports the device stage
(sensors.devices, sensors.noises, sensors._imu — studio §2.1, §7.5).

FLASK IS NEVER IMPORTED BY THIS FILE. The server ships as the optional `studio`
extra (studio §3.4), and cli/__main__.py imports every subcommand module at load
time. If this package imported Flask, every emendo command — `emendo truth` in
CI included — would fail on a machine without the extra. The functions below
are the package's surface; each imports its module only when called, so a
missing Flask surfaces as one ModuleNotFoundError inside `emendo studio`, where
the launcher turns it into a sentence. tests/test_imports_at_runtime.py asserts
this (ISOLATION).
"""

# Implementation
def create_app(*, workspace, dev: bool = False):
    """The WSGI application. See _app.create_app."""
    from ._app import create_app as _create_app
    return _create_app(workspace = workspace, dev = dev)


def bind(port: int):
    """Bind 127.0.0.1:port. See _serve.bind."""
    from ._serve import bind as _bind
    return _bind(port)


def serve(sock, *, workspace, launch: bool, dev: bool) -> int:
    """Serve on a bound socket until interrupted. See _serve.serve."""
    from ._serve import serve as _serve
    return _serve(sock, workspace = workspace, launch = launch, dev = dev)


# Export
__all__ = [
    # Functions
    'bind',
    'create_app',
    'serve',
]