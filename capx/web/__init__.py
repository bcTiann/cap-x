"""CaP-X interactive Web UI and evaluation dashboard."""

__all__ = ["create_app"]


def __getattr__(name):
    # Dashboard viewing only needs the standard library on the Mac.
    if name == "create_app":
        from capx.web.server import create_app

        return create_app
    raise AttributeError(name)
