"""Errors a client can cause or must handle. The API layer maps each one to a status code."""


class ForkserveError(Exception):
    """Base class for expected failures. Anything else is a bug."""


class InvalidRequestError(ForkserveError):
    """The request can never succeed as written (HTTP 400)."""


class SessionNotFoundError(ForkserveError):
    """No live session has this id (HTTP 404)."""


class SessionBusyError(ForkserveError):
    """The session is generating, so this operation must wait (HTTP 409)."""


class CapacityError(ForkserveError):
    """KV memory is too full to accept more work now (HTTP 503)."""
