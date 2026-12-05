"""Service-layer exceptions. Routes translate them into HTTPException."""


class ServiceError(Exception):
    """Base class; carries the HTTP status the route should answer with."""

    status_code = 500

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class InvalidRequestError(ServiceError):
    """The request is well-formed JSON but cannot be honoured as asked."""

    status_code = 422


class ServiceUnavailableError(ServiceError):
    """A required component is not initialised or failed to initialise."""

    status_code = 503


class UpstreamError(ServiceError):
    """An external dependency (the decomposition LLM) failed."""

    status_code = 502


class NotFoundError(ServiceError):
    """The requested document does not exist."""

    status_code = 404


class UnsupportedMediaTypeError(ServiceError):
    """The upload is not a PDF."""

    status_code = 415


class PayloadTooLargeError(ServiceError):
    """The upload exceeds the configured size limit."""

    status_code = 413


class IndexingError(ServiceError):
    """The indexing pipeline failed. The message is safe to show to clients."""

    status_code = 500
