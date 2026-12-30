"""Errors raised by provider adapters and handled by the tracker."""


class ProviderError(Exception):
    """A failed provider call.

    `kind` is a short machine-readable label stored with the request record.
    `retryable` tells the tracker whether another attempt may succeed.
    """

    def __init__(
        self,
        kind: str,
        message: str,
        retryable: bool = False,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.retryable = retryable
        self.status_code = status_code
