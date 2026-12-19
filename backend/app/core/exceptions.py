"""Application exceptions with safe public error messages."""


class AnalysisNotFoundError(LookupError):
    """Raised when an in-memory analysis report is unavailable."""


class AudioValidationError(ValueError):
    """Expected invalid-audio input with a safe, client-facing message."""

    def __init__(self, detail: str, status_code: int = 400):
        super().__init__(detail)
        self.status_code = status_code
