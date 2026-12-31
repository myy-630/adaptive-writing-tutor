class DomainError(Exception):
    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class ProviderUnavailable(DomainError):
    def __init__(self) -> None:
        super().__init__("provider_unavailable", "Model provider is not configured", 503)


class StructuredOutputInvalid(DomainError):
    """Validation metadata contains schema paths and error types, never model text."""

    def __init__(self, validation_errors: list[dict[str, str]]) -> None:
        super().__init__("model_output_invalid", "Model output did not match schema", 502)
        self.validation_errors = validation_errors
