class NotFoundError(LookupError):
    def __init__(self, kind: str, key: str) -> None:
        super().__init__(key)
        self.kind = kind
        self.key = key

    def __str__(self) -> str:
        return f"unknown {self.kind} {self.key}"


class ConflictError(ValueError):
    pass


class TooManyAttemptsError(RuntimeError):
    pass
