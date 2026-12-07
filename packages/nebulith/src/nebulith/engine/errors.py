from nebulith.data import DataError

__all__ = ["DataError", "EngineError", "UnsupportedFeatureError"]


class EngineError(RuntimeError):
    pass


class UnsupportedFeatureError(EngineError):
    pass
