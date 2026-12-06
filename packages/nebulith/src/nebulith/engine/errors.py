class EngineError(RuntimeError):
    pass


class DataError(EngineError):
    pass


class UnsupportedFeatureError(EngineError):
    pass
