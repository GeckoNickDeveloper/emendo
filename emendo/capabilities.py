# Implementation
class Capabilities:
    @staticmethod
    def selectors() -> dict[str, tuple[str, ...]]:
        pass
    @staticmethod
    def noise_kinds() -> dict[str, tuple[str, ...]]:   # kind -> required fields
        pass
    @staticmethod
    def estimators() -> tuple[str, ...]:
        pass
    @staticmethod
    def enumerations() -> dict[str, tuple[str, ...]]:
        pass
    @staticmethod
    def field_ranges() -> dict[str, tuple[float, float]]:
        pass
    @staticmethod
    def schema_versions() -> dict[str, int]:
        pass
    @staticmethod
    def library_versions() -> dict[str, str]:
        pass