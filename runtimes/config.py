from dataclasses import dataclass, field


@dataclass
class RuntimeConfig:
    """Configuration for constructing an inference runtime."""

    runtime: str
    settings: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.runtime, str) or not self.runtime.strip():
            raise ValueError("runtime must be a non-empty string.")

        if not isinstance(self.settings, dict):
            raise TypeError("Runtime settings must be a dictionary.")

        if not all(isinstance(key, str) for key in self.settings):
            raise TypeError("Runtime setting keys must be strings.")
