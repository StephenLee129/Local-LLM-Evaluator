from dataclasses import dataclass, field


@dataclass
class ModelDescriptor:
    """Provider-independent identity and metadata for a model."""

    name: str
    version: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Model name must be a nonempty string.")

        if self.version is not None and (
            not isinstance(self.version, str) or not self.version.strip()
        ):
            raise ValueError("Model version must be a nonempty string or None.")

        if not isinstance(self.metadata, dict):
            raise TypeError("Model metadata must be a dictionary.")
