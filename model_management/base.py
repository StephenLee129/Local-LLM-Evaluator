from abc import ABC, abstractmethod

from model_management.descriptor import ModelDescriptor


class ModelManager(ABC):
    """Common interface for model lifecycle management."""

    @abstractmethod
    def load(self, model: ModelDescriptor) -> None:
        """Load a model so it is available for inference."""
        pass

    @abstractmethod
    def unload(self, model: ModelDescriptor) -> None:
        """Unload a model and release its resources."""
        pass

    @abstractmethod
    def is_loaded(self, model: ModelDescriptor) -> bool:
        """Check whether a model is currently loaded."""
        pass


class ModelManagementError(Exception):
    """Represents an error encountered during model lifecycle management."""

    def __init__(
        self,
        category: str,
        message: str,
        original_type: str,
    ):
        super().__init__(message)
        self.category = category
        self.original_type = original_type
