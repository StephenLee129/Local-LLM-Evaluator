import pytest

from model_management.base import ModelManager
from model_management.descriptor import ModelDescriptor


def test_model_manager_is_abstract():
    with pytest.raises(TypeError):
        ModelManager()


def test_concrete_manager_implements_interface():
    class TestModelManager(ModelManager):
        def load(self, model: ModelDescriptor) -> None:
            pass

        def unload(self, model: ModelDescriptor) -> None:
            pass

        def is_loaded(self, model: ModelDescriptor) -> bool:
            return True

    manager = TestModelManager()
    model = ModelDescriptor(name="model-a")

    assert manager.is_loaded(model) is True


def test_manager_requires_load_implementation():
    class IncompleteManager(ModelManager):
        def unload(self, model: ModelDescriptor) -> None:
            pass

        def is_loaded(self, model: ModelDescriptor) -> bool:
            return False

    with pytest.raises(TypeError):
        IncompleteManager()


def test_manager_requires_unload_implementation():
    class IncompleteManager(ModelManager):
        def load(self, model: ModelDescriptor) -> None:
            pass

        def is_loaded(self, model: ModelDescriptor) -> bool:
            return False

    with pytest.raises(TypeError):
        IncompleteManager()


def test_manager_requires_is_loaded_implementation():
    class IncompleteManager(ModelManager):
        def load(self, model: ModelDescriptor) -> None:
            pass

        def unload(self, model: ModelDescriptor) -> None:
            pass

    with pytest.raises(TypeError):
        IncompleteManager()
