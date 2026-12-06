import pytest

from runtimes.config import RuntimeConfig
from runtimes.factory import (
    RuntimeFactory,
    create_default_runtime_factory,
)
from runtimes.ollama import OllamaRuntime
from runtimes.openai_compatible import OpenAICompatibleRuntime
from runtimes.registry import RuntimeRegistry


def test_default_factory_registers_builtin_runtimes():
    factory = create_default_runtime_factory()

    assert factory.registry.registered_runtimes == (
        "ollama",
        "openai_compatible",
    )


def test_factory_creates_ollama_runtime():
    factory = create_default_runtime_factory()

    runtime = factory.create(
        RuntimeConfig(
            runtime="ollama",
            settings={
                "base_url": "http://localhost:11434",
            },
        )
    )

    assert isinstance(runtime, OllamaRuntime)
    assert runtime.base_url == "http://localhost:11434"


def test_factory_creates_openai_compatible_runtime():
    factory = create_default_runtime_factory()

    runtime = factory.create(
        RuntimeConfig(
            runtime="openai_compatible",
            settings={
                "base_url": "http://localhost:8888/v1",
            },
        )
    )

    assert isinstance(runtime, OpenAICompatibleRuntime)
    assert runtime.base_url == "http://localhost:8888/v1"


def test_factory_uses_api_key_environment_variable(monkeypatch):
    monkeypatch.setenv("TEST_API_KEY", "test-secret")

    factory = create_default_runtime_factory()

    runtime = factory.create(
        RuntimeConfig(
            runtime="openai_compatible",
            settings={
                "api_key_env": "TEST_API_KEY",
            },
        )
    )

    assert runtime.api_key == "test-secret"


def test_factory_rejects_unknown_runtime():
    factory = create_default_runtime_factory()

    with pytest.raises(ValueError, match="not registered"):
        factory.create(
            RuntimeConfig(runtime="unknown")
        )


def test_factory_rejects_invalid_runtime_configuration():
    factory = create_default_runtime_factory()

    with pytest.raises(TypeError, match="RuntimeConfig"):
        factory.create({"runtime": "ollama"})


def test_factory_rejects_constructor_returning_invalid_type():
    registry = RuntimeRegistry()
    registry.register("invalid", lambda: object())

    factory = RuntimeFactory(registry)

    with pytest.raises(TypeError, match="InferenceRuntime"):
        factory.create(RuntimeConfig(runtime="invalid"))


def test_registry_rejects_duplicate_registration():
    registry = RuntimeRegistry()

    registry.register("ollama", OllamaRuntime)

    with pytest.raises(ValueError, match="already registered"):
        registry.register("ollama", OllamaRuntime)


def test_registry_rejects_invalid_constructor():
    registry = RuntimeRegistry()

    with pytest.raises(TypeError, match="callable"):
        registry.register("invalid", None)


def test_runtime_config_rejects_empty_runtime():
    with pytest.raises(ValueError, match="non-empty"):
        RuntimeConfig(runtime=" ")


def test_runtime_config_rejects_non_dictionary_settings():
    with pytest.raises(TypeError, match="dictionary"):
        RuntimeConfig(runtime="ollama", settings=[])


def test_runtime_config_rejects_non_string_setting_keys():
    with pytest.raises(TypeError, match="keys must be strings"):
        RuntimeConfig(runtime="ollama", settings={1: "value"})


def test_factory_propagates_invalid_runtime_settings():
    factory = create_default_runtime_factory()

    with pytest.raises(ValueError, match="either api_key or api_key_env"):
        factory.create(
            RuntimeConfig(
                runtime="openai_compatible",
                settings={
                    "api_key": "secret",
                    "api_key_env": "TEST_API_KEY",
                },
            )
        )
