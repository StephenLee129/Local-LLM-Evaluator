from runtimes.base import InferenceRuntime
from runtimes.config import RuntimeConfig
from runtimes.ollama import OllamaRuntime
from runtimes.openai_compatible import OpenAICompatibleRuntime
from runtimes.registry import RuntimeRegistry


class RuntimeFactory:
    """Construct inference runtimes from runtime configurations."""

    def __init__(self, registry: RuntimeRegistry):
        self.registry = registry

    def create(self, config: RuntimeConfig) -> InferenceRuntime:
        if not isinstance(config, RuntimeConfig):
            raise TypeError("config must be a RuntimeConfig instance.")

        constructor = self.registry.get(config.runtime)
        runtime = constructor(**config.settings)

        if not isinstance(runtime, InferenceRuntime):
            raise TypeError(
                f"Constructor for runtime '{config.runtime}' "
                "did not return an InferenceRuntime."
            )

        return runtime


def create_default_runtime_factory() -> RuntimeFactory:
    """Create a factory with the built-in inference runtimes registered."""

    registry = RuntimeRegistry()
    registry.register("ollama", OllamaRuntime)
    registry.register("openai_compatible", OpenAICompatibleRuntime)

    return RuntimeFactory(registry)
