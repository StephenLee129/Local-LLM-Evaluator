from collections.abc import Callable

from runtimes.base import InferenceRuntime


RuntimeConstructor = Callable[..., InferenceRuntime]


class RuntimeRegistry:
    """Registry mapping runtime identifiers to runtime constructors."""

    def __init__(self) -> None:
        self._constructors: dict[str, RuntimeConstructor] = {}

    def register(
        self,
        name: str,
        constructor: RuntimeConstructor,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Runtime name must be a non-empty string.")

        if not callable(constructor):
            raise TypeError("Runtime constructor must be callable.")

        if name in self._constructors:
            raise ValueError(f"Runtime '{name}' is already registered.")

        self._constructors[name] = constructor

    def get(self, name: str) -> RuntimeConstructor:
        try:
            return self._constructors[name]
        except KeyError:
            raise ValueError(
                f"Runtime '{name}' is not registered."
            ) from None

    @property
    def registered_runtimes(self) -> tuple[str, ...]:
        return tuple(self._constructors.keys())
