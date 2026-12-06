import requests

from model_management.base import (
    ModelManagementError,
    ModelManager,
)
from model_management.descriptor import ModelDescriptor


class OllamaModelManager(ModelManager):
    """Model lifecycle manager for Ollama."""

    DEFAULT_BASE_URL = "http://127.0.0.1:11434"
    DEFAULT_KEEP_ALIVE = "5m"

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        keep_alive: str | int = DEFAULT_KEEP_ALIVE,
        timeout: tuple[int, int] = (5, 600),
    ):
        self.base_url = base_url.rstrip("/")
        self.keep_alive = keep_alive
        self.timeout = timeout

    def load(self, model: ModelDescriptor) -> None:
        """Load a model and wait for Ollama to finish loading it."""

        self._post_generate(
            model=model,
            keep_alive=self.keep_alive,
        )

    def unload(self, model: ModelDescriptor) -> None:
        """Unload a model and release its resources."""

        self._post_generate(
            model=model,
            keep_alive=0,
        )

    def is_loaded(self, model: ModelDescriptor) -> bool:
        """Check whether the model appears in Ollama's loaded models."""

        url = f"{self.base_url}/api/ps"

        try:
            response = requests.get(
                url,
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()

            if not isinstance(data, dict):
                raise ValueError("Ollama process response must be an object.")

            models = data.get("models")

            if not isinstance(models, list):
                raise ValueError(
                    "Ollama process response must contain a models list."
                )

            for loaded_model in models:
                if not isinstance(loaded_model, dict):
                    continue

                loaded_name = (
                    loaded_model.get("name")
                    or loaded_model.get("model")
                )

                if loaded_name == model.name:
                    return True

            return False

        except requests.Timeout as exc:
            self._raise_error("timeout", exc)

        except requests.ConnectionError as exc:
            self._raise_error("connection", exc)

        except requests.HTTPError as exc:
            self._raise_error("http", exc)

        except (ValueError, requests.exceptions.JSONDecodeError) as exc:
            self._raise_error("invalid_response", exc)

        except requests.RequestException as exc:
            self._raise_error("request", exc)

    def _post_generate(
        self,
        model: ModelDescriptor,
        keep_alive: str | int,
    ) -> None:
        """Send an Ollama generate request for model lifecycle management."""

        url = f"{self.base_url}/api/generate"

        payload = {
            "model": model.name,
            "prompt": "",
            "stream": False,
            "keep_alive": keep_alive,
        }

        try:
            response = requests.post(
                url,
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
            data = response.json()

            if not isinstance(data, dict):
                raise ValueError("Ollama response must be an object.")

            if "error" in data:
                raise ModelManagementError(
                    category="lifecycle",
                    message=data["error"],
                    original_type="OllamaError",
                )

        except requests.Timeout as exc:
            self._raise_error("timeout", exc)

        except requests.ConnectionError as exc:
            self._raise_error("connection", exc)

        except requests.HTTPError as exc:
            self._raise_error("http", exc)

        except (ValueError, requests.exceptions.JSONDecodeError) as exc:
            self._raise_error("invalid_response", exc)

        except requests.RequestException as exc:
            self._raise_error("request", exc)

    @staticmethod
    def _raise_error(category: str, exc: Exception) -> None:
        raise ModelManagementError(
            category=category,
            message=str(exc),
            original_type=type(exc).__name__,
        ) from exc
