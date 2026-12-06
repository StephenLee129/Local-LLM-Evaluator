import requests
import pytest

from unittest.mock import Mock, patch

from model_management.base import ModelManagementError
from model_management.descriptor import ModelDescriptor
from model_management.runtimes.ollama import OllamaModelManager


def test_load_sends_generate_request_with_configured_keep_alive():
    manager = OllamaModelManager(
        base_url="http://localhost:11434/",
        keep_alive="10m",
    )
    model = ModelDescriptor(name="qwen2.5-coder:7b")

    response = Mock()
    response.json.return_value = {
        "model": "qwen2.5-coder:7b",
        "done": True,
    }

    with patch(
        "model_management.runtimes.ollama.requests.post",
        return_value=response,
    ) as mock_post:
        manager.load(model)

    mock_post.assert_called_once_with(
        "http://localhost:11434/api/generate",
        json={
            "model": "qwen2.5-coder:7b",
            "prompt": "",
            "stream": False,
            "keep_alive": "10m",
        },
        timeout=(5, 600),
    )
    response.raise_for_status.assert_called_once()
    response.json.assert_called_once()


def test_unload_sends_generate_request_with_zero_keep_alive():
    manager = OllamaModelManager()
    model = ModelDescriptor(name="qwen2.5-coder:7b")

    response = Mock()
    response.json.return_value = {
        "model": "qwen2.5-coder:7b",
        "done": True,
    }

    with patch(
        "model_management.runtimes.ollama.requests.post",
        return_value=response,
    ) as mock_post:
        manager.unload(model)

    mock_post.assert_called_once_with(
        "http://127.0.0.1:11434/api/generate",
        json={
            "model": "qwen2.5-coder:7b",
            "prompt": "",
            "stream": False,
            "keep_alive": 0,
        },
        timeout=(5, 600),
    )
    response.raise_for_status.assert_called_once()
    response.json.assert_called_once()


def test_is_loaded_returns_true_when_model_is_loaded():
    manager = OllamaModelManager()
    model = ModelDescriptor(name="qwen2.5-coder:7b")

    response = Mock()
    response.json.return_value = {
        "models": [
            {"name": "qwen2.5-coder:7b"},
            {"name": "deepseek-coder:6.7b"},
        ]
    }

    with patch(
        "model_management.runtimes.ollama.requests.get",
        return_value=response,
    ) as mock_get:
        result = manager.is_loaded(model)

    assert result is True
    mock_get.assert_called_once_with(
        "http://127.0.0.1:11434/api/ps",
        timeout=(5, 600),
    )
    response.raise_for_status.assert_called_once()
    response.json.assert_called_once()


def test_is_loaded_returns_false_when_model_is_not_loaded():
    manager = OllamaModelManager()
    model = ModelDescriptor(name="qwen2.5-coder:7b")

    response = Mock()
    response.json.return_value = {
        "models": [
            {"name": "deepseek-coder:6.7b"},
        ]
    }

    with patch(
        "model_management.runtimes.ollama.requests.get",
        return_value=response,
    ):
        result = manager.is_loaded(model)

    assert result is False


def test_load_raises_lifecycle_error_when_ollama_returns_error():
    manager = OllamaModelManager()
    model = ModelDescriptor(name="qwen2.5-coder:7b")

    response = Mock()
    response.json.return_value = {
        "error": "model not found"
    }

    with patch(
        "model_management.runtimes.ollama.requests.post",
        return_value=response,
    ):
        with pytest.raises(ModelManagementError) as exc_info:
            manager.load(model)

    assert exc_info.value.category == "lifecycle"
    assert exc_info.value.original_type == "OllamaError"
    assert "model not found" in str(exc_info.value)


def test_load_raises_invalid_response_for_malformed_json():
    manager = OllamaModelManager()
    model = ModelDescriptor(name="qwen2.5-coder:7b")

    response = Mock()
    response.json.return_value = []

    with patch(
        "model_management.runtimes.ollama.requests.post",
        return_value=response,
    ):
        with pytest.raises(ModelManagementError) as exc_info:
            manager.load(model)

    assert exc_info.value.category == "invalid_response"
    assert exc_info.value.original_type == "ValueError"


def test_load_raises_timeout_error():
    manager = OllamaModelManager()
    model = ModelDescriptor(name="qwen2.5-coder:7b")

    with patch(
        "model_management.runtimes.ollama.requests.post",
        side_effect=requests.Timeout("request timed out"),
    ):
        with pytest.raises(ModelManagementError) as exc_info:
            manager.load(model)

    assert exc_info.value.category == "timeout"
    assert exc_info.value.original_type == "Timeout"


def test_is_loaded_raises_connection_error():
    manager = OllamaModelManager()
    model = ModelDescriptor(name="qwen2.5-coder:7b")

    with patch(
        "model_management.runtimes.ollama.requests.get",
        side_effect=requests.ConnectionError("connection refused"),
    ):
        with pytest.raises(ModelManagementError) as exc_info:
            manager.is_loaded(model)

    assert exc_info.value.category == "connection"
    assert exc_info.value.original_type == "ConnectionError"

