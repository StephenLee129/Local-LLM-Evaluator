import pytest

from evaluation.runner import EvaluationRunner


def test_removes_python_code_fences(runner):
    generated_code = """```python
def add(a, b):
    return a + b
```"""

    result = runner._clean_generated_code(generated_code)

    assert result == "def add(a, b):\n    return a + b"


def test_preserves_plain_python_code(runner):
    generated_code = "def add(a, b):\n    return a + b"

    result = runner._clean_generated_code(generated_code)

    assert result == generated_code


def test_extract_python_code_selects_matching_block():
    generated_response = (
        "Here is the implementation.\n\n"
        "```python\n"
        "def add(a, b):\n"
        "    return a + b\n"
        "```\n\n"
        "Here are some examples.\n\n"
        "```python\n"
        "print(add(1, 2))\n"
        "```\n"
    )

    generated_code = EvaluationRunner._extract_python_code(
        generated_response,
        entry_point="add",
    )

    assert generated_code == (
        "def add(a, b):\n"
        "    return a + b"
    )


def test_extract_python_code_rejects_missing_entry_point():
    generated_response = (
        "```python\n"
        "def subtract(a, b):\n"
        "    return a - b\n"
        "```\n"
    )

    with pytest.raises(ValueError) as exc_info:
        EvaluationRunner._extract_python_code(
            generated_response,
            entry_point="add",
        )

    assert str(exc_info.value) == (
        "No Python code block defining the expected entry point "
        "'add' was found."
    )


def test_extract_python_code_rejects_ambiguous_matching_blocks():
    generated_response = (
        "```python\n"
        "def add(a, b):\n"
        "    return a + b\n"
        "```\n"
        "```python\n"
        "def add(a, b):\n"
        "    return sum([a, b])\n"
        "```\n"
    )

    with pytest.raises(ValueError) as exc_info:
        EvaluationRunner._extract_python_code(
            generated_response,
            entry_point="add",
        )

    assert str(exc_info.value) == (
        "Found 2 Python code blocks defining the expected entry point "
        "'add'; expected exactly one."
    )


def test_extract_python_code_rejects_empty_code_block():
    generated_response = (
        "Here is the implementation.\n\n"
        "```python\n"
        "```\n"
    )

    with pytest.raises(ValueError) as exc_info:
        EvaluationRunner._extract_python_code(
            generated_response,
            entry_point="add",
        )

    assert str(exc_info.value) == (
        "No Python code block defining the expected entry point "
        "'add' was found."
    )


def test_extracts_python_code_without_closing_fence():
    response = """```python
class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity

Explanation:
Uses a cache to track entries.
"""

    result = EvaluationRunner._extract_python_code(
        response,
        "LRUCache",
    )

    assert "class LRUCache:" in result
    assert "Explanation:" not in result
