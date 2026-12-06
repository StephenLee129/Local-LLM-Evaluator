import pytest

from model_management.descriptor import ModelDescriptor


def test_creates_descriptor_with_name():
    model = ModelDescriptor(name="qwen2.5-coder:1.5b")

    assert model.name == "qwen2.5-coder:1.5b"
    assert model.version is None
    assert model.metadata == {}


def test_creates_descriptor_with_all_fields():
    model = ModelDescriptor(
        name="qwen2.5-coder",
        version="1.5b",
        metadata={"parameter_count": "1.5B"},
    )

    assert model.name == "qwen2.5-coder"
    assert model.version == "1.5b"
    assert model.metadata["parameter_count"] == "1.5B"


@pytest.mark.parametrize("name", ["", " ", None, 123])
def test_rejects_invalid_name(name):
    with pytest.raises(ValueError, match="Model name"):
        ModelDescriptor(name=name)


@pytest.mark.parametrize("version", ["", " ", 123])
def test_rejects_invalid_version(version):
    with pytest.raises(ValueError, match="Model version"):
        ModelDescriptor(name="model-a", version=version)


def test_accepts_none_version():
    model = ModelDescriptor(name="model-a", version=None)

    assert model.version is None


def test_rejects_non_dictionary_metadata():
    with pytest.raises(TypeError, match="metadata"):
        ModelDescriptor(name="model-a", metadata="invalid")


def test_metadata_defaults_are_independent():
    first = ModelDescriptor(name="model-a")
    second = ModelDescriptor(name="model-b")

    first.metadata["key"] = "value"

    assert second.metadata == {}
