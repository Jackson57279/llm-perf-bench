"""Tests for the backends module."""

import pytest

from llm_perf_bench.backends import BackendConfig, BaseBackend, MockBackend
from llm_perf_bench.backends.base import BaseBackend as ABCBaseBackend


class TestBackendConfig:
    """Tests for BackendConfig."""

    def test_default_config(self):
        """Test default configuration."""
        config = BackendConfig()
        assert config.model_name == "facebook/opt-125m"
        assert config.device == "auto"
        assert config.torch_dtype == "float32"
        assert config.device_map is None
        assert config.trust_remote_code is False
        assert config.use_cache is True

    def test_custom_config(self):
        """Test custom configuration."""
        config = BackendConfig(
            model_name="gpt2",
            device="cuda",
            torch_dtype="float16",
            device_map="auto",
            trust_remote_code=True,
        )
        assert config.model_name == "gpt2"
        assert config.device == "cuda"
        assert config.torch_dtype == "float16"
        assert config.device_map == "auto"
        assert config.trust_remote_code is True


class TestBaseBackend:
    """Tests for BaseBackend ABC."""

    def test_cannot_instantiate_abstract(self):
        """Test that the ABC can't be instantiated directly."""
        with pytest.raises(TypeError):
            ABCBaseBackend(BackendConfig())  # type: ignore

    def test_concrete_must_implement_abstract(self):
        """Test that a subclass missing abstract methods can't be instantiated."""

        class IncompleteBackend(ABCBaseBackend):
            pass

        with pytest.raises(TypeError):
            IncompleteBackend(BackendConfig())  # type: ignore


class TestMockBackend:
    """Tests for MockBackend."""

    def test_init_default(self):
        """Test default initialization."""
        backend = MockBackend()
        assert backend.config.model_name == "mock-model"
        assert not backend.is_loaded

    def test_load_model(self):
        """Test model loading."""
        backend = MockBackend()
        backend.load_model()
        assert backend.is_loaded

    def test_load_model_with_config(self):
        """Test loading with custom config."""
        config = BackendConfig(model_name="test-model")
        backend = MockBackend(config=config)
        backend.load_model()
        assert backend.is_loaded
        assert backend.config.model_name == "test-model"

    def test_generate_before_load_raises(self):
        """Test that generate before load raises."""
        backend = MockBackend()
        with pytest.raises(RuntimeError, match="not loaded"):
            backend.generate("test prompt")

    def test_generate_basic(self):
        """Test basic generation."""
        backend = MockBackend()
        backend.load_model()
        result = backend.generate("Hello, world!", max_new_tokens=10)
        assert result["num_input_tokens"] > 0
        assert result["num_output_tokens"] == 10
        assert len(result["latencies"]) == 10
        assert result["text"] != ""
        assert result["time_to_first_token"] > 0
        assert result["total_time"] > 0

    def test_generate_large(self):
        """Test generation with more tokens."""
        backend = MockBackend(
            base_latency_per_token=0.001,
            latency_jitter=0.0001,
        )
        backend.load_model()
        result = backend.generate("Test " * 50, max_new_tokens=50)
        assert result["num_output_tokens"] == 50
        assert len(result["latencies"]) == 50

    def test_unload_model(self):
        """Test model unloading."""
        backend = MockBackend()
        backend.load_model()
        assert backend.is_loaded
        backend.unload_model()
        assert not backend.is_loaded

    def test_context_manager(self):
        """Test context manager usage."""
        with MockBackend() as backend:
            assert backend.is_loaded
            result = backend.generate("Test", max_new_tokens=5)
            assert result["num_output_tokens"] == 5
        assert not backend.is_loaded

    def test_get_info(self):
        """Test backend info."""
        backend = MockBackend()
        backend.load_model()
        info = backend.get_info()
        assert info["backend"] == "MockBackend"
        assert info["model"] == "mock-model"
        assert info["loaded"] is True
        assert "base_latency_per_token" in info

    def test_custom_latency_params(self):
        """Test custom latency parameters."""
        backend = MockBackend(
            base_latency_per_token=0.005,
            ttft_base=0.01,
        )
        backend.load_model()
        result = backend.generate("Test", max_new_tokens=20)
        assert result["time_to_first_token"] >= 0.008
        assert result["total_time"] > 0.1
