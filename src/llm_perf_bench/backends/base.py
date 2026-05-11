"""Abstract base class for LLM inference backends."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class BackendConfig:
    """Configuration for a backend.

    Attributes:
        model_name: HuggingFace model ID or path.
        device: Device to run on ('auto', 'cpu', 'cuda', 'mps').
        torch_dtype: Torch dtype ('float16', 'bfloat16', 'float32').
        device_map: Device map strategy ('auto', 'sequential', etc.).
        max_memory: Dict of device -> max memory.
        trust_remote_code: Whether to trust remote code.
        use_cache: Whether to use KV cache.
        extra_kwargs: Additional backend-specific kwargs.
    """

    model_name: str = "facebook/opt-125m"
    device: str = "auto"
    torch_dtype: str = "float32"
    device_map: Optional[str] = None
    max_memory: Optional[Dict[str, str]] = None
    trust_remote_code: bool = False
    use_cache: bool = True
    extra_kwargs: Dict[str, Any] = field(default_factory=dict)


class BaseBackend(ABC):
    """Abstract base class for LLM inference backends.

    All backends must implement load_model, generate, and unload_model.
    """

    def __init__(self, config: BackendConfig) -> None:
        """Initialize the backend with a configuration.

        Args:
            config: BackendConfig with model and runtime settings.
        """
        self.config = config
        self._model = None
        self._tokenizer = None
        self._loaded = False
        logger.info(
            f"Initialized {self.__class__.__name__} with model={config.model_name}"
        )

    @abstractmethod
    def load_model(self) -> None:
        """Load the model and tokenizer into memory.

        Raises:
            RuntimeError: If the model fails to load.
        """
        ...

    @abstractmethod
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Run inference and generate text.

        Args:
            prompt: Input text prompt.
            max_new_tokens: Maximum number of tokens to generate.
            temperature: Sampling temperature (0 = greedy).
            **kwargs: Additional generation parameters.

        Returns:
            Dict with keys:
                - 'text': Generated text.
                - 'num_input_tokens': Number of input tokens.
                - 'num_output_tokens': Number of generated tokens.
                - 'latencies': List of per-step latencies (seconds).
                - 'time_to_first_token': Time to first output token (seconds).
        """
        ...

    @abstractmethod
    def unload_model(self) -> None:
        """Unload the model and free memory."""
        ...

    @property
    def is_loaded(self) -> bool:
        """Whether the model is currently loaded."""
        return self._loaded

    @property
    def model(self) -> Any:
        """Get the underlying model object."""
        return self._model

    @property
    def tokenizer(self) -> Any:
        """Get the underlying tokenizer object."""
        return self._tokenizer

    def __enter__(self):
        """Context manager entry: load model."""
        if not self._loaded:
            self.load_model()
        return self

    def __exit__(self, *args: Any) -> None:
        """Context manager exit: unload model."""
        self.unload_model()

    def get_info(self) -> Dict[str, Any]:
        """Get backend and model information.

        Returns:
            Dict with backend name, model name, device, etc.
        """
        return {
            "backend": self.__class__.__name__,
            "model": self.config.model_name,
            "device": self.config.device,
            "torch_dtype": self.config.torch_dtype,
            "loaded": self._loaded,
        }
