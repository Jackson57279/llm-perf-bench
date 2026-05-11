"""Mock backend for testing and simulation without real models."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

import numpy as np

from llm_perf_bench.backends.base import BackendConfig, BaseBackend

logger = logging.getLogger(__name__)


class MockBackend(BaseBackend):
    """Backend that simulates LLM inference for testing purposes.

    Uses synthetic delays based on token counts and configurable latency
    profiles. Does not require any real model or GPU.
    """

    def __init__(
        self,
        config: Optional[BackendConfig] = None,
        base_latency_per_token: float = 0.01,
        latency_jitter: float = 0.005,
        ttft_base: float = 0.05,
        memory_per_token: int = 1024,
    ) -> None:
        """Initialize the mock backend.

        Args:
            config: BackendConfig (model_name is still used for info).
            base_latency_per_token: Base time per generated token (seconds).
            latency_jitter: Random jitter to add to each token (seconds).
            ttft_base: Base time-to-first-token (seconds).
            memory_per_token: Simulated memory per token (bytes).
        """
        super().__init__(config or BackendConfig(model_name="mock-model"))
        self._base_latency_per_token = base_latency_per_token
        self._latency_jitter = latency_jitter
        self._ttft_base = ttft_base
        self._memory_per_token = memory_per_token
        self._loaded = False

    def load_model(self) -> None:
        """Simulate loading a model with a small delay."""
        logger.info(
            f"Mock loading model: {self.config.model_name} "
            f"(simulated)"
        )
        time.sleep(0.1)  # Simulate load time
        self._loaded = True
        logger.info("Mock model loaded")

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Simulate text generation with realistic timing.

        Args:
            prompt: Input text (used to estimate input tokens).
            max_new_tokens: Number of tokens to simulate generating.
            temperature: Ignored in mock backend.
            **kwargs: Ignored.

        Returns:
            Dict with simulated generation results.
        """
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Estimate input tokens (rough: ~4 chars per token)
        num_input_tokens = max(1, len(prompt) // 4)

        rng = np.random.default_rng()

        # Simulate time-to-first-token
        ttft = self._ttft_base * (1 + 0.1 * rng.random())
        time.sleep(ttft)

        # Simulate per-token generation with jitter
        latencies: List[float] = []
        for _ in range(max_new_tokens):
            step_time = self._base_latency_per_token * (
                1 + self._latency_jitter * rng.random()
            )
            latencies.append(step_time)
            time.sleep(step_time)

        # Generate mock text
        words = [
            "lorem", "ipsum", "dolor", "sit", "amet", "consectetur",
            "adipiscing", "elit", "sed", "do", "eiusmod", "tempor",
            "incididunt", "ut", "labore", "et", "dolore", "magna",
            "aliqua", "ut", "enim", "ad", "minim", "veniam",
        ]
        generated_words = []
        for i in range(max_new_tokens):
            generated_words.append(words[i % len(words)])
        generated_text = " ".join(generated_words)

        total_gen_time = sum(latencies)
        total_time = ttft + total_gen_time

        return {
            "text": generated_text,
            "num_input_tokens": num_input_tokens,
            "num_output_tokens": max_new_tokens,
            "latencies": latencies,
            "time_to_first_token": ttft,
            "total_time": total_time,
            "generation_time": total_gen_time,
        }

    def unload_model(self) -> None:
        """Simulate unloading the model."""
        logger.info("Mock unloading model")
        self._loaded = False

    def get_info(self) -> Dict[str, Any]:
        """Get mock backend info."""
        info = super().get_info()
        info["base_latency_per_token"] = self._base_latency_per_token
        info["latency_jitter"] = self._latency_jitter
        return info
