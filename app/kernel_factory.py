"""Kernel factory using Ollama."""

from __future__ import annotations

from semantic_kernel import Kernel
from semantic_kernel.connectors.ai.ollama import OllamaChatCompletion


def create_kernel(host: str, model: str) -> Kernel:
    kernel = Kernel()
    kernel.add_service(
        OllamaChatCompletion(
            ai_model_id=model,
            host=host,
            service_id="default",
        )
    )
    return kernel
