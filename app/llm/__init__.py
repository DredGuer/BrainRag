"""
LLM modules for Multi-RAG Obsidian
"""
from .ollama_client import OllamaClient, LLMResponse, GenerationConfig
from .prompts import PromptManager, PromptTemplate

__all__ = [
    "OllamaClient",
    "LLMResponse",
    "GenerationConfig",
    "PromptManager",
    "PromptTemplate",
]
