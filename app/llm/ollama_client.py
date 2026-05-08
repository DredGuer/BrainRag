"""
Ollama Client for LLM interactions
Handles communication with local Ollama models
"""
import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
from concurrent.futures import ThreadPoolExecutor, as_completed

import httpx

from app.core.config import Settings, get_settings
from app.core.logging import get_logger


logger = get_logger("ollama_client")


@dataclass
class GenerationConfig:
    """Configuration for LLM generation"""
    model: str = "mistral"
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 2048
    stop: Optional[List[str]] = None
    stream: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        result = {
            "model": self.model,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }
        if self.stop:
            result["stop"] = self.stop
        if self.stream:
            result["stream"] = self.stream
        return result
    
    @classmethod
    def from_preset(cls, preset: str) -> "GenerationConfig":
        """Create config from preset"""
        presets = {
            "analysis": cls(model="mistral", temperature=0.3, top_p=0.9, max_tokens=1024),
            "synthesis": cls(model="mistral-nemo", temperature=0.8, top_p=0.9, max_tokens=4096),
            "contradiction": cls(model="mistral", temperature=0.2, top_p=0.9, max_tokens=1536),
            "fast": cls(model="mistral", temperature=0.7, top_p=0.9, max_tokens=512),
        }
        return presets.get(preset, cls())


@dataclass
class LLMResponse:
    """Response from LLM"""
    content: str
    model: str
    done: bool = True
    total_duration: Optional[int] = None
    load_duration: Optional[int] = None
    prompt_eval_count: Optional[int] = None
    eval_count: Optional[int] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "content": self.content,
            "model": self.model,
            "done": self.done,
            "total_duration": self.total_duration,
            "load_duration": self.load_duration,
            "prompt_eval_count": self.prompt_eval_count,
            "eval_count": self.eval_count,
        }


class OllamaClient:
    """
    Client for interacting with Ollama LLM API
    """
    
    def __init__(
        self,
        host: str = "http://localhost:11434",
        timeout: float = 120.0,
    ):
        self.host = host.rstrip("/")
        self.timeout = timeout
        self._client = httpx.Client(timeout=timeout)
        self._models_cache: Optional[Dict[str, Any]] = None
    
    def __del__(self):
        self._client.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self._client.close()
    
    def close(self):
        """Close the client"""
        self._client.close()
    
    def _get_endpoint(self, path: str) -> str:
        """Get full endpoint URL"""
        return f"{self.host}/{path}"
    
    def is_available(self) -> bool:
        """Check if Ollama server is available"""
        try:
            response = self._client.get(self._get_endpoint("api/tags"), timeout=5)
            return response.status_code == 200
        except Exception:
            return False
    
    def list_models(self) -> List[str]:
        """List available models"""
        try:
            response = self._client.get(self._get_endpoint("api/tags"))
            response.raise_for_status()
            data = response.json()
            return [model["name"] for model in data.get("models", [])]
        except Exception as e:
            logger.error("Failed to list models", error=str(e))
            return []
    
    def check_model(self, model_name: str) -> bool:
        """Check if a model is available"""
        models = self.list_models()
        return model_name in models
    
    def generate(
        self,
        prompt: str,
        model: Optional[str] = None,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        max_tokens: Optional[int] = None,
        stop: Optional[List[str]] = None,
        stream: bool = False,
    ) -> LLMResponse:
        """
        Generate a response from the LLM
        
        Args:
            prompt: The user prompt
            model: Model to use (default: mistral)
            system: System prompt
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            max_tokens: Maximum tokens to generate
            stop: Stop sequences
            stream: Whether to stream the response
        
        Returns:
            LLMResponse with generated content
        """
        settings = get_settings()
        
        # Use defaults from settings
        if model is None:
            model = settings.ollama.default_model
        if temperature is None:
            temperature = 0.7
        if top_p is None:
            top_p = 0.9
        if max_tokens is None:
            max_tokens = 2048
        
        payload = {
            "model": model,
            "prompt": prompt,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        
        if system:
            payload["system"] = system
        if stop:
            payload["stop"] = stop
        
        try:
            start_time = time.time()
            
            if stream:
                # Handle streaming
                response_text = ""
                with self._client.stream("POST", self._get_endpoint("api/generate"), json=payload) as response:
                    for line in response.iter_lines():
                        if line:
                            chunk = json.loads(line)
                            response_text += chunk.get("response", "")
                            if chunk.get("done", False):
                                break
                
                duration = int((time.time() - start_time) * 1000)
                return LLMResponse(
                    content=response_text,
                    model=model,
                    done=True,
                    total_duration=duration,
                )
            else:
                # Non-streaming
                response = self._client.post(
                    self._get_endpoint("api/generate"),
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()
                
                duration = int((time.time() - start_time) * 1000)
                
                return LLMResponse(
                    content=data.get("response", ""),
                    model=model,
                    done=data.get("done", True),
                    total_duration=data.get("total_duration") or duration,
                    load_duration=data.get("load_duration"),
                    prompt_eval_count=data.get("prompt_eval_count"),
                    eval_count=data.get("eval_count"),
                )
        except Exception as e:
            logger.error("LLM generation failed", error=str(e))
            raise
    
    def batch_generate(
        self,
        prompts: List[str],
        model: Optional[str] = None,
        **kwargs,
    ) -> List[LLMResponse]:
        """
        Generate responses for multiple prompts in parallel
        
        Args:
            prompts: List of prompts
            model: Model to use
            kwargs: Additional arguments for generate()
        
        Returns:
            List of LLMResponse
        """
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {
                executor.submit(self.generate, prompt, model, **kwargs): prompt
                for prompt in prompts
            }
            
            results = []
            for future in as_completed(futures):
                try:
                    results.append(future.result())
                except Exception as e:
                    logger.error("Batch generation failed for prompt", error=str(e))
                    results.append(LLMResponse(content="", model=model or ""))
        
        return results
    
    def generate_json(
        self,
        prompt: str,
        model: Optional[str] = None,
        schema: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Generate a JSON response from the LLM
        
        Args:
            prompt: The prompt
            model: Model to use
            schema: Optional JSON schema for structured output
            kwargs: Additional arguments for generate()
        
        Returns:
            Parsed JSON dictionary
        """
        # Add JSON instructions to prompt
        json_prompt = prompt
        if schema:
            json_prompt = f"{prompt}\n\nJSON Schema:\n{json.dumps(schema, indent=2)}"
        json_prompt = f"{json_prompt}\n\nReturn ONLY valid JSON, no other text."
        
        # Set stop to prevent multiple JSON blocks
        kwargs.setdefault("stop", ["\n\n"])
        
        response = self.generate(json_prompt, model=model, **kwargs)
        
        # Parse JSON
        try:
            # Try to extract JSON from response
            content = response.content.strip()
            
            # Remove markdown code blocks if present
            if content.startswith("```json"):
                content = content[6:]
            if content.startswith("```"):
                content = content[3:]
            if content.endswith("```"):
                content = content[:-3]
            
            # Parse JSON
            return json.loads(content)
        except json.JSONDecodeError as e:
            logger.error("Failed to parse JSON response", error=str(e), content=response.content)
            # Return empty dict or try to fix
            try:
                # Try to extract JSON from text
                import re
                json_match = re.search(r'\{.*\}', response.content, re.DOTALL)
                if json_match:
                    return json.loads(json_match.group())
            except:
                pass
            return {}
    
    def pull_model(self, model_name: str) -> bool:
        """
        Pull a model from Ollama registry
        
        Args:
            model_name: Name of the model to pull
        
        Returns:
            True if pull was successful
        """
        try:
            response = self._client.post(
                self._get_endpoint("api/pull"),
                json={"name": model_name},
            )
            return response.status_code == 200
        except Exception as e:
            logger.error("Failed to pull model", model=model_name, error=str(e))
            return False
    
    def create_model(
        self,
        name: str,
        path: str,
        modelfile: Optional[str] = None,
    ) -> bool:
        """
        Create a custom model
        
        Args:
            name: Model name
            path: Path to model files
            modelfile: Optional modelfile content
        
        Returns:
            True if creation was successful
        """
        payload = {"name": name, "path": path}
        if modelfile:
            payload["modelfile"] = modelfile
        
        try:
            response = self._client.post(
                self._get_endpoint("api/create"),
                json=payload,
            )
            return response.status_code == 200
        except Exception as e:
            logger.error("Failed to create model", name=name, error=str(e))
            return False
    
    def delete_model(self, model_name: str) -> bool:
        """
        Delete a model
        
        Args:
            model_name: Name of the model to delete
        
        Returns:
            True if deletion was successful
        """
        try:
            response = self._client.delete(
                self._get_endpoint(f"api/delete/{model_name}"),
            )
            return response.status_code == 200
        except Exception as e:
            logger.error("Failed to delete model", model=model_name, error=str(e))
            return False
    
    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        """
        Get information about a model
        
        Args:
            model_name: Name of the model
        
        Returns:
            Model information dictionary
        """
        try:
            response = self._client.post(
                self._get_endpoint("api/show"),
                json={"name": model_name},
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error("Failed to get model info", model=model_name, error=str(e))
            return {}
    
    def copy_model(self, source: str, destination: str) -> bool:
        """
        Copy a model to a new name
        
        Args:
            source: Source model name
            destination: Destination model name
        
        Returns:
            True if copy was successful
        """
        try:
            response = self._client.post(
                self._get_endpoint("api/copy"),
                json={"source": source, "destination": destination},
            )
            return response.status_code == 200
        except Exception as e:
            logger.error("Failed to copy model", source=source, destination=destination, error=str(e))
            return False


class OllamaEmbeddingClient:
    """
    Client for Ollama embedding models
    Note: Ollama doesn't natively support embeddings, but this provides a fallback
    """
    
    def __init__(self, host: str = "http://localhost:11434"):
        self.client = OllamaClient(host)
    
    def embed(self, text: str, model: str = "mistral") -> List[float]:
        """
        Generate embedding for text
        Note: This is a placeholder - Ollama doesn't have native embedding support
        """
        raise NotImplementedError("Ollama doesn't support embeddings natively. Use sentence-transformers instead.")


class MultiModelOllamaClient:
    """
    Client that manages multiple models for different tasks
    """
    
    def __init__(self):
        self.settings = get_settings()
        self.client = OllamaClient(
            host=self.settings.ollama.host,
            timeout=self.settings.ollama.timeout,
        )
        self.models = {
            "default": self.settings.ollama.default_model,
            "reflection": self.settings.ollama.reflection_model,
            "synthesis": self.settings.ollama.synthesis_model,
        }
    
    def generate(
        self,
        prompt: str,
        task: str = "default",
        **kwargs,
    ) -> LLMResponse:
        """
        Generate with the appropriate model for the task
        
        Args:
            prompt: The prompt
            task: Task type ('default', 'reflection', 'synthesis')
            kwargs: Additional arguments
        
        Returns:
            LLMResponse
        """
        model = self.models.get(task, self.models["default"])
        return self.client.generate(prompt, model=model, **kwargs)
    
    def generate_json(
        self,
        prompt: str,
        task: str = "default",
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Generate JSON with the appropriate model
        
        Args:
            prompt: The prompt
            task: Task type
            kwargs: Additional arguments
        
        Returns:
            Parsed JSON
        """
        model = self.models.get(task, self.models["default"])
        return self.client.generate_json(prompt, model=model, **kwargs)


def get_ollama_client() -> OllamaClient:
    """Get the global OllamaClient instance"""
    settings = get_settings()
    return OllamaClient(
        host=settings.ollama.host,
        timeout=settings.ollama.timeout,
    )


def get_multi_model_client() -> MultiModelOllamaClient:
    """Get a multi-model Ollama client"""
    return MultiModelOllamaClient()
