"""
Ollama-based Embedder for Multi-RAG Obsidian

Utilise les modèles d'embedding locaux via Ollama au lieu de sentence-transformers.
Avantages :
- Pas de problèmes de cache de fichiers
- Intégration directe avec l'infrastructure Ollama existante
- Modèles déjà installés localement (nomic-embed-text, etc.)
"""

import numpy as np
from typing import List, Optional
from pathlib import Path

import httpx

from app.llm.ollama_client import OllamaClient
from app.core.logging import get_logger

logger = get_logger(__name__)


class OllamaEmbedder:
    """
    Embedder utilisant Ollama pour générer des embeddings.
    
    Supporte les modèles : nomic-embed-text, nomic-embed-text-v2-moe, etc.
    """
    
    def __init__(
        self,
        model: str = "nomic-embed-text-v2-moe:latest",
        host: str = "http://localhost:11434",
    ):
        """
        Initialize the Ollama embedder.
        
        Args:
            model: Nom du modèle Ollama pour les embeddings
            host: URL du serveur Ollama
        """
        self.client = OllamaClient(host=host)
        self.model = model
        self._vector_size: Optional[int] = None
    
    @property
    def vector_size(self) -> int:
        """Retourne la taille des vectors pour ce modèle."""
        if self._vector_size is None:
            # Taille connue des modèles nomic
            model_sizes = {
                "nomic-embed-text": 768,
                "nomic-embed-text:latest": 768,
                "nomic-embed-text-v2-moe": 1024,
                "nomic-embed-text-v2-moe:latest": 1024,
            }
            # Default to 768 for Ollama models (most are 768)
            self._vector_size = model_sizes.get(self.model, 768)
        return self._vector_size
    
    def embed(self, text: str) -> np.ndarray:
        """
        Génère un embedding pour un texte.
        
        Args:
            text: Texte à embedder
            
        Returns:
            Vecteur numpy
        """
        # Tronquer le texte si trop long (limite des modèles nomic)
        # nomic-embed-text-v2-moe supporte jusqu'à 8192 tokens
        if text and len(text) > 8000:
            text = text[:8000]
        
        try:
            response = self.client._client.post(
                self.client._get_endpoint("api/embeddings"),
                json={
                    "model": self.model,
                    "prompt": text
                },
                timeout=120
            )
            response.raise_for_status()
            data = response.json()
            
            if "embedding" in data:
                return np.array(data["embedding"], dtype=np.float32)
            elif "response" in data and isinstance(data["response"], list):
                # Format alternatif
                return np.array(data["response"], dtype=np.float32)
            else:
                logger.error("Format de réponse inattendu", response=data)
                raise ValueError(f"Format de réponse inattendu : {data}")
                
        except httpx.HTTPStatusError as e:
            logger.error("Erreur HTTP Ollama", status=e.response.status_code, model=self.model)
            raise
        except Exception as e:
            logger.error("Erreur embedding Ollama", error=str(e), model=self.model)
            raise
    
    def embed_batch(self, texts: List[str]) -> List[np.ndarray]:
        """
        Génère des embeddings pour une liste de textes.
        
        Args:
            texts: Liste de textes à embedder
            
        Returns:
            Liste de vecteurs numpy
        """
        # Ollama API ne supporte pas le batch nativement, on fait séquentiellement
        return [self.embed(text) for text in texts]


def get_ollama_embedder(model: str = "nomic-embed-text-v2-moe:latest") -> OllamaEmbedder:
    """
    Factory function pour obtenir un embedder Ollama.
    """
    return OllamaEmbedder(model=model)
