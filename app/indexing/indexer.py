"""
Indexer module for embedding and storing chunks in Qdrant
"""
import uuid
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    VectorParams,
    Filter,
    FieldCondition,
    MatchValue,
)

from .chunker import Chunk
from .markdown_parser import ParsedNote
from ..core.config import Settings, get_settings
from ..core.logging import get_logger


logger = get_logger("indexer")

# Type alias for embedder
EmbedderType = Union["SentenceTransformer", "OllamaEmbedder"]


@dataclass
class IndexedChunk:
    """Represents a chunk that has been indexed"""
    chunk: Chunk
    vector: np.ndarray
    point_id: str
    collection: str
    score: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk": self.chunk.to_dict(),
            "point_id": self.point_id,
            "collection": self.collection,
            "score": self.score,
        }


class EmbeddingCache:
    """Simple cache for embeddings to avoid recomputation"""
    
    def __init__(self, max_size: int = 2000):
        self.cache: Dict[str, np.ndarray] = {}
        self.max_size = max_size
    
    def get(self, text: str) -> Optional[np.ndarray]:
        """Get embedding from cache"""
        text_hash = hash(text)
        return self.cache.get(text_hash)
    
    def set(self, text: str, embedding: np.ndarray) -> None:
        """Store embedding in cache"""
        text_hash = hash(text)
        if len(self.cache) >= self.max_size:
            # Remove oldest entry (simple FIFO)
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
        self.cache[text_hash] = embedding
    
    def clear(self) -> None:
        """Clear the cache"""
        self.cache.clear()


class Indexer:
    """
    Handles embedding generation and Qdrant indexing
    Supports both SentenceTransformer and Ollama for embeddings
    """
    
    def __init__(
        self,
        qdrant_host: str = "localhost",
        qdrant_port: int = 6333,
        model_name: str = "nomic-embed-text-v2-moe:latest",
        batch_size: int = 32,
        cache_size: int = 2000,
        device: str = "cpu",
        use_ollama: bool = True,
        ollama_host: str = "http://localhost:11434",
    ):
        self.qdrant_host = qdrant_host
        self.qdrant_port = qdrant_port
        self.model_name = model_name
        self.batch_size = batch_size
        self.cache_size = cache_size
        self.device = device
        self.use_ollama = use_ollama
        self.ollama_host = ollama_host
        
        # Initialize components
        self.qdrant: Optional[QdrantClient] = None
        self.embedder: Optional[EmbedderType] = None
        self.vector_size: Optional[int] = None
    
    def connect(self) -> None:
        """Connect to Qdrant and load embedding model"""
        logger.info("Connecting to Qdrant", host=self.qdrant_host, port=self.qdrant_port)
        self.qdrant = QdrantClient(host=self.qdrant_host, port=self.qdrant_port)
        
        # Load embedder (Ollama or SentenceTransformer)
        if self.use_ollama:
            from .ollama_embedder import OllamaEmbedder
            logger.info("Loading Ollama embedder", model=self.model_name)
            self.embedder = OllamaEmbedder(
                model=self.model_name,
                host=self.ollama_host
            )
            self.vector_size = self.embedder.vector_size
        else:
            import os
            from sentence_transformers import SentenceTransformer
            
            # Configure short paths for all caching
            os.environ['SENTENCE_TRANSFORMERS_HOME'] = '/tmp/st'
            os.environ['TRANSFORMERS_CACHE'] = '/tmp/tf_cache'
            for d in ['/tmp/st', '/tmp/tf_cache']:
                os.makedirs(d, exist_ok=True)
            
            logger.info("Loading SentenceTransformer model", model=self.model_name, device=self.device)
            self.embedder = SentenceTransformer(
                self.model_name, 
                device=self.device,
                cache_folder='/tmp/st'
            )
            try:
                self.vector_size = self.embedder.get_embedding_dimension()
            except AttributeError:
                self.vector_size = self.embedder.get_sentence_embedding_dimension()
        
        logger.info("Indexer initialized", vector_size=self.vector_size, use_ollama=self.use_ollama)
    
    def close(self) -> None:
        """Close connections"""
        if self.qdrant:
            self.qdrant.close()
        if self.cache:
            self.cache.clear()
    
    def __enter__(self):
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
    
    def ensure_collection(self, collection_name: str, vector_size: Optional[int] = None) -> bool:
        """
        Ensure a Qdrant collection exists, create if not
        
        Args:
            collection_name: Name of the collection
            vector_size: Size of vectors (uses model's size if None)
        
        Returns:
            True if collection was created, False if it already existed
        """
        if vector_size is None:
            vector_size = self.vector_size
        
        existing = [c.name for c in self.qdrant.get_collections().collections]
        
        if collection_name in existing:
            logger.debug("Collection already exists", collection=collection_name)
            return False
        
        logger.info("Creating collection", collection=collection_name, vector_size=vector_size)
        self.qdrant.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE
            )
        )
        return True
    
    def generate_embedding(self, text: str) -> np.ndarray:
        """
        Generate embedding for text (with caching)
        
        Args:
            text: Text to embed
        
        Returns:
            Embedding vector
        """
        # Truncate text to avoid sentence-transformers filesystem issues
        # Truncate text to avoid model token limits
        if text and len(text) > 8000:
            text = text[:8000]
        
        # Use the configured embedder (Ollama or SentenceTransformer)
        if self.use_ollama:
            embedding = self.embedder.embed(text)
        else:
            # Legacy SentenceTransformer path
            embedding = self.embedder.encode(text, convert_to_tensor=False)
        
        return embedding
    
    def generate_embeddings(self, texts: List[str]) -> List[np.ndarray]:
        """
        Generate embeddings for multiple texts (batched)
        
        Args:
            texts: List of texts to embed
        
        Returns:
            List of embedding vectors
        """
        # Use the configured embedder
        if self.use_ollama:
            # Ollama doesn't support batch, process sequentially
            return self.embedder.embed_batch(texts)
        else:
            # SentenceTransformer supports batch
            return self.embedder.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_tensor=False,
            )
    
    def index_chunk(self, chunk: Chunk, collection_name: str) -> IndexedChunk:
        """
        Index a single chunk into Qdrant
        
        Args:
            chunk: Chunk to index
            collection_name: Collection to index into
        
        Returns:
            IndexedChunk with point ID
        """
        self.ensure_collection(collection_name)
        
        # Generate embedding
        vector = self.generate_embedding(chunk.text)
        
        # Create point
        point_id = str(uuid.uuid4())
        
        # Prepare payload - truncate text to avoid filesystem/DB limits
        # Store first 2000 chars of text (enough for most use cases)
        truncated_text = chunk.text[:2000] if chunk.text else ""
        
        payload = {
            "text": truncated_text,
            "note_path": chunk.note_path,
            "chunk_index": chunk.chunk_index,
            **chunk.metadata,
        }
        
        # Add metadata to payload
        payload.update({
            "total_chunks": chunk.metadata.get("total_chunks", 1),
            "title": chunk.metadata.get("title", ""),
            "domain": chunk.metadata.get("domain", ""),
            "trust_score": chunk.metadata.get("trust_score", 0.8),
            "importance_score": chunk.metadata.get("importance_score", 0.5),
            "recency_score": chunk.metadata.get("recency_score", 0.5),
        })
        
        # Create point struct
        point = PointStruct(
            id=point_id,
            vector=vector.tolist(),
            payload=payload
        )
        
        # Upsert into Qdrant
        self.qdrant.upsert(
            collection_name=collection_name,
            points=[point]
        )
        
        return IndexedChunk(
            chunk=chunk,
            vector=vector,
            point_id=point_id,
            collection=collection_name
        )
    
    def index_chunks(self, chunks: List[Chunk], collection_name: str) -> List[IndexedChunk]:
        """
        Index multiple chunks (with batching)
        
        Args:
            chunks: List of chunks to index
            collection_name: Collection to index into
        
        Returns:
            List of IndexedChunk
        """
        self.ensure_collection(collection_name)
        
        # Generate all embeddings
        texts = [chunk.text for chunk in chunks]
        embeddings = self.generate_embeddings(texts)
        
        # Prepare points
        points = []
        indexed_chunks = []
        
        for chunk, embedding in zip(chunks, embeddings):
            point_id = str(uuid.uuid4())
            
            payload = {
                "text": chunk.text,
                "note_path": chunk.note_path,
                "chunk_index": chunk.chunk_index,
                **chunk.metadata,
            }
            
            # Add metadata
            payload.update({
                "total_chunks": chunk.metadata.get("total_chunks", 1),
                "title": chunk.metadata.get("title", ""),
                "domain": chunk.metadata.get("domain", ""),
                "trust_score": chunk.metadata.get("trust_score", 0.8),
                "importance_score": chunk.metadata.get("importance_score", 0.5),
                "recency_score": chunk.metadata.get("recency_score", 0.5),
            })
            
            points.append(PointStruct(
                id=point_id,
                vector=embedding.tolist(),
                payload=payload
            ))
            
            indexed_chunks.append(IndexedChunk(
                chunk=chunk,
                vector=embedding,
                point_id=point_id,
                collection=collection_name
            ))
        
        # Upsert in batches
        batch_size = 100
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            self.qdrant.upsert(
                collection_name=collection_name,
                points=batch
            )
            logger.debug("Indexed batch", batch_start=i, batch_size=len(batch))
        
        return indexed_chunks
    
    def index_note(self, note: ParsedNote, collection_name: str, chunk_size: int = 800, overlap: int = 120) -> List[IndexedChunk]:
        """
        Parse and index a complete note
        
        Args:
            note: Parsed note to index
            collection_name: Collection to index into
            chunk_size: Chunk size for splitting
            overlap: Overlap between chunks
        
        Returns:
            List of IndexedChunk
        """
        from .chunker import chunk_note
        
        chunks = chunk_note(note, chunk_size=chunk_size, overlap=overlap)
        return self.index_chunks(chunks, collection_name)
    
    def index_note_from_path(self, file_path: Path, collection_name: str, **chunk_kwargs) -> List[IndexedChunk]:
        """
        Index a note from a file path
        
        Args:
            file_path: Path to the note file
            collection_name: Collection to index into
            chunk_kwargs: Additional arguments for chunking
        
        Returns:
            List of IndexedChunk
        """
        from .markdown_parser import parse_note
        
        note = parse_note(file_path)
        return self.index_note(note, collection_name, **chunk_kwargs)
    
    def delete_note(self, note_path: str, collection_name: str) -> int:
        """
        Delete all chunks from a note
        
        Args:
            note_path: Path to the note
            collection_name: Collection to delete from
        
        Returns:
            Number of points deleted
        """
        # Find all points with this note_path
        points = self.qdrant.scroll(
            collection_name=collection_name,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="note_path",
                        match=MatchValue(value=note_path)
                    )
                ]
            ),
            limit=1000
        )
        
        point_ids = [p.id for p in points[0]]
        
        if point_ids:
            self.qdrant.delete(
                collection_name=collection_name,
                points_selector={"points": {"ids": point_ids}}
            )
        
        return len(point_ids)
    
    def update_chunk_metadata(self, point_id: str, collection_name: str, metadata: Dict[str, Any]) -> bool:
        """
        Update metadata for a chunk
        
        Args:
            point_id: Point ID to update
            collection_name: Collection name
            metadata: New metadata values
        
        Returns:
            True if update was successful
        """
        # Get current point
        points = self.qdrant.retrieve(
            collection_name=collection_name,
            ids=[point_id]
        )
        
        if not points or point_id not in points:
            return False
        
        # Update payload
        point = points[point_id]
        point.payload.update(metadata)
        
        # Upsert updated point
        self.qdrant.upsert(
            collection_name=collection_name,
            points=[PointStruct(
                id=point_id,
                vector=point.vector,
                payload=point.payload
            )]
        )
        
        return True
    
    def get_collection_stats(self, collection_name: str) -> Dict[str, Any]:
        """
        Get statistics for a collection
        
        Args:
            collection_name: Collection name
        
        Returns:
            Dictionary with collection stats
        """
        info = self.qdrant.get_collection(collection_name)
        
        return {
            "name": collection_name,
            "vectors_count": info.vectors_count,
            "vector_size": info.config.params.vectors.size,
            "distance": info.config.params.vectors.distance,
        }
    
    def list_collections(self) -> List[str]:
        """List all available collections"""
        collections = self.qdrant.get_collections()
        return [c.name for c in collections.collections]
    
    def delete_collection(self, collection_name: str) -> bool:
        """
        Delete a collection
        
        Args:
            collection_name: Collection to delete
        
        Returns:
            True if deletion was successful
        """
        try:
            self.qdrant.delete_collection(collection_name)
            return True
        except Exception as e:
            logger.error("Failed to delete collection", error=str(e), collection=collection_name)
            return False


class BatchIndexer:
    """
    Batch indexer for processing multiple notes with parallelism
    """
    
    def __init__(self, indexer: Indexer, max_workers: int = 4):
        self.indexer = indexer
        self.max_workers = max_workers
    
    def index_notes(self, note_paths: List[Path], collection_name: str) -> Tuple[int, int]:
        """
        Index multiple notes in parallel
        
        Args:
            note_paths: List of note file paths
            collection_name: Collection to index into
        
        Returns:
            Tuple of (success_count, failure_count)
        """
        success = 0
        failure = 0
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(
                    self.indexer.index_note_from_path,
                    path,
                    collection_name
                ): path for path in note_paths
            }
            
            for future in as_completed(futures):
                path = futures[future]
                try:
                    result = future.result()
                    logger.info("Indexed note", path=str(path), chunks=len(result))
                    success += 1
                except Exception as e:
                    logger.error("Failed to index note", path=str(path), error=str(e))
                    failure += 1
        
        return success, failure
    
    def index_vault(self, vault_path: Path, rag_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Index all notes in a vault according to RAG configuration
        
        Args:
            vault_path: Path to the vault
            rag_config: RAG configuration dictionary
        
        Returns:
            Dictionary with indexing statistics
        """
        from .markdown_parser import get_note_domain
        
        stats = {
            "total_notes": 0,
            "indexed_notes": 0,
            "failed_notes": 0,
            "by_rag": {},
        }
        
        # Find all Markdown files
        md_files = list(vault_path.rglob("*.md"))
        stats["total_notes"] = len(md_files)
        
        # Group by RAG
        rag_notes = {}
        for md_file in md_files:
            domain = get_note_domain(md_file)
            if domain:
                if domain not in rag_notes:
                    rag_notes[domain] = []
                rag_notes[domain].append(md_file)
        
        # Index each RAG
        for rag_name, rag_cfg in rag_config.get("rags", {}).items():
            collection = rag_cfg.get("collection", f"rag_{rag_name.lower()}")
            
            # Find notes for this RAG
            notes_to_index = []
            for domain, paths in rag_notes.items():
                if domain == rag_name:
                    notes_to_index.extend(paths)
            
            if not notes_to_index:
                continue
            
            success, failure = self.index_notes(notes_to_index, collection)
            stats["indexed_notes"] += success
            stats["failed_notes"] += failure
            stats["by_rag"][rag_name] = {
                "notes": len(notes_to_index),
                "success": success,
                "failure": failure,
                "collection": collection,
            }
        
        return stats


def create_indexer(settings: Optional[Settings] = None) -> Indexer:
    """
    Factory function to create an indexer from settings
    
    Args:
        settings: Application settings
    
    Returns:
        Configured Indexer instance
    """
    if settings is None:
        settings = get_settings()
    
    indexer = Indexer(
        qdrant_host=settings.qdrant.host,
        qdrant_port=settings.qdrant.port,
        model_name=settings.embeddings.model,
        batch_size=settings.embeddings.batch_size,
        cache_size=settings.embeddings.cache_size,
        device=settings.embeddings.device,
    )
    indexer.connect()
    return indexer
