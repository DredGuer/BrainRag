"""
Vector Retriever module
Handles vector search in Qdrant collections
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchValue,
    SearchRequest,
)
from sentence_transformers import SentenceTransformer

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.indexing.chunker import Chunk


logger = get_logger("vector_retriever")


@dataclass
class VectorResult:
    """Result from vector search"""
    text: str
    score: float
    point_id: str
    collection: str
    note_path: str
    chunk_index: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    rag_name: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "score": self.score,
            "point_id": self.point_id,
            "collection": self.collection,
            "note_path": self.note_path,
            "chunk_index": self.chunk_index,
            "rag_name": self.rag_name,
            **self.metadata,
        }


@dataclass
class VectorSearchParams:
    """Parameters for vector search"""
    query: str
    collection: str
    top_k: int = 8
    filter_rag: Optional[str] = None
    filter_domain: Optional[str] = None
    filter_tags: Optional[List[str]] = None
    min_score: float = 0.0
    
    def to_qdrant_filter(self) -> Optional[Filter]:
        """Convert to Qdrant Filter"""
        conditions = []
        
        if self.filter_rag:
            conditions.append(
                FieldCondition(
                    key="domain",
                    match=MatchValue(value=self.filter_rag)
                )
            )
        
        if self.filter_domain:
            conditions.append(
                FieldCondition(
                    key="domain",
                    match=MatchValue(value=self.filter_domain)
                )
            )
        
        if self.filter_tags:
            for tag in self.filter_tags:
                conditions.append(
                    FieldCondition(
                        key="tags",
                        match=MatchValue(value=tag)
                    )
                )
        
        if not conditions:
            return None
        
        return Filter(must=conditions)


class VectorRetriever:
    """
    Retrieves documents using vector similarity search in Qdrant
    """
    
    def __init__(
        self,
        qdrant_host: str = "localhost",
        qdrant_port: int = 6333,
        model_name: str = "BAAI/bge-m3",
        device: str = "cpu",
    ):
        self.qdrant_host = qdrant_host
        self.qdrant_port = qdrant_port
        self.model_name = model_name
        self.device = device
        
        self.qdrant: Optional[QdrantClient] = None
        self.model: Optional[SentenceTransformer] = None
        self.vector_size: Optional[int] = None
    
    def connect(self) -> None:
        """Connect to Qdrant and load embedding model"""
        logger.info("Connecting VectorRetriever", host=self.qdrant_host, port=self.qdrant_port)
        self.qdrant = QdrantClient(host=self.qdrant_host, port=self.qdrant_port)
        
        logger.info("Loading embedding model", model=self.model_name)
        self.model = SentenceTransformer(self.model_name, device=self.device)
        self.vector_size = self.model.get_sentence_embedding_dimension()
    
    def close(self) -> None:
        """Close connections"""
        if self.qdrant:
            self.qdrant.close()
    
    def __enter__(self):
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
    
    def generate_query_vector(self, query: str) -> np.ndarray:
        """Generate embedding vector for a query"""
        return self.model.encode(query, convert_to_tensor=False)
    
    def search(
        self,
        query: str,
        collection: str,
        top_k: int = 8,
        filter_rag: Optional[str] = None,
        filter_domain: Optional[str] = None,
        filter_tags: Optional[List[str]] = None,
        min_score: float = 0.0,
    ) -> List[VectorResult]:
        """
        Search for similar documents using vector similarity
        
        Args:
            query: Search query
            collection: Qdrant collection name
            top_k: Number of results to return
            filter_rag: Filter by RAG name
            filter_domain: Filter by domain
            filter_tags: Filter by tags
            min_score: Minimum similarity score
        
        Returns:
            List of VectorResult
        """
        # Generate query vector
        query_vec = self.generate_query_vector(query)
        
        # Build filter
        qdrant_filter = None
        if filter_rag or filter_domain or filter_tags:
            params = VectorSearchParams(
                query=query,
                collection=collection,
                filter_rag=filter_rag,
                filter_domain=filter_domain,
                filter_tags=filter_tags,
            )
            qdrant_filter = params.to_qdrant_filter()
        
        # Perform search - use query_points() for qdrant-client v1.x
        # In v1.17.1, query() is for text search, query_points() is for vector search
        results_raw = self.qdrant.query_points(
            collection_name=collection,
            query=query_vec.tolist(),
            limit=top_k,
            with_payload=True,
            with_vectors=False,
            query_filter=qdrant_filter,
            score_threshold=min_score,
        )
        
        # Convert QueryResponse to list of points (compatibility layer)
        results = results_raw.points if results_raw and hasattr(results_raw, 'points') else results_raw
        
        # Convert to VectorResult
        vector_results = []
        for result in results:
            payload = result.payload or {}
            vector_result = VectorResult(
                text=payload.get("text", ""),
                score=float(result.score),
                point_id=result.id,
                collection=collection,
                note_path=payload.get("note_path", ""),
                chunk_index=payload.get("chunk_index", 0),
                metadata={
                    "title": payload.get("title", ""),
                    "domain": payload.get("domain", ""),
                    "trust_score": float(payload.get("trust_score", 0.8)),
                    "importance_score": float(payload.get("importance_score", 0.5)),
                    "recency_score": float(payload.get("recency_score", 0.5)),
                    "wikilinks": payload.get("wikilinks", []),
                    "tags": payload.get("tags", []),
                },
            )
            vector_results.append(vector_result)
        
        logger.debug("Vector search", collection=collection, results=len(vector_results))
        return vector_results
    
    def batch_search(
        self,
        queries: List[str],
        collection: str,
        top_k: int = 8,
        **kwargs,
    ) -> List[List[VectorResult]]:
        """
        Perform batch vector search
        
        Args:
            queries: List of search queries
            collection: Qdrant collection name
            top_k: Number of results per query
            kwargs: Additional arguments for search
        
        Returns:
            List of result lists (one per query)
        """
        all_results = []
        for query in queries:
            results = self.search(query, collection, top_k=top_k, **kwargs)
            all_results.append(results)
        return all_results
    
    def multi_collection_search(
        self,
        query: str,
        collections: List[str],
        top_k_per_collection: int = 8,
        final_top_k: int = 20,
        **kwargs,
    ) -> List[VectorResult]:
        """
        Search across multiple collections
        
        Args:
            query: Search query
            collections: List of collection names
            top_k_per_collection: Results per collection
            final_top_k: Total results to return
            kwargs: Additional arguments for search
        
        Returns:
            Combined and sorted results
        """
        all_results = []
        for collection in collections:
            results = self.search(query, collection, top_k=top_k_per_collection, **kwargs)
            for r in results:
                r.rag_name = collection.replace("rag_", "").upper()
            all_results.extend(results)
        
        # Sort by score
        all_results.sort(key=lambda x: x.score, reverse=True)
        
        return all_results[:final_top_k]
    
    def search_with_metadata(
        self,
        query: str,
        collection: str,
        top_k: int = 8,
        **kwargs,
    ) -> List[Dict[str, Any]]:
        """
        Search and return results as dictionaries with metadata
        
        Args:
            query: Search query
            collection: Qdrant collection name
            top_k: Number of results
            kwargs: Additional arguments
        
        Returns:
            List of result dictionaries
        """
        results = self.search(query, collection, top_k=top_k, **kwargs)
        return [r.to_dict() for r in results]
    
    def get_similar_chunks(
        self,
        chunk: Chunk,
        collection: str,
        top_k: int = 5,
        exclude_self: bool = True,
    ) -> List[VectorResult]:
        """
        Find chunks similar to a given chunk
        
        Args:
            chunk: Chunk to find similar for
            collection: Collection to search
            top_k: Number of results
            exclude_self: Exclude the chunk itself from results
        
        Returns:
            List of similar VectorResult
        """
        results = self.search(
            query=chunk.text,
            collection=collection,
            top_k=top_k + 1 if exclude_self else top_k,
        )
        
        if exclude_self:
            results = [r for r in results if r.note_path != chunk.note_path or r.chunk_index != chunk.chunk_index]
            results = results[:top_k]
        
        return results


class CachedVectorRetriever(VectorRetriever):
    """
    Vector retriever with query caching
    """
    
    def __init__(self, *args, cache_size: int = 1000, **kwargs):
        super().__init__(*args, **kwargs)
        self.cache_size = cache_size
        self._query_cache: Dict[str, np.ndarray] = {}
    
    def generate_query_vector(self, query: str) -> np.ndarray:
        """Generate vector with caching"""
        if query in self._query_cache:
            return self._query_cache[query]
        
        vector = super().generate_query_vector(query)
        
        # Evict oldest if cache is full
        if len(self._query_cache) >= self.cache_size:
            oldest_key = next(iter(self._query_cache))
            del self._query_cache[oldest_key]
        
        self._query_cache[query] = vector
        return vector
    
    def clear_cache(self) -> None:
        """Clear the query cache"""
        self._query_cache.clear()


def create_vector_retriever(settings: Optional[Settings] = None) -> VectorRetriever:
    """
    Factory function to create a vector retriever
    
    Args:
        settings: Application settings
    
    Returns:
        Configured VectorRetriever
    """
    if settings is None:
        settings = get_settings()
    
    retriever = VectorRetriever(
        qdrant_host=settings.qdrant.host,
        qdrant_port=settings.qdrant.port,
        model_name=settings.embeddings.model,
        device=settings.embeddings.device,
    )
    retriever.connect()
    return retriever
