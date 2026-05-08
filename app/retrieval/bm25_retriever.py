"""
BM25 Retriever module
Handles lexical search using BM25 algorithm
"""
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
from collections import defaultdict
import heapq

from rank_bm25 import BM25Okapi

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.indexing.indexer import Indexer
from app.indexing.chunker import Chunk


logger = get_logger("bm25_retriever")


@dataclass
class BM25Result:
    """Result from BM25 search"""
    text: str
    score: float
    note_path: str
    chunk_index: int
    metadata: Dict[str, Any] = field(default_factory=dict)
    rag_name: Optional[str] = None
    collection: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "score": self.score,
            "note_path": self.note_path,
            "chunk_index": self.chunk_index,
            "rag_name": self.rag_name,
            "collection": self.collection,
            **self.metadata,
        }


@dataclass
class BM25Document:
    """Document for BM25 indexing"""
    text: str
    note_path: str
    chunk_index: int
    metadata: Dict[str, Any]
    collection: str
    rag_name: Optional[str] = None
    
    def to_tokens(self) -> List[str]:
        """Tokenize text for BM25"""
        # Simple tokenization: lowercase, remove punctuation, split
        text = self.text.lower()
        text = re.sub(r'[^\w\s-]', ' ', text)  # Keep word characters, spaces, hyphens
        tokens = text.split()
        return tokens


class BM25Index:
    """
    In-memory BM25 index for a collection
    """
    
    def __init__(self):
        self.documents: List[BM25Document] = []
        self.bm25: Optional[BM25Okapi] = None
        self._needs_rebuild: bool = True
    
    def add_document(self, doc: BM25Document) -> None:
        """Add a document to the index"""
        self.documents.append(doc)
        self._needs_rebuild = True
    
    def add_documents(self, docs: List[BM25Document]) -> None:
        """Add multiple documents to the index"""
        self.documents.extend(docs)
        self._needs_rebuild = True
    
    def build(self) -> None:
        """Build the BM25 index"""
        if not self._needs_rebuild and self.bm25 is not None:
            return
        
        if not self.documents:
            self.bm25 = None
            return
        
        # Tokenize all documents
        tokenized_docs = [doc.to_tokens() for doc in self.documents]
        
        # Build BM25 index
        self.bm25 = BM25Okapi(tokenized_docs)
        self._needs_rebuild = False
        
        logger.info("BM25 index built", docs=len(self.documents))
    
    def search(self, query: str, top_k: int = 8) -> List[BM25Result]:
        """
        Search the index
        
        Args:
            query: Search query
            top_k: Number of results
        
        Returns:
            List of BM25Result
        """
        if not self.bm25 or not self.documents:
            return []
        
        # Tokenize query
        query_tokens = self._tokenize(query)
        
        # Get scores
        scores = self.bm25.get_scores(query_tokens)
        
        # Combine with documents and sort
        scored_docs = []
        for idx, score in enumerate(scores):
            doc = self.documents[idx]
            scored_docs.append((score, doc))
        
        # Sort by score descending
        scored_docs.sort(key=lambda x: x[0], reverse=True)
        
        # Convert to results
        results = []
        for score, doc in scored_docs[:top_k]:
            result = BM25Result(
                text=doc.text,
                score=float(score),
                note_path=doc.note_path,
                chunk_index=doc.chunk_index,
                metadata=doc.metadata,
                rag_name=doc.rag_name,
                collection=doc.collection,
            )
            results.append(result)
        
        return results
    
    def clear(self) -> None:
        """Clear the index"""
        self.documents.clear()
        self.bm25 = None
        self._needs_rebuild = False
    
    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """Tokenize text"""
        text = text.lower()
        text = re.sub(r'[^\w\s-]', ' ', text)
        return text.split()


class BM25Retriever:
    """
    Retrieves documents using BM25 lexical search
    Maintains in-memory indexes for each collection
    """
    
    def __init__(self):
        self.indexes: Dict[str, BM25Index] = {}
        self.indexer: Optional[Indexer] = None
    
    def connect(self, indexer: Optional[Indexer] = None) -> None:
        """Connect to indexer for loading data"""
        if indexer:
            self.indexer = indexer
        else:
            settings = get_settings()
            self.indexer = Indexer(
                qdrant_host=settings.qdrant.host,
                qdrant_port=settings.qdrant.port,
                model_name=settings.embeddings.model,
                device=settings.embeddings.device,
            )
            self.indexer.connect()
    
    def close(self) -> None:
        """Close connections"""
        if self.indexer:
            self.indexer.close()
        self.indexes.clear()
    
    def build_index(self, collection: str, limit: int = 10000) -> bool:
        """
        Build BM25 index for a collection from Qdrant
        
        Args:
            collection: Collection name
            limit: Maximum number of documents to index
        
        Returns:
            True if index was built successfully
        """
        if not self.indexer:
            logger.warning("Indexer not connected")
            return False
        
        try:
            # Scroll through collection
            points = self.indexer.qdrant.scroll(
                collection_name=collection,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
            
            # Create index
            index = BM25Index()
            
            # Extract collection name for RAG
            rag_name = collection.replace("rag_", "").upper()
            
            for point in points[0]:
                payload = point.payload or {}
                doc = BM25Document(
                    text=payload.get("text", ""),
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
                    collection=collection,
                    rag_name=rag_name,
                )
                index.add_document(doc)
            
            index.build()
            self.indexes[collection] = index
            
            logger.info("BM25 index built for collection", collection=collection, docs=len(index.documents))
            return True
            
        except Exception as e:
            logger.error("Failed to build BM25 index", collection=collection, error=str(e))
            return False
    
    def build_all_indexes(self, collections: List[str]) -> Dict[str, bool]:
        """
        Build BM25 indexes for all collections
        
        Args:
            collections: List of collection names
        
        Returns:
            Dict mapping collection to success status
        """
        results = {}
        for collection in collections:
            results[collection] = self.build_index(collection)
        return results
    
    def ensure_index(self, collection: str) -> bool:
        """
        Ensure an index exists, build if not
        
        Args:
            collection: Collection name
        
        Returns:
            True if index is ready
        """
        if collection in self.indexes:
            return True
        return self.build_index(collection)
    
    def search(
        self,
        query: str,
        collection: str,
        top_k: int = 8,
    ) -> List[BM25Result]:
        """
        Search using BM25
        
        Args:
            query: Search query
            collection: Collection name
            top_k: Number of results
        
        Returns:
            List of BM25Result
        """
        if collection not in self.indexes:
            if not self.ensure_index(collection):
                logger.warning("BM25 index not available", collection=collection)
                return []
        
        index = self.indexes[collection]
        return index.search(query, top_k=top_k)
    
    def multi_collection_search(
        self,
        query: str,
        collections: List[str],
        top_k_per_collection: int = 8,
        final_top_k: int = 20,
    ) -> List[BM25Result]:
        """
        Search across multiple collections
        
        Args:
            query: Search query
            collections: List of collection names
            top_k_per_collection: Results per collection
            final_top_k: Total results to return
        
        Returns:
            Combined and sorted results
        """
        all_results = []
        for collection in collections:
            results = self.search(query, collection, top_k=top_k_per_collection)
            all_results.extend(results)
        
        # Sort by score
        all_results.sort(key=lambda x: x.score, reverse=True)
        
        return all_results[:final_top_k]
    
    def get_index_stats(self, collection: str) -> Dict[str, Any]:
        """
        Get statistics for an index
        
        Args:
            collection: Collection name
        
        Returns:
            Dictionary with index statistics
        """
        if collection not in self.indexes:
            return {"collection": collection, "indexed": False, "documents": 0}
        
        index = self.indexes[collection]
        return {
            "collection": collection,
            "indexed": True,
            "documents": len(index.documents),
            "bm25_ready": index.bm25 is not None,
        }
    
    def normalize_scores(self, results: List[BM25Result]) -> List[BM25Result]:
        """
        Normalize BM25 scores to 0-1 range
        
        Args:
            results: List of results
        
        Returns:
            List of results with normalized scores
        """
        if not results:
            return results
        
        scores = [r.score for r in results]
        min_score = min(scores)
        max_score = max(scores)
        
        # Avoid division by zero
        if max_score - min_score == 0:
            score_range = 1.0
        else:
            score_range = max_score - min_score
        
        normalized = []
        for r in results:
            # Normalize and scale to 0-1
            norm_score = (r.score - min_score) / score_range if score_range > 0 else 0.5
            normalized.append(BM25Result(
                text=r.text,
                score=norm_score,
                note_path=r.note_path,
                chunk_index=r.chunk_index,
                metadata=r.metadata,
                rag_name=r.rag_name,
                collection=r.collection,
            ))
        
        return normalized


class HybridBM25Retriever:
    """
    BM25 retriever that uses vector retriever as fallback
    for collections not in memory
    """
    
    def __init__(self, vector_retriever: Optional[Any] = None):
        self.bm25_retriever = BM25Retriever()
        self.vector_retriever = vector_retriever
    
    def connect(self, vector_retriever: Optional[Any] = None) -> None:
        """Connect both retrievers"""
        self.bm25_retriever.connect()
        if vector_retriever:
            self.vector_retriever = vector_retriever
    
    def close(self) -> None:
        """Close connections"""
        self.bm25_retriever.close()
    
    def search(
        self,
        query: str,
        collection: str,
        top_k: int = 8,
        use_vector_fallback: bool = True,
    ) -> List[BM25Result]:
        """
        Search with BM25, fallback to vector if needed
        
        Args:
            query: Search query
            collection: Collection name
            top_k: Number of results
            use_vector_fallback: Whether to use vector search as fallback
        
        Returns:
            List of BM25Result
        """
        # Try BM25 first
        bm25_results = self.bm25_retriever.search(query, collection, top_k=top_k)
        
        if bm25_results:
            return bm25_results
        
        # Fallback to vector if BM25 not available
        if use_vector_fallback and self.vector_retriever:
            vector_results = self.vector_retriever.search(
                query, collection, top_k=top_k
            )
            
            # Convert to BM25Result format
            bm25_results = []
            for vr in vector_results:
                result = BM25Result(
                    text=vr.text,
                    score=vr.score,  # Use vector score as BM25 score
                    note_path=vr.note_path,
                    chunk_index=vr.chunk_index,
                    metadata=vr.metadata,
                    rag_name=vr.rag_name,
                    collection=vr.collection,
                )
                bm25_results.append(result)
            
            return bm25_results
        
        return []


def create_bm25_retriever() -> BM25Retriever:
    """Factory function to create a BM25 retriever"""
    retriever = BM25Retriever()
    retriever.connect()
    return retriever
