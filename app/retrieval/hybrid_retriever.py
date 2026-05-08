"""
Hybrid Retriever module
Combines vector and BM25 search for better retrieval
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union
from concurrent.futures import ThreadPoolExecutor, as_completed

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from .vector_retriever import VectorRetriever, VectorResult
from .bm25_retriever import BM25Retriever, BM25Result


logger = get_logger("hybrid_retriever")


@dataclass
class HybridResult:
    """Result from hybrid search (vector + BM25)"""
    text: str
    vector_score: float = 0.0
    bm25_score: float = 0.0
    combined_score: float = 0.0
    note_path: str = ""
    chunk_index: int = 0
    collection: str = ""
    rag_name: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    point_id: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "text": self.text,
            "vector_score": self.vector_score,
            "bm25_score": self.bm25_score,
            "combined_score": self.combined_score,
            "note_path": self.note_path,
            "chunk_index": self.chunk_index,
            "collection": self.collection,
            "rag_name": self.rag_name,
            "point_id": self.point_id,
            **self.metadata,
        }


class HybridRetriever:
    """
    Performs hybrid search combining vector and BM25
    """
    
    def __init__(
        self,
        vector_retriever: Optional[VectorRetriever] = None,
        bm25_retriever: Optional[BM25Retriever] = None,
        vector_weight: float = 0.7,
        bm25_weight: float = 0.3,
    ):
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self._owns_retrievers = False
    
    def connect(self) -> None:
        """Connect retrievers if not provided"""
        if self.vector_retriever is None:
            self.vector_retriever = VectorRetriever()
            self.vector_retriever.connect()
            self._owns_retrievers = True
        
        if self.bm25_retriever is None:
            self.bm25_retriever = BM25Retriever()
            self.bm25_retriever.connect()
            self._owns_retrievers = True
    
    def close(self) -> None:
        """Close connections if we own them"""
        if self._owns_retrievers:
            if self.vector_retriever:
                self.vector_retriever.close()
            if self.bm25_retriever:
                self.bm25_retriever.close()
    
    def __enter__(self):
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
    
    def search(
        self,
        query: str,
        collection: str,
        top_k: int = 8,
        vector_weight: Optional[float] = None,
        bm25_weight: Optional[float] = None,
        use_parallel: bool = True,
    ) -> List[HybridResult]:
        """
        Perform hybrid search (vector + BM25)
        
        Args:
            query: Search query
            collection: Collection name
            top_k: Number of results to return
            vector_weight: Weight for vector score (default: 0.7)
            bm25_weight: Weight for BM25 score (default: 0.3)
            use_parallel: Run searches in parallel
        
        Returns:
            List of HybridResult with combined scores
        """
        vw = vector_weight or self.vector_weight
        bw = bm25_weight or self.bm25_weight
        
        # Get results from both retrievers
        if use_parallel:
            vector_results, bm25_results = self._parallel_search(query, collection, top_k)
        else:
            vector_results = self.vector_retriever.search(query, collection, top_k=top_k * 2)
            bm25_results = self.bm25_retriever.search(query, collection, top_k=top_k * 2)
        
        # Normalize scores
        bm25_results = self.bm25_retriever.normalize_scores(bm25_results)
        
        # Combine results
        combined = self._combine_results(vector_results, bm25_results, vw, bw)
        
        # Sort by combined score
        combined.sort(key=lambda x: x.combined_score, reverse=True)
        
        return combined[:top_k]
    
    def _parallel_search(
        self, query: str, collection: str, top_k: int
    ) -> Tuple[List[VectorResult], List[BM25Result]]:
        """Run vector and BM25 searches in parallel"""
        with ThreadPoolExecutor(max_workers=2) as executor:
            vector_future = executor.submit(
                self.vector_retriever.search,
                query,
                collection,
                top_k * 2
            )
            bm25_future = executor.submit(
                self.bm25_retriever.search,
                query,
                collection,
                top_k * 2
            )
            
            vector_results = vector_future.result()
            bm25_results = bm25_future.result()
        
        return vector_results, bm25_results
    
    def _combine_results(
        self,
        vector_results: List[VectorResult],
        bm25_results: List[BM25Result],
        vector_weight: float,
        bm25_weight: float,
    ) -> List[HybridResult]:
        """Combine vector and BM25 results"""
        # Create lookup for BM25 results
        bm25_lookup = {}
        for br in bm25_results:
            key = (br.note_path, br.chunk_index)
            bm25_lookup[key] = br
        
        combined = []
        
        # Match vector results with BM25 results
        for vr in vector_results:
            key = (vr.note_path, vr.chunk_index)
            br = bm25_lookup.get(key)
            
            if br:
                # Found match in both
                combined_score = (vr.score * vector_weight) + (br.score * bm25_weight)
            else:
                # Only in vector results
                combined_score = vr.score * vector_weight
            
            result = HybridResult(
                text=vr.text,
                vector_score=vr.score,
                bm25_score=br.score if br else 0.0,
                combined_score=combined_score,
                note_path=vr.note_path,
                chunk_index=vr.chunk_index,
                collection=vr.collection,
                rag_name=vr.rag_name,
                metadata=vr.metadata,
                point_id=vr.point_id,
            )
            combined.append(result)
        
        # Add BM25-only results
        vector_lookup = {(vr.note_path, vr.chunk_index): True for vr in vector_results}
        for br in bm25_results:
            key = (br.note_path, br.chunk_index)
            if key not in vector_lookup:
                combined_score = br.score * bm25_weight
                result = HybridResult(
                    text=br.text,
                    vector_score=0.0,
                    bm25_score=br.score,
                    combined_score=combined_score,
                    note_path=br.note_path,
                    chunk_index=br.chunk_index,
                    collection=br.collection or "",
                    rag_name=br.rag_name,
                    metadata=br.metadata,
                )
                combined.append(result)
        
        return combined
    
    def search_per_axis(
        self,
        axes: List[Dict[str, Any]],
        collections: List[str],
        top_k_per_axis: int = 8,
        final_top_k: int = 20,
    ) -> List[HybridResult]:
        """
        Search for each axis and combine results
        
        Args:
            axes: List of axes with name and keywords
            collections: List of collections to search
            top_k_per_axis: Results per axis
            final_top_k: Total results to return
        
        Returns:
            Combined results from all axes
        """
        all_results = []
        
        for axis in axes:
            axis_name = axis.get("name", "")
            keywords = axis.get("keywords", [])
            
            # Build query from axis
            axis_query = f"{axis_name} {' '.join(keywords)}"
            
            # Search each collection
            for collection in collections:
                results = self.search(
                    query=axis_query,
                    collection=collection,
                    top_k=top_k_per_axis,
                )
                
                # Add axis info to metadata
                for r in results:
                    r.metadata["axis"] = axis_name
                    r.metadata["axis_keywords"] = keywords
                
                all_results.extend(results)
        
        # Deduplicate by (note_path, chunk_index)
        seen = set()
        deduped = []
        for r in all_results:
            key = (r.note_path, r.chunk_index)
            if key not in seen:
                seen.add(key)
                deduped.append(r)
        
        # Sort by combined score
        deduped.sort(key=lambda x: x.combined_score, reverse=True)
        
        return deduped[:final_top_k]
    
    def multi_collection_search(
        self,
        query: str,
        collections: List[str],
        top_k_per_collection: int = 8,
        final_top_k: int = 20,
    ) -> List[HybridResult]:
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
        
        # Deduplicate
        seen = set()
        deduped = []
        for r in all_results:
            key = (r.note_path, r.chunk_index)
            if key not in seen:
                seen.add(key)
                deduped.append(r)
        
        # Sort by combined score
        deduped.sort(key=lambda x: x.combined_score, reverse=True)
        
        return deduped[:final_top_k]
    
    def set_weights(self, vector_weight: float, bm25_weight: float) -> None:
        """Set the weights for combining scores"""
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight


def create_hybrid_retriever(
    vector_retriever: Optional[VectorRetriever] = None,
    bm25_retriever: Optional[BM25Retriever] = None,
    settings: Optional[Settings] = None,
) -> HybridRetriever:
    """
    Factory function to create a hybrid retriever
    
    Args:
        vector_retriever: Vector retriever instance
        bm25_retriever: BM25 retriever instance
        settings: Application settings
    
    Returns:
        Configured HybridRetriever
    """
    if settings is None:
        settings = get_settings()
    
    # Create retrievers if not provided
    if vector_retriever is None:
        vector_retriever = VectorRetriever(
            qdrant_host=settings.qdrant.host,
            qdrant_port=settings.qdrant.port,
            model_name=settings.embeddings.model,
            device=settings.embeddings.device,
        )
        vector_retriever.connect()
    
    if bm25_retriever is None:
        bm25_retriever = BM25Retriever()
        bm25_retriever.connect()
    
    # Get weights from config
    retrieval_config = settings.retrieval
    vector_enabled = retrieval_config.use_vector
    bm25_enabled = retrieval_config.use_bm25
    
    if vector_enabled and bm25_enabled:
        # Use default hybrid weights
        retriever = HybridRetriever(
            vector_retriever=vector_retriever,
            bm25_retriever=bm25_retriever,
            vector_weight=0.7,
            bm25_weight=0.3,
        )
    elif vector_enabled:
        # Vector only
        retriever = HybridRetriever(
            vector_retriever=vector_retriever,
            bm25_retriever=None,
            vector_weight=1.0,
            bm25_weight=0.0,
        )
    else:
        # BM25 only
        retriever = HybridRetriever(
            vector_retriever=None,
            bm25_retriever=bm25_retriever,
            vector_weight=0.0,
            bm25_weight=1.0,
        )
    
    return retriever
