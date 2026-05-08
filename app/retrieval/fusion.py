"""
Fusion module for combining results from multiple sources
Implements RRF (Reciprocal Rank Fusion) and other fusion strategies
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Callable, Union
from collections import defaultdict
import math

from app.core.config import Settings, get_settings
from app.core.logging import get_logger


logger = get_logger("fusion")


@dataclass
class FusionResult:
    """Result from fusion of multiple result lists"""
    results: List[Dict[str, Any]]
    fusion_type: str
    k_parameter: float = 60.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "results": self.results,
            "fusion_type": self.fusion_type,
            "k_parameter": self.k_parameter,
        }


def reciprocal_rank_fusion(
    result_lists: List[List[Dict[str, Any]]],
    weights: Optional[List[float]] = None,
    k: float = 60.0,
) -> List[Dict[str, Any]]:
    """
    Reciprocal Rank Fusion (RRF) algorithm
    
    Fuses multiple ranked lists into a single ranked list using reciprocal rank fusion.
    Each result is scored based on its position in each list: score = 1 / (k + rank)
    
    Args:
        result_lists: List of ranked result lists (each list is ranked from best to worst)
        weights: Optional weights for each result list
        k: Parameter for RRF (higher k = less emphasis on rank)
    
    Returns:
        Fused, ranked list of results
    """
    if not result_lists:
        return []
    
    if weights is None:
        weights = [1.0] * len(result_lists)
    
    # Calculate scores for each result
    scores: Dict[str, float] = defaultdict(float)
    result_map: Dict[str, Dict[str, Any]] = {}
    
    for result_list, weight in zip(result_lists, weights):
        for rank, result in enumerate(result_list):
            # Create unique identifier for the result
            result_id = _get_result_id(result)
            
            # Calculate RRF score
            rrf_score = weight * (1.0 / (k + rank + 1))
            scores[result_id] += rrf_score
            result_map[result_id] = result
    
    # Sort by score
    sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    
    # Return results in order
    return [result_map[result_id] for result_id, _ in sorted_results]


def weighted_fusion(
    result_lists: List[List[Dict[str, Any]]],
    weights: List[float],
    method: str = "rrf",
    k: float = 60.0,
) -> List[Dict[str, Any]]:
    """
    Weighted fusion of multiple result lists
    
    Args:
        result_lists: List of ranked result lists
        weights: Weights for each result list
        method: Fusion method ('rrf', 'sum', 'max')
        k: RRF parameter (if method='rrf')
    
    Returns:
        Fused, ranked list of results
    """
    if method == "rrf":
        return reciprocal_rank_fusion(result_lists, weights, k)
    elif method == "sum":
        return sum_fusion(result_lists, weights)
    elif method == "max":
        return max_fusion(result_lists)
    else:
        raise ValueError(f"Unknown fusion method: {method}")


def sum_fusion(
    result_lists: List[List[Dict[str, Any]]],
    weights: Optional[List[float]] = None,
) -> List[Dict[str, Any]]:
    """
    Simple sum fusion: add scores from each list
    
    Args:
        result_lists: List of result lists with 'score' field
        weights: Optional weights for each list
    
    Returns:
        Fused list sorted by sum of scores
    """
    if not result_lists:
        return []
    
    if weights is None:
        weights = [1.0] * len(result_lists)
    
    scores: Dict[str, float] = defaultdict(float)
    result_map: Dict[str, Dict[str, Any]] = {}
    
    for result_list, weight in zip(result_lists, weights):
        for result in result_list:
            result_id = _get_result_id(result)
            score = result.get("score", 0.0)
            scores[result_id] += score * weight
            result_map[result_id] = result
    
    sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [result_map[result_id] for result_id, _ in sorted_results]


def max_fusion(result_lists: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """
    Max fusion: take the maximum score for each result
    
    Args:
        result_lists: List of result lists with 'score' field
    
    Returns:
        Fused list sorted by max score
    """
    if not result_lists:
        return []
    
    scores: Dict[str, float] = defaultdict(float)
    result_map: Dict[str, Dict[str, Any]] = {}
    
    for result_list in result_lists:
        for result in result_list:
            result_id = _get_result_id(result)
            score = result.get("score", 0.0)
            if score > scores[result_id]:
                scores[result_id] = score
            result_map[result_id] = result
    
    sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [result_map[result_id] for result_id, _ in sorted_results]


def rank_fusion(
    result_lists: List[List[Dict[str, Any]]],
    k: float = 60.0,
) -> List[Dict[str, Any]]:
    """
    Simple rank fusion without weights
    
    Args:
        result_lists: List of ranked result lists
        k: RRF parameter
    
    Returns:
        Fused list
    """
    return reciprocal_rank_fusion(result_lists, k=k)


def normalize_scores(
    results: List[Dict[str, Any]],
    field: str = "score",
) -> List[Dict[str, Any]]:
    """
    Normalize scores in a result list to 0-1 range
    
    Args:
        results: List of results with score field
        field: Field name to normalize
    
    Returns:
        Results with normalized scores
    """
    if not results:
        return results
    
    scores = [r.get(field, 0.0) for r in results]
    min_score = min(scores)
    max_score = max(scores)
    
    if max_score - min_score == 0:
        return results
    
    normalized = []
    for r in results:
        new_r = r.copy()
        new_r[field] = (new_r.get(field, 0.0) - min_score) / (max_score - min_score)
        normalized.append(new_r)
    
    return normalized


def _get_result_id(result: Dict[str, Any]) -> str:
    """
    Generate a unique identifier for a result
    Uses note_path and chunk_index if available, otherwise uses text hash
    """
    note_path = result.get("note_path", "")
    chunk_index = result.get("chunk_index", 0)
    
    if note_path and chunk_index is not None:
        return f"{note_path}:{chunk_index}"
    
    # Fallback to text content hash
    text = result.get("text", "")
    return f"hash:{hash(text)}"


class Fuser:
    """
    Generic fusion class with configurable strategies
    """
    
    def __init__(self, strategy: str = "rrf", k: float = 60.0):
        self.strategy = strategy
        self.k = k
        self.strategies = {
            "rrf": self.fuse_rrf,
            "sum": self.fuse_sum,
            "max": self.fuse_max,
            "rank": self.fuse_rank,
        }
    
    def fuse(
        self,
        result_lists: List[List[Dict[str, Any]]],
        weights: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Fuse result lists using configured strategy
        
        Args:
            result_lists: List of ranked result lists
            weights: Optional weights for each list
        
        Returns:
            Fused list
        """
        strategy_fn = self.strategies.get(self.strategy, self.fuse_rrf)
        return strategy_fn(result_lists, weights)
    
    def fuse_rrf(
        self,
        result_lists: List[List[Dict[str, Any]]],
        weights: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        """Fuse using RRF"""
        return reciprocal_rank_fusion(result_lists, weights, self.k)
    
    def fuse_sum(
        self,
        result_lists: List[List[Dict[str, Any]]],
        weights: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        """Fuse using sum"""
        return sum_fusion(result_lists, weights)
    
    def fuse_max(
        self,
        result_lists: List[List[Dict[str, Any]]],
        weights: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        """Fuse using max"""
        return max_fusion(result_lists)
    
    def fuse_rank(
        self,
        result_lists: List[List[Dict[str, Any]]],
        weights: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        """Fuse using rank fusion"""
        return rank_fusion(result_lists, self.k)
    
    def set_strategy(self, strategy: str) -> None:
        """Set fusion strategy"""
        self.strategy = strategy
    
    def set_k(self, k: float) -> None:
        """Set RRF k parameter"""
        self.k = k


def fuse_by_rag(
    rag_results: Dict[str, List[Dict[str, Any]]],
    weights: Optional[Dict[str, float]] = None,
    k: float = 60.0,
) -> List[Dict[str, Any]]:
    """
    Fuse results grouped by RAG
    
    Args:
        rag_results: Dictionary mapping RAG name to result list
        weights: Optional weights for each RAG
        k: RRF parameter
    
    Returns:
        Fused list
    """
    if weights is None:
        weights = {}
    
    # Convert to list of lists
    result_lists = []
    list_weights = []
    
    for rag_name, results in rag_results.items():
        result_lists.append(results)
        list_weights.append(weights.get(rag_name, 1.0))
    
    return reciprocal_rank_fusion(result_lists, list_weights, k)


def fuse_with_metadata(
    result_lists: List[List[Dict[str, Any]]],
    metadata_weights: Optional[List[Dict[str, float]]] = None,
    k: float = 60.0,
) -> List[Dict[str, Any]]:
    """
    Fuse results with additional metadata-based weighting
    
    Args:
        result_lists: List of result lists
        metadata_weights: Optional metadata-based weights
        k: RRF parameter
    
    Returns:
        Fused list with metadata
    """
    if not result_lists:
        return []
    
    # Simple RRF fusion first
    fused = reciprocal_rank_fusion(result_lists, k=k)
    
    # Apply metadata-based reweighting if provided
    if metadata_weights:
        for i, result_list in enumerate(result_lists):
            meta_weight = metadata_weights[i]
            for result in result_list:
                result_id = _get_result_id(result)
                # Find in fused and adjust
                for fused_result in fused:
                    if _get_result_id(fused_result) == result_id:
                        # Adjust score based on metadata
                        fused_result["score"] = fused_result.get("score", 0.0) * meta_weight
                        break
    
    # Re-sort
    fused.sort(key=lambda x: x.get("score", 0.0), reverse=True)
    
    return fused


class RRFConfig:
    """Configuration for RRF fusion"""
    
    def __init__(self):
        self.k = 60.0
        self.use_weights = True
        self.normalize_scores = True
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "k": self.k,
            "use_weights": self.use_weights,
            "normalize_scores": self.normalize_scores,
        }


def create_fuser(strategy: str = "rrf", k: float = 60.0) -> Fuser:
    """
    Factory function to create a fuser
    
    Args:
        strategy: Fusion strategy ('rrf', 'sum', 'max', 'rank')
        k: RRF parameter
    
    Returns:
        Configured Fuser instance
    """
    return Fuser(strategy=strategy, k=k)
