"""
Reranker module
Applies composite scoring to results for final ranking
"""
import yaml
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.retrieval.fusion import reciprocal_rank_fusion


logger = get_logger("reranker")


@dataclass
class ScoreComponents:
    """Components of a composite score"""
    vector_score: float = 0.0
    bm25_score: float = 0.0
    graph_score: float = 0.0
    rag_trust: float = 0.0
    importance: float = 0.0
    recency: float = 0.0
    feedback: float = 0.0
    user_bonus: float = 0.0
    wikilink_bonus: float = 0.0
    title_bonus: float = 0.0
    canonical_bonus: float = 0.0
    
    def to_dict(self) -> Dict[str, float]:
        return {
            "vector_score": self.vector_score,
            "bm25_score": self.bm25_score,
            "graph_score": self.graph_score,
            "rag_trust": self.rag_trust,
            "importance": self.importance,
            "recency": self.recency,
            "feedback": self.feedback,
            "user_bonus": self.user_bonus,
            "wikilink_bonus": self.wikilink_bonus,
            "title_bonus": self.title_bonus,
            "canonical_bonus": self.canonical_bonus,
        }


@dataclass
class RerankedResult:
    """Result after reranking"""
    result: Dict[str, Any]
    final_score: float
    components: ScoreComponents
    rank: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            **self.result,
            "final_score": self.final_score,
            "rank": self.rank,
            "score_components": self.components.to_dict(),
        }


@dataclass
class ScoringConfig:
    """Configuration for composite scoring"""
    weights: Dict[str, float] = field(default_factory=dict)
    normalization: Dict[str, Dict[str, float]] = field(default_factory=dict)
    bonuses: Dict[str, float] = field(default_factory=dict)
    penalties: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    thresholds: Dict[str, float] = field(default_factory=dict)
    
    @classmethod
    def from_yaml(cls, config_path: Optional[str] = None) -> "ScoringConfig":
        """Load from YAML file"""
        if config_path is None:
            config_path = "config/scoring.yaml"
        
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f) or {}
            
            scoring_config = config.get("scoring", {})
            
            return cls(
                weights=scoring_config.get("weights", {}),
                normalization=scoring_config.get("normalization", {}),
                bonuses=scoring_config.get("bonuses", {}),
                penalties=scoring_config.get("penalties", {}),
                thresholds=scoring_config.get("thresholds", {}),
            )
        except FileNotFoundError:
            logger.warning("Scoring config not found", path=config_path)
            return cls()


class ScoreCalculator:
    """
    Calculates composite scores for results
    """
    
    def __init__(self, config: Optional[ScoringConfig] = None):
        if config is None:
            config = ScoringConfig.from_yaml()
        self.config = config
        self.default_weights = {
            "vector_score": 0.35,
            "bm25_score": 0.15,
            "graph_score": 0.15,
            "rag_trust": 0.15,
            "importance": 0.10,
            "recency": 0.05,
            "feedback": 0.05,
        }
        self.weights = {**self.default_weights, **self.config.weights}
    
    def calculate_score(self, result: Dict[str, Any]) -> Tuple[float, ScoreComponents]:
        """
        Calculate composite score for a result
        
        Args:
            result: Result dictionary with various score fields
        
        Returns:
            Tuple of (final_score, ScoreComponents)
        """
        components = ScoreComponents()
        
        # Extract scores from result
        components.vector_score = result.get("vector_score", 0.0)
        components.bm25_score = result.get("bm25_score", 0.0)
        components.graph_score = result.get("graph_score", 0.0)
        
        # Extract metadata scores
        metadata = result.get("metadata", {})
        components.rag_trust = float(metadata.get("trust_score", 0.8))
        components.importance = float(metadata.get("importance_score", 0.5))
        components.recency = float(metadata.get("recency_score", 0.5))
        components.feedback = float(result.get("feedback_score", 0.5))
        
        # Apply bonuses
        components.user_bonus = self._calculate_user_bonus(result)
        components.wikilink_bonus = self._calculate_wikilink_bonus(result)
        components.title_bonus = self._calculate_title_bonus(result)
        components.canonical_bonus = self._calculate_canonical_bonus(result)
        
        # Normalize components
        components = self._normalize_components(components)
        
        # Calculate final score
        final_score = self._calculate_final_score(components)
        
        # Apply penalties
        final_score = self._apply_penalties(result, final_score)
        
        return final_score, components
    
    def _calculate_user_bonus(self, result: Dict[str, Any]) -> float:
        """Calculate bonus for USER_DATA base results"""
        rag_name = result.get("rag_name", "")
        if rag_name == "USER_DATA":
            return self.config.bonuses.get("user_rag_bonus", 0.1)
        return 0.0
    
    def _calculate_wikilink_bonus(self, result: Dict[str, Any]) -> float:
        """Calculate bonus for wikilink matches"""
        metadata = result.get("metadata", {})
        wikilinks = metadata.get("wikilinks", [])
        query = result.get("query", "")
        
        if not wikilinks or not query:
            return 0.0
        
        query_lower = query.lower()
        for link in wikilinks:
            if link.lower() in query_lower:
                return self.config.bonuses.get("wikilink_match_bonus", 0.2)
        
        return 0.0
    
    def _calculate_title_bonus(self, result: Dict[str, Any]) -> float:
        """Calculate bonus for title matches"""
        metadata = result.get("metadata", {})
        title = metadata.get("title", "").lower()
        query = result.get("query", "").lower()
        
        if query in title:
            return self.config.bonuses.get("title_match_bonus", 0.15)
        return 0.0
    
    def _calculate_canonical_bonus(self, result: Dict[str, Any]) -> float:
        """Calculate bonus for canonical status"""
        metadata = result.get("metadata", {})
        status = metadata.get("status", "").lower()
        
        if status == "canonical":
            return self.config.bonuses.get("canonical_bonus", 0.1)
        return 0.0
    
    def _normalize_components(self, components: ScoreComponents) -> ScoreComponents:
        """Normalize score components"""
        # Vector and BM25 are already normalized (0-1)
        # Normalize other components based on config
        
        # RAG trust is already 0-1
        # Importance is already 0-1
        # Recency is already 0-1
        # Feedback is already 0-1
        
        return components
    
    def _calculate_final_score(self, components: ScoreComponents) -> float:
        """Calculate final composite score"""
        score = 0.0
        
        # Base scores
        score += components.vector_score * self.weights.get("vector_score", 0.35)
        score += components.bm25_score * self.weights.get("bm25_score", 0.15)
        score += components.graph_score * self.weights.get("graph_score", 0.15)
        score += components.rag_trust * self.weights.get("rag_trust", 0.15)
        score += components.importance * self.weights.get("importance", 0.10)
        score += components.recency * self.weights.get("recency", 0.05)
        score += components.feedback * self.weights.get("feedback", 0.05)
        
        # Bonuses
        score += components.user_bonus
        score += components.wikilink_bonus
        score += components.title_bonus
        score += components.canonical_bonus
        
        return min(score, 1.0)  # Cap at 1.0
    
    def _apply_penalties(self, result: Dict[str, Any], score: float) -> float:
        """Apply penalties to score"""
        # Long document penalty
        text = result.get("text", "")
        if self.config.penalties.get("long_document_penalty", {}).get("enabled", True):
            threshold = self.config.penalties["long_document_penalty"].get("threshold_chars", 2000)
            penalty = self.config.penalties["long_document_penalty"].get("penalty", 0.05)
            if len(text) > threshold:
                score *= (1.0 - penalty)
        
        # Short document penalty
        if self.config.penalties.get("short_document_penalty", {}).get("enabled", True):
            threshold = self.config.penalties["short_document_penalty"].get("threshold_chars", 50)
            penalty = self.config.penalties["short_document_penalty"].get("penalty", 0.05)
            if len(text) < threshold:
                score *= (1.0 - penalty)
        
        return max(score, 0.0)  # Ensure non-negative
    
    def rank_results(
        self,
        results: List[Dict[str, Any]],
        query: Optional[str] = None,
    ) -> List[RerankedResult]:
        """
        Rank a list of results using composite scoring
        
        Args:
            results: List of result dictionaries
            query: Optional query for bonus calculations
        
        Returns:
            List of RerankedResult with scores
        """
        # Add query to each result for bonus calculations
        if query:
            for r in results:
                r["query"] = query
        
        # Calculate scores
        scored_results = []
        for result in results:
            final_score, components = self.calculate_score(result)
            scored_results.append(RerankedResult(
                result=result,
                final_score=final_score,
                components=components,
            ))
        
        # Sort by final score
        scored_results.sort(key=lambda x: x.final_score, reverse=True)
        
        # Assign ranks
        for i, sr in enumerate(scored_results):
            sr.rank = i + 1
        
        return scored_results


class CompositeReranker:
    """
    Reranker that combines multiple ranking strategies
    """
    
    def __init__(self, score_calculator: Optional[ScoreCalculator] = None):
        self.score_calculator = score_calculator or ScoreCalculator()
    
    def rerank(
        self,
        results: List[Dict[str, Any]],
        query: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> List[RerankedResult]:
        """
        Rerank results using composite scoring
        
        Args:
            results: List of results to rerank
            query: Optional query
            top_k: Number of results to return (None for all)
        
        Returns:
            Reranked results
        """
        ranked = self.score_calculator.rank_results(results, query)
        
        if top_k is not None:
            ranked = ranked[:top_k]
        
        return ranked
    
    def rerank_by_rag(
        self,
        rag_results: Dict[str, List[Dict[str, Any]]],
        query: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> List[RerankedResult]:
        """
        Rerank results grouped by RAG
        
        Args:
            rag_results: Dictionary of RAG name to result list
            query: Optional query
            top_k: Number of results to return
        
        Returns:
            Reranked results
        """
        all_results = []
        for results in rag_results.values():
            all_results.extend(results)
        
        return self.rerank(all_results, query, top_k)
    
    def rerank_with_fusion(
        self,
        result_lists: List[List[Dict[str, Any]]],
        query: Optional[str] = None,
        top_k: Optional[int] = None,
        fusion_k: float = 60.0,
    ) -> List[RerankedResult]:
        """
        Rerank with RRF fusion followed by composite scoring
        
        Args:
            result_lists: List of result lists from different sources
            query: Optional query
            top_k: Number of results to return
            fusion_k: RRF k parameter
        
        Returns:
            Reranked results
        """
        # First fuse using RRF
        fused = reciprocal_rank_fusion(result_lists, k=fusion_k)
        
        # Then rerank with composite scoring
        return self.rerank(fused, query, top_k)
    
    def get_top_results(
        self,
        results: List[RerankedResult],
        top_k: int = 10,
    ) -> List[RerankedResult]:
        """Get top K results"""
        return results[:top_k]
    
    def filter_by_score(
        self,
        results: List[RerankedResult],
        min_score: float = 0.1,
    ) -> List[RerankedResult]:
        """Filter results by minimum score"""
        return [r for r in results if r.final_score >= min_score]
    
    def filter_duplicates(
        self,
        results: List[RerankedResult],
    ) -> List[RerankedResult]:
        """Filter out duplicate results"""
        seen = set()
        unique = []
        for r in results:
            key = (r.result.get("note_path"), r.result.get("chunk_index"))
            if key not in seen:
                seen.add(key)
                unique.append(r)
        return unique


class DynamicReranker:
    """
    Reranker that adjusts weights based on query type
    """
    
    def __init__(self):
        self.base_reranker = CompositeReranker()
        self.weights_presets = {
            "specific": {
                "vector_score": 0.30,
                "bm25_score": 0.25,
                "graph_score": 0.15,
                "rag_trust": 0.15,
                "importance": 0.10,
                "recency": 0.05,
            },
            "broad": {
                "vector_score": 0.40,
                "bm25_score": 0.10,
                "graph_score": 0.20,
                "rag_trust": 0.15,
                "importance": 0.10,
                "recency": 0.05,
            },
            "technical": {
                "vector_score": 0.35,
                "bm25_score": 0.20,
                "graph_score": 0.10,
                "rag_trust": 0.20,
                "importance": 0.10,
                "recency": 0.05,
            },
        }
    
    def rerank(
        self,
        results: List[Dict[str, Any]],
        query: Optional[str] = None,
        query_type: Optional[str] = None,
        **kwargs,
    ) -> List[RerankedResult]:
        """
        Rerank with dynamic weights based on query type
        
        Args:
            results: Results to rerank
            query: Query text
            query_type: Type of query ('specific', 'broad', 'technical')
            kwargs: Additional arguments
        
        Returns:
            Reranked results
        """
        # Detect query type if not provided
        if query_type is None and query:
            query_type = self._detect_query_type(query)
        
        # Apply weights preset if available
        if query_type and query_type in self.weights_presets:
            weights = self.weights_presets[query_type]
            self.base_reranker.score_calculator.weights.update(weights)
        
        return self.base_reranker.rerank(results, query, **kwargs)
    
    def _detect_query_type(self, query: str) -> str:
        """Detect query type from text"""
        query_lower = query.lower()
        
        # Check for specific query indicators
        specific_keywords = ["how to", "what is", "define", "explain", "tell me about"]
        for kw in specific_keywords:
            if kw in query_lower:
                return "specific"
        
        # Check for broad query indicators
        broad_keywords = ["overview", "summary", "comparison", "vs", "versus"]
        for kw in broad_keywords:
            if kw in query_lower:
                return "broad"
        
        # Check for technical query indicators
        technical_keywords = ["code", "implementation", "algorithm", "api", "library"]
        for kw in technical_keywords:
            if kw in query_lower:
                return "technical"
        
        return "specific"  # Default


def create_reranker(config_path: Optional[str] = None) -> CompositeReranker:
    """
    Factory function to create a reranker
    
    Args:
        config_path: Path to scoring config YAML
    
    Returns:
        Configured CompositeReranker
    """
    if config_path is None:
        settings = get_settings()
        config_path = settings.scoring if hasattr(settings, 'scoring') else None
    
    config = ScoringConfig.from_yaml(config_path)
    score_calculator = ScoreCalculator(config)
    return CompositeReranker(score_calculator)
