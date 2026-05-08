"""
Graph Retriever module
Retrieves notes based on graph exploration and connections
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.retrieval.hybrid_retriever import HybridResult
from .graph import ObsidianGraph, GraphExplorer
from .vault import ObsidianVault, NoteInfo
from app.indexing.markdown_parser import parse_note


logger = get_logger("graph_retriever")


@dataclass
class GraphRetrievalResult:
    """Result from graph-based retrieval"""
    path: Path
    title: str
    domain: Optional[str]
    trust_score: float
    importance_score: float
    graph_score: float
    distance: int  # BFS distance from source
    connections: List[Path]  # Related notes found
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": str(self.path),
            "title": self.title,
            "domain": self.domain,
            "trust_score": self.trust_score,
            "importance_score": self.importance_score,
            "graph_score": self.graph_score,
            "distance": self.distance,
            "connections": [str(p) for p in self.connections],
            "metadata": self.metadata,
        }


class GraphRetriever:
    """
    Retrieves notes based on graph exploration and connections
    """
    
    def __init__(
        self,
        graph: Optional[ObsidianGraph] = None,
        vault: Optional[ObsidianVault] = None,
    ):
        self.settings = get_settings()
        self.graph = graph or ObsidianGraph()
        self.vault = vault or ObsidianVault()
        self.explorer = GraphExplorer(self.graph)
    
    def retrieve_from_graph(
        self,
        query: str,
        result_paths: List[Path],
        max_depth: int = 2,
        max_nodes: int = 25,
        min_graph_score: float = 0.1,
    ) -> List[GraphRetrievalResult]:
        """
        Retrieve additional context from graph exploration
        
        Args:
            query: The original query
            result_paths: Initial result paths from vector/BM25 search
            max_depth: Maximum BFS depth
            max_nodes: Maximum number of nodes to return
            min_graph_score: Minimum graph score threshold
        
        Returns:
            List of GraphRetrievalResult
        """
        # Explore graph from result paths
        graph_paths = self.explorer.explore_from_results(
            result_paths, max_depth, max_nodes
        )
        
        results = []
        for path in graph_paths:
            # Skip if already in results
            if path in result_paths:
                continue
            
            # Calculate graph score
            graph_score = self._calculate_graph_score(path, result_paths)
            
            if graph_score < min_graph_score:
                continue
            
            # Get node info
            node_id = str(path.relative_to(self.graph.vault_path))
            node_info = self.graph.get_node_info(node_id)
            
            if not node_info:
                continue
            
            # Get connections
            connections = self._get_connections(path)
            
            result = GraphRetrievalResult(
                path=path,
                title=node_info.get("title", ""),
                domain=node_info.get("domain", ""),
                trust_score=float(node_info.get("trust_score", 0.8)),
                importance_score=float(node_info.get("importance_score", 0.5)),
                graph_score=graph_score,
                distance=self._calculate_distance(path, result_paths),
                connections=connections,
                metadata=node_info,
            )
            results.append(result)
        
        # Sort by graph score
        results.sort(key=lambda x: x.graph_score, reverse=True)
        
        return results
    
    def _calculate_graph_score(
        self,
        path: Path,
        result_paths: List[Path],
    ) -> float:
        """Calculate graph score for a path"""
        node_id = str(path.relative_to(self.graph.vault_path))
        
        # Base score from centrality
        centrality = self.graph.get_centrality(node_id, "degree")
        
        # Calculate proximity to result nodes
        proximity_scores = []
        for result_path in result_paths:
            result_id = str(result_path.relative_to(self.graph.vault_path))
            path_length = self._get_path_length(node_id, result_id)
            if path_length > 0:
                proximity = 1.0 / path_length
                proximity_scores.append(proximity)
        
        # Average proximity
        avg_proximity = sum(proximity_scores) / len(proximity_scores) if proximity_scores else 0.0
        
        # Get node importance
        node_info = self.graph.get_node_info(node_id)
        importance = float(node_info.get("importance_score", 0.5)) if node_info else 0.5
        trust = float(node_info.get("trust_score", 0.8)) if node_info else 0.8
        
        # Combine scores
        return (centrality * 0.3) + (avg_proximity * 0.4) + (importance * 0.2) + (trust * 0.1)
    
    def _calculate_distance(self, path: Path, result_paths: List[Path]) -> int:
        """Calculate minimum distance from result paths"""
        node_id = str(path.relative_to(self.graph.vault_path))
        
        min_distance = float('inf')
        for result_path in result_paths:
            result_id = str(result_path.relative_to(self.graph.vault_path))
            path_length = self._get_path_length(node_id, result_id)
            if path_length > 0 and path_length < min_distance:
                min_distance = path_length
        
        return int(min_distance) if min_distance != float('inf') else 0
    
    def _get_path_length(self, source_id: str, target_id: str) -> int:
        """Get path length between two nodes"""
        path = self.graph.get_shortest_path(source_id, target_id)
        return len(path) if path else 0
    
    def _get_connections(self, path: Path) -> List[Path]:
        """Get connected notes for a path"""
        node_id = str(path.relative_to(self.graph.vault_path))
        neighbors = self.graph.get_neighbors(node_id, direction="both")
        
        connections = []
        for neighbor_id in neighbors:
            neighbor_path = self.graph.vault_path / neighbor_id
            if neighbor_path.exists():
                connections.append(neighbor_path)
        
        return connections
    
    def retrieve_related(
        self,
        note_path: Path,
        max_depth: int = 2,
        max_nodes: int = 20,
    ) -> List[GraphRetrievalResult]:
        """
        Retrieve notes related to a specific note via graph connections
        
        Args:
            note_path: Path to the source note
            max_depth: Maximum BFS depth
            max_nodes: Maximum number of nodes to return
        
        Returns:
            List of related GraphRetrievalResult
        """
        related_paths = self.explorer.get_related_notes(
            note_path, max_depth, max_nodes
        )
        
        results = []
        for path in related_paths:
            if path == note_path:
                continue
            
            node_id = str(path.relative_to(self.graph.vault_path))
            node_info = self.graph.get_node_info(node_id)
            
            if not node_info:
                continue
            
            result = GraphRetrievalResult(
                path=path,
                title=node_info.get("title", ""),
                domain=node_info.get("domain", ""),
                trust_score=float(node_info.get("trust_score", 0.8)),
                importance_score=float(node_info.get("importance_score", 0.5)),
                graph_score=self.graph.get_centrality(node_id, "degree"),
                distance=1,  # Direct connection
                connections=[note_path],
                metadata=node_info,
            )
            results.append(result)
        
        # Sort by combined score
        results.sort(
            key=lambda x: (x.graph_score * x.importance_score * x.trust_score),
            reverse=True
        )
        
        return results
    
    def retrieve_by_wikilink(
        self,
        wikilink: str,
        max_depth: int = 2,
        max_nodes: int = 20,
    ) -> List[GraphRetrievalResult]:
        """
        Retrieve notes by following a wikilink
        
        Args:
            wikilink: Wikilink to follow
            max_depth: Maximum BFS depth
            max_nodes: Maximum number of nodes to return
        
        Returns:
            List of GraphRetrievalResult
        """
        # Find notes that contain this wikilink
        notes_with_link = self.vault.get_notes_by_wikilink(wikilink)
        
        if not notes_with_link:
            return []
        
        # Start from these notes
        start_paths = [Path(ni.path) for ni in notes_with_link]
        
        # Explore graph
        graph_paths = self.explorer.explore_from_results(
            start_paths, max_depth, max_nodes
        )
        
        results = []
        for path in graph_paths:
            node_id = str(path.relative_to(self.graph.vault_path))
            node_info = self.graph.get_node_info(node_id)
            
            if not node_info:
                continue
            
            result = GraphRetrievalResult(
                path=path,
                title=node_info.get("title", ""),
                domain=node_info.get("domain", ""),
                trust_score=float(node_info.get("trust_score", 0.8)),
                importance_score=float(node_info.get("importance_score", 0.5)),
                graph_score=self.graph.get_centrality(node_id, "degree"),
                distance=0,  # Starting point
                connections=start_paths,
                metadata=node_info,
            )
            results.append(result)
        
        return results
    
    def get_graph_context_for_results(
        self,
        results: List[HybridResult],
        query: str,
        max_depth: int = 2,
        max_nodes: int = 25,
    ) -> List[GraphRetrievalResult]:
        """
        Get graph context for a list of retrieval results
        
        Args:
            results: List of HybridResult from retrieval
            query: The original query
            max_depth: Maximum BFS depth
            max_nodes: Maximum number of nodes to return
        
        Returns:
            List of GraphRetrievalResult with graph context
        """
        # Convert results to paths
        result_paths = []
        for r in results:
            if r.note_path:
                path = Path(r.note_path)
                if path.exists():
                    result_paths.append(path)
        
        # Retrieve from graph
        return self.retrieve_from_graph(
            query=query,
            result_paths=result_paths,
            max_depth=max_depth,
            max_nodes=max_nodes,
        )
    
    def combine_with_retrieval(
        self,
        retrieval_results: List[HybridResult],
        query: str,
        graph_weight: float = 0.15,
        max_depth: int = 2,
        max_nodes: int = 25,
    ) -> List[Dict[str, Any]]:
        """
        Combine retrieval results with graph exploration
        
        Args:
            retrieval_results: Results from vector/BM25 retrieval
            query: The original query
            graph_weight: Weight for graph score in final ranking
            max_depth: Maximum BFS depth
            max_nodes: Maximum number of nodes to return
        
        Returns:
            Combined and reranked results
        """
        # Get graph context
        graph_results = self.get_graph_context_for_results(
            retrieval_results, query, max_depth, max_nodes
        )
        
        # Convert retrieval results to dict
        retrieval_dicts = [r.to_dict() for r in retrieval_results]
        
        # Convert graph results to dict
        graph_dicts = []
        for gr in graph_results:
            graph_dicts.append({
                "text": f"[Graphe] {gr.title}",
                "path": str(gr.path),
                "note_path": str(gr.path),
                "chunk_index": 0,
                "vector_score": 0.0,
                "bm25_score": 0.0,
                "graph_score": gr.graph_score,
                "combined_score": gr.graph_score,
                "metadata": {
                    "title": gr.title,
                    "domain": gr.domain,
                    "trust_score": gr.trust_score,
                    "importance_score": gr.importance_score,
                    "graph_distance": gr.distance,
                },
                "rag_name": "GRAPH",
            })
        
        # Combine results
        all_results = retrieval_dicts + graph_dicts
        
        # Deduplicate by path
        seen_paths = set()
        deduped = []
        for r in all_results:
            path = r.get("path", "")
            if path not in seen_paths:
                seen_paths.add(path)
                deduped.append(r)
        
        # Rerank with graph score
        for r in deduped:
            if "graph_score" not in r:
                r["graph_score"] = 0.0
            
            # Calculate combined score with graph weight
            combined = (
                r.get("combined_score", 0.0) * (1.0 - graph_weight) +
                r.get("graph_score", 0.0) * graph_weight
            )
            r["final_score"] = combined
        
        # Sort by final score
        deduped.sort(key=lambda x: x.get("final_score", 0.0), reverse=True)
        
        return deduped
    
    def get_graph_score_for_result(
        self,
        result: HybridResult,
        all_results: List[HybridResult],
    ) -> float:
        """
        Calculate graph score for a specific retrieval result
        
        Args:
            result: The result to score
            all_results: All retrieval results (for context)
        
        Returns:
            Graph score for the result
        """
        path = Path(result.note_path) if result.note_path else None
        if not path or not path.exists():
            return 0.0
        
        # Get node info
        node_id = str(path.relative_to(self.graph.vault_path))
        node_info = self.graph.get_node_info(node_id)
        
        if not node_info:
            return 0.0
        
        # Calculate centrality
        centrality = self.graph.get_centrality(node_id)
        
        # Calculate connections to other results
        connection_score = self._calculate_connection_score(path, all_results)
        
        # Combine scores
        importance = float(node_info.get("importance_score", 0.5))
        trust = float(node_info.get("trust_score", 0.8))
        
        return (centrality * 0.4) + (connection_score * 0.3) + (importance * 0.2) + (trust * 0.1)
    
    def _calculate_connection_score(
        self,
        path: Path,
        results: List[HybridResult],
    ) -> float:
        """Calculate how well connected a note is to other results"""
        node_id = str(path.relative_to(self.graph.vault_path))
        
        connection_count = 0
        for result in results:
            if result.note_path and result.note_path != str(path):
                result_path = Path(result.note_path)
                if result_path.exists():
                    result_id = str(result_path.relative_to(self.graph.vault_path))
                    if self.graph.has_edge(node_id, result_id) or self.graph.has_edge(result_id, node_id):
                        connection_count += 1
        
        # Normalize by number of results
        if results:
            return connection_count / len(results)
        return 0.0


class GraphScoringIntegrator:
    """
    Integrates graph scores into retrieval results
    """
    
    def __init__(self, graph_retriever: Optional[GraphRetriever] = None):
        self.graph_retriever = graph_retriever or GraphRetriever()
    
    def add_graph_scores(
        self,
        results: List[HybridResult],
        query: str,
    ) -> List[HybridResult]:
        """
        Add graph scores to retrieval results
        
        Args:
            results: List of HybridResult
            query: The original query
        
        Returns:
            Results with graph_score added
        """
        for result in results:
            if result.note_path:
                path = Path(result.note_path)
                if path.exists():
                    graph_score = self.graph_retriever.get_graph_score_for_result(
                        result, results
                    )
                    result.metadata["graph_score"] = graph_score
        
        return results
    
    def rerank_with_graph(
        self,
        results: List[HybridResult],
        query: str,
        graph_weight: float = 0.15,
    ) -> List[HybridResult]:
        """
        Rerank results incorporating graph scores
        
        Args:
            results: List of HybridResult
            query: The original query
            graph_weight: Weight for graph score
        
        Returns:
            Reranked results
        """
        # Add graph scores
        results = self.add_graph_scores(results, query)
        
        # Rerank
        for result in results:
            graph_score = result.metadata.get("graph_score", 0.0)
            # Adjust combined score with graph component
            result.combined_score = (
                result.combined_score * (1.0 - graph_weight) +
                graph_score * graph_weight
            )
        
        # Sort by new combined score
        results.sort(key=lambda x: x.combined_score, reverse=True)
        
        return results


def create_graph_retriever() -> GraphRetriever:
    """Factory function to create a graph retriever"""
    return GraphRetriever()
