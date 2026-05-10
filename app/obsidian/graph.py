"""
Graph module
Builds and explores the Obsidian wikilink graph
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union
from collections import defaultdict, deque

import networkx as nx

# Optional import for visualization
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.indexing.markdown_parser import parse_note, extract_wikilinks
from .wikilinks import WikilinkResolver, Wikilink


logger = get_logger("graph")


@dataclass
class GraphStats:
    """Statistics about the knowledge graph"""
    nodes: int = 0
    edges: int = 0
    density: float = 0.0
    average_degree: float = 0.0
    connected_components: int = 0
    largest_component_size: int = 0
    isolated_nodes: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": self.nodes,
            "edges": self.edges,
            "density": self.density,
            "average_degree": self.average_degree,
            "connected_components": self.connected_components,
            "largest_component_size": self.largest_component_size,
            "isolated_nodes": self.isolated_nodes,
        }


@dataclass
class GraphNode:
    """Represents a node in the knowledge graph"""
    path: Path
    title: str
    domain: Optional[str] = None
    trust_score: float = 0.8
    importance_score: float = 0.5
    in_degree: int = 0
    out_degree: int = 0
    centrality: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": str(self.path),
            "title": self.title,
            "domain": self.domain,
            "trust_score": self.trust_score,
            "importance_score": self.importance_score,
            "in_degree": self.in_degree,
            "out_degree": self.out_degree,
            "centrality": self.centrality,
        }


@dataclass
class GraphEdge:
    """Represents an edge in the knowledge graph"""
    source: Path
    target: Path
    weight: float = 1.0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": str(self.source),
            "target": str(self.target),
            "weight": self.weight,
        }


class ObsidianGraph:
    """
    Builds and manages the Obsidian wikilink graph
    """
    
    def __init__(self, vault_path: Optional[Union[Path, str]] = None):
        self.settings = get_settings()
        self.vault_path = Path(vault_path) if vault_path else Path(self.settings.vault.path)
        self.auto_generated_path = Path(self.settings.vault.auto_generated_path)
        
        # NetworkX graph
        self.graph: nx.DiGraph = nx.DiGraph()
        
        # Node metadata
        self.node_metadata: Dict[str, Dict[str, Any]] = {}
        
        # Edge weights
        self.edge_weights: Dict[Tuple[str, str], float] = {}
        
        # Build the graph
        self._build()
    
    def _build(self) -> None:
        """Build the graph from the vault"""
        logger.info("Building Obsidian graph", vault=str(self.vault_path))
        
        # Clear existing graph
        self.graph.clear()
        self.node_metadata.clear()
        self.edge_weights.clear()
        
        # Find all markdown files
        md_files = list(self.vault_path.rglob("*.md"))
        
        # Exclude auto-generated
        auto_gen_str = str(self.auto_generated_path)
        md_files = [f for f in md_files if auto_gen_str not in str(f)]
        
        # Add nodes
        for md_file in md_files:
            self._add_node(md_file)
        
        # Add edges based on wikilinks
        for md_file in md_files:
            self._add_edges(md_file)
        
        logger.info("Graph built", nodes=self.graph.number_of_nodes(), edges=self.graph.number_of_edges())
    
    def _add_node(self, path: Path) -> None:
        """Add a node to the graph"""
        try:
            # Parse note to get metadata
            parsed = parse_note(path)
            
            # Get node ID (relative path)
            node_id = str(path.relative_to(self.vault_path))
            
            # Add node with metadata
            self.graph.add_node(node_id)
            
            # Store metadata
            self.node_metadata[node_id] = {
                "path": str(path),
                "title": parsed.title,
                "domain": parsed.domain,
                "trust_score": parsed.trust_score,
                "importance_score": parsed.importance_score,
                "recency_score": parsed.recency_score,
                "tags": parsed.tags,
                "wikilinks": parsed.wikilinks,
            }
        except Exception as e:
            logger.debug("Failed to add node", path=str(path), error=str(e))
    
    def _add_edges(self, source_path: Path) -> None:
        """Add edges from a note's wikilinks"""
        try:
            parsed = parse_note(source_path)
            source_id = str(source_path.relative_to(self.vault_path))
            
            # Get wikilinks
            wikilinks = parsed.wikilinks
            
            # Resolve each wikilink
            resolver = WikilinkResolver(self.vault_path)
            
            for link in wikilinks:
                wikilink = Wikilink(target=link)
                resolution = resolver.resolve_wikilink(wikilink, source_path)
                
                if resolution.resolved_path and resolution.resolved_path.exists():
                    target_id = str(resolution.resolved_path.relative_to(self.vault_path))
                    
                    # Add edge if source != target
                    if source_id != target_id:
                        self.graph.add_edge(source_id, target_id)
                        
                        # Calculate edge weight based on source importance
                        source_meta = self.node_metadata.get(source_id, {})
                        source_importance = source_meta.get("importance_score", 0.5)
                        self.edge_weights[(source_id, target_id)] = source_importance
        except Exception as e:
            logger.debug("Failed to add edges", path=str(source_path), error=str(e))
    
    def refresh(self) -> None:
        """Refresh the graph (rebuild from vault)"""
        self._build()
    
    def get_stats(self) -> GraphStats:
        """Get graph statistics"""
        try:
            density = nx.density(self.graph)
        except:
            density = 0.0
        
        try:
            degrees = [d for _, d in self.graph.degree()]
            average_degree = sum(degrees) / len(degrees) if degrees else 0.0
        except:
            average_degree = 0.0
        
        # Connected components
        try:
            connected_components = list(nx.strongly_connected_components(self.graph))
            num_components = len(connected_components)
            largest_size = max(len(c) for c in connected_components) if connected_components else 0
        except:
            num_components = 0
            largest_size = 0
        
        # Isolated nodes
        isolated_nodes = len(list(nx.isolates(self.graph)))
        
        return GraphStats(
            nodes=self.graph.number_of_nodes(),
            edges=self.graph.number_of_edges(),
            density=density,
            average_degree=average_degree,
            connected_components=num_components,
            largest_component_size=largest_size,
            isolated_nodes=isolated_nodes,
        )
    
    def explore_bfs(
        self,
        start_nodes: List[str],
        max_depth: int = 2,
        max_nodes: int = 25,
    ) -> List[str]:
        """
        Explore the graph using BFS from start nodes
        
        Args:
            start_nodes: List of node IDs to start from
            max_depth: Maximum depth to explore
            max_nodes: Maximum number of nodes to return
        
        Returns:
            List of node IDs found
        """
        visited: Set[str] = set()
        result: List[str] = []
        queue = deque([(node, 0) for node in start_nodes if node in self.graph])
        
        while queue and len(result) < max_nodes:
            node, depth = queue.popleft()
            
            if node in visited or depth > max_depth:
                continue
            
            visited.add(node)
            result.append(node)
            
            if depth < max_depth:
                for neighbor in self.graph.neighbors(node):
                    if neighbor not in visited:
                        queue.append((neighbor, depth + 1))
        
        return result
    
    def explore_bfs_from_notes(
        self,
        note_paths: List[Path],
        max_depth: int = 2,
        max_nodes: int = 25,
    ) -> List[Path]:
        """
        Explore the graph using BFS from specific note paths
        
        Args:
            note_paths: List of note Paths to start from
            max_depth: Maximum depth to explore
            max_nodes: Maximum number of nodes to return
        
        Returns:
            List of Path objects found
        """
        # Convert paths to node IDs
        start_nodes = []
        for path in note_paths:
            node_id = str(path.relative_to(self.vault_path))
            start_nodes.append(node_id)
        
        # Explore
        node_ids = self.explore_bfs(start_nodes, max_depth, max_nodes)
        
        # Convert back to Paths
        result = []
        for node_id in node_ids:
            path = self.vault_path / node_id
            if path.exists():
                result.append(path)
        
        return result
    
    def get_neighbors(
        self,
        node_id: str,
        direction: str = "both",
    ) -> List[str]:
        """
        Get neighbors of a node
        
        Args:
            node_id: Node ID
            direction: Direction ('in', 'out', 'both')
        
        Returns:
            List of neighbor node IDs
        """
        neighbors = []
        
        if direction in ["out", "both"]:
            neighbors.extend(self.graph.successors(node_id))
        
        if direction in ["in", "both"]:
            neighbors.extend(self.graph.predecessors(node_id))
        
        return list(set(neighbors))
    
    def get_shortest_path(
        self,
        source_id: str,
        target_id: str,
    ) -> Optional[List[str]]:
        """
        Get shortest path between two nodes
        
        Args:
            source_id: Source node ID
            target_id: Target node ID
        
        Returns:
            List of node IDs in the path, or None if no path exists
        """
        try:
            path = nx.shortest_path(self.graph, source_id, target_id)
            return list(path)
        except nx.NetworkXNoPath:
            return None
    
    def get_node_info(self, node_id: str) -> Optional[Dict[str, Any]]:
        """Get information about a node"""
        return self.node_metadata.get(node_id)
    
    def get_node_degree(self, node_id: str) -> Dict[str, int]:
        """Get in-degree and out-degree for a node"""
        return {
            "in_degree": self.graph.in_degree(node_id),
            "out_degree": self.graph.out_degree(node_id),
            "total_degree": self.graph.degree(node_id),
        }
    
    def get_centrality(
        self,
        node_id: str,
        centrality_type: str = "degree",
    ) -> float:
        """
        Get centrality measure for a node
        
        Args:
            node_id: Node ID
            centrality_type: Type of centrality ('degree', 'betweenness', 'closeness', 'pagerank')
        
        Returns:
            Centrality value
        """
        centrality_functions = {
            "degree": nx.degree_centrality,
            "betweenness": nx.betweenness_centrality,
            "closeness": nx.closeness_centrality,
            "pagerank": nx.pagerank,
        }
        
        func = centrality_functions.get(centrality_type)
        if func is None:
            return 0.0
        
        try:
            centrality = func(self.graph)
            return centrality.get(node_id, 0.0)
        except:
            return 0.0
    
    def get_top_nodes(
        self,
        measure: str = "degree",
        top_k: int = 10,
    ) -> List[Tuple[str, float]]:
        """
        Get top K nodes by a measure
        
        Args:
            measure: Measure to use ('degree', 'betweenness', 'closeness', 'importance')
            top_k: Number of nodes to return
        
        Returns:
            List of (node_id, value) tuples
        """
        if measure == "importance":
            # Use importance_score from metadata
            scored_nodes = []
            for node_id, meta in self.node_metadata.items():
                importance = meta.get("importance_score", 0.5)
                trust = meta.get("trust_score", 0.8)
                combined = importance * trust
                scored_nodes.append((node_id, combined))
            scored_nodes.sort(key=lambda x: x[1], reverse=True)
            return scored_nodes[:top_k]
        
        # Network-based measures
        try:
            if measure == "degree":
                degrees = nx.degree_centrality(self.graph)
            elif measure == "betweenness":
                degrees = nx.betweenness_centrality(self.graph)
            elif measure == "closeness":
                degrees = nx.closeness_centrality(self.graph)
            elif measure == "pagerank":
                degrees = nx.pagerank(self.graph)
            else:
                return []
            
            scored_nodes = list(degrees.items())
            scored_nodes.sort(key=lambda x: x[1], reverse=True)
            return scored_nodes[:top_k]
        except:
            return []
    
    def get_graph_score(
        self,
        node_id: str,
        target_node_id: Optional[str] = None,
    ) -> float:
        """
        Calculate graph-based score for a node
        
        Args:
            node_id: Node ID
            target_node_id: Optional target node for proximity scoring
        
        Returns:
            Graph score (0-1)
        """
        if node_id not in self.graph:
            return 0.0
        
        # Base score based on centrality
        centrality = self.get_centrality(node_id, "degree")
        
        # If target provided, add proximity score
        if target_node_id and target_node_id in self.graph:
            path = self.get_shortest_path(node_id, target_node_id)
            if path:
                # Shorter path = higher score
                path_length = len(path)
                proximity = 1.0 / path_length
                return (centrality * 0.5) + (proximity * 0.5)
        
        return centrality
    
    def visualize(
        self,
        output_path: Optional[Path] = None,
        show: bool = False,
    ) -> None:
        """
        Visualize the graph using matplotlib
        
        Args:
            output_path: Path to save the visualization
            show: Whether to display the graph
        """
        if not HAS_MATPLOTLIB:
            logger.warning("Matplotlib not available, cannot visualize graph")
            return
        
        try:
            plt.figure(figsize=(12, 12))
            
            # Get positions
            pos = nx.spring_layout(self.graph, k=0.5, iterations=50)
            
            # Draw nodes
            node_colors = []
            node_labels = {}
            
            for node in self.graph.nodes():
                meta = self.node_metadata.get(node, {})
                domain = meta.get("domain", "")
                
                # Color by base
                base_colors = {
                    "USER_DATA": "#4CAF50",
                    "BASE_1": "#FF5722",
                    "BASE_2": "#9C27B0",
                    "BASE_3": "#2196F3",
                    "BASE_4": "#607D8B",
                }
                color = base_colors.get(domain, "#9E9E9E")
                node_colors.append(color)
                
                # Use title for label (shortened)
                title = meta.get("title", node)
                if len(title) > 20:
                    title = title[:17] + "..."
                node_labels[node] = title
            
            nx.draw(
                self.graph,
                pos,
                with_labels=True,
                labels=node_labels,
                node_color=node_colors,
                node_size=500,
                font_size=8,
                edge_color="#B0BEC5",
                width=0.5,
            )
            
            plt.title("Obsidian Knowledge Graph")
            
            if output_path:
                plt.savefig(output_path, dpi=300, bbox_inches="tight")
            
            if show:
                plt.show()
            
            plt.close()
            
        except ImportError:
            logger.warning("Matplotlib not available, cannot visualize graph")
        except Exception as e:
            logger.error("Failed to visualize graph", error=str(e))
    
    def export_graphml(self, output_path: Path) -> None:
        """Export graph to GraphML format"""
        nx.write_graphml(self.graph, str(output_path))
    
    def export_json(self, output_path: Path) -> None:
        """Export graph to JSON"""
        import json
        
        data = {
            "nodes": {},
            "edges": [],
        }
        
        for node in self.graph.nodes():
            data["nodes"][node] = self.node_metadata.get(node, {})
        
        for source, target in self.graph.edges():
            data["edges"].append({
                "source": source,
                "target": target,
                "weight": self.edge_weights.get((source, target), 1.0),
            })
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)


class GraphExplorer:
    """
    Explores the knowledge graph for retrieval
    """
    
    def __init__(self, graph: Optional[ObsidianGraph] = None):
        self.graph = graph or ObsidianGraph()
    
    def explore_from_results(
        self,
        result_paths: List[Path],
        max_depth: int = 2,
        max_nodes: int = 25,
    ) -> List[Path]:
        """
        Explore graph starting from result paths
        
        Args:
            result_paths: List of paths from retrieval results
            max_depth: Maximum BFS depth
            max_nodes: Maximum nodes to return
        
        Returns:
            List of Path objects found in graph exploration
        """
        return self.graph.explore_bfs_from_notes(result_paths, max_depth, max_nodes)
    
    def get_related_notes(
        self,
        note_path: Path,
        max_depth: int = 2,
        max_nodes: int = 20,
    ) -> List[Path]:
        """
        Get notes related to a specific note
        
        Args:
            note_path: Path to the note
            max_depth: Maximum BFS depth
            max_nodes: Maximum nodes to return
        
        Returns:
            List of related Path objects
        """
        return self.graph.explore_bfs_from_notes([note_path], max_depth, max_nodes)
    
    def get_graph_context(
        self,
        query: str,
        result_paths: List[Path],
        max_depth: int = 2,
        max_nodes: int = 25,
    ) -> List[Dict[str, Any]]:
        """
        Get graph context for a query and results
        
        Args:
            query: The original query
            result_paths: Paths from retrieval results
            max_depth: Maximum BFS depth
            max_nodes: Maximum nodes to return
        
        Returns:
            List of context dictionaries with graph scores
        """
        # Explore from result paths
        graph_paths = self.explore_from_results(result_paths, max_depth, max_nodes)
        
        # Calculate graph scores
        context = []
        for path in graph_paths:
            node_id = str(path.relative_to(self.graph.vault_path))
            
            # Get graph score (based on centrality and proximity to results)
            graph_score = self._calculate_graph_score(node_id, result_paths)
            
            # Get metadata
            node_info = self.graph.get_node_info(node_id)
            
            context.append({
                "path": str(path),
                "title": node_info.get("title", ""),
                "domain": node_info.get("domain", ""),
                "graph_score": graph_score,
                "trust_score": node_info.get("trust_score", 0.8),
                "importance_score": node_info.get("importance_score", 0.5),
            })
        
        # Sort by graph score
        context.sort(key=lambda x: x["graph_score"], reverse=True)
        
        return context
    
    def _calculate_graph_score(
        self,
        node_id: str,
        result_paths: List[Path],
    ) -> float:
        """Calculate graph score for a node based on proximity to results"""
        if node_id not in self.graph.graph:
            return 0.0
        
        # Base score from centrality
        centrality = self.graph.get_centrality(node_id)
        
        # Calculate proximity to result nodes
        proximity_scores = []
        for result_path in result_paths:
            result_id = str(result_path.relative_to(self.graph.vault_path))
            path = self.graph.get_shortest_path(node_id, result_id)
            if path:
                # Shorter path = higher proximity
                path_length = len(path)
                proximity = 1.0 / path_length
                proximity_scores.append(proximity)
        
        # Average proximity
        avg_proximity = sum(proximity_scores) / len(proximity_scores) if proximity_scores else 0.0
        
        # Combine scores
        return (centrality * 0.4) + (avg_proximity * 0.6)


# Singleton graph instance
_graph: Optional[ObsidianGraph] = None


def get_graph(vault_path: Optional[Path] = None) -> ObsidianGraph:
    """Get the global ObsidianGraph instance"""
    global _graph
    if _graph is None:
        _graph = ObsidianGraph(vault_path)
    return _graph
