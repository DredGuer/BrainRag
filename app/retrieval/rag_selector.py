"""
RAG Selector module
Selects which RAGs to query based on intent, domains, and context
"""
import yaml
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import Settings, get_settings
from app.core.logging import get_logger


logger = get_logger("rag_selector")


@dataclass
class RAGConfig:
    """Configuration for a single RAG"""
    name: str
    path: str
    collection: str
    required: bool = False
    base_weight: float = 1.0
    trust_score: float = 0.8
    description: str = ""
    color: str = ""
    icon: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "path": self.path,
            "collection": self.collection,
            "required": self.required,
            "base_weight": self.base_weight,
            "trust_score": self.trust_score,
            "description": self.description,
            "color": self.color,
            "icon": self.icon,
        }


@dataclass
class RAGSelection:
    """Result of RAG selection"""
    selected_rags: List[str]
    rag_configs: Dict[str, RAGConfig]
    weights: Dict[str, float]
    trust_scores: Dict[str, float]
    collection_names: Dict[str, str]
    
    def get_collections(self) -> List[str]:
        """Get list of collection names for selected RAGs"""
        return [self.collection_names[rag] for rag in self.selected_rags]


class RAGSelector:
    """
    Selects RAGs based on intent analysis and domain mapping
    """
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or "config/rag_config.yaml"
        self.config: Dict[str, Any] = {}
        self.rag_configs: Dict[str, RAGConfig] = {}
        self.domain_rags: Dict[str, List[str]] = {}
        self.selection_priority: List[str] = []
        self.load_config()
    
    def load_config(self) -> None:
        """Load RAG configuration from YAML file"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f) or {}
            
            # Parse RAG configs
            for rag_name, rag_cfg in self.config.get("rags", {}).items():
                self.rag_configs[rag_name] = RAGConfig(
                    name=rag_name,
                    path=rag_cfg.get("path", f"vault_example/{rag_name}"),
                    collection=rag_cfg.get("collection", f"rag_{rag_name.lower()}"),
                    required=rag_cfg.get("required", False),
                    base_weight=float(rag_cfg.get("base_weight", 1.0)),
                    trust_score=float(rag_cfg.get("trust_score", 0.8)),
                    description=rag_cfg.get("description", ""),
                    color=rag_cfg.get("color", ""),
                    icon=rag_cfg.get("icon", ""),
                )
            
            # Load domain mappings
            self.domain_rags = self.config.get("domain_rags", {})
            self.selection_priority = self.config.get("selection_priority", [])
            
            logger.info("RAG configuration loaded", rags=list(self.rag_configs.keys()))
            
        except FileNotFoundError:
            logger.warning("RAG config file not found", path=self.config_path)
            # Use default configuration
            self._initialize_default_config()
    
    def _initialize_default_config(self) -> None:
        """Initialize with default RAG configuration"""
        self.rag_configs = {
            "USER": RAGConfig(
                name="USER",
                path="vault_example/USER",
                collection="rag_user",
                required=True,
                base_weight=2.0,
                trust_score=0.9,
                description="Mémoire personnelle utilisateur",
            ),
            "IA": RAGConfig(
                name="IA",
                path="vault_example/IA",
                collection="rag_ia",
                required=False,
                base_weight=1.0,
                trust_score=0.8,
                description="Connaissances IA, LLM, agents",
            ),
            "PULMIND": RAGConfig(
                name="PULMIND",
                path="vault_example/PulMind",
                collection="rag_pulmind",
                required=False,
                base_weight=1.0,
                trust_score=0.85,
                description="Mémoire liée au projet PulMind",
            ),
            "NVNC": RAGConfig(
                name="NVNC",
                path="vault_example/NVNC",
                collection="rag_nvnc",
                required=False,
                base_weight=1.2,
                trust_score=0.95,
                description="Lore, univers et concepts NVNC",
            ),
            "META": RAGConfig(
                name="META",
                path="vault_example/USER/meta",
                collection="rag_meta",
                required=False,
                base_weight=0.7,
                trust_score=0.75,
                description="Raisonnements précédents, erreurs, synthèses",
            ),
        }
        
        self.domain_rags = {
            "IA": ["USER", "IA"],
            "PulMind": ["USER", "PulMind", "IA"],
            "NVNC": ["USER", "NVNC", "IA"],
            "USER": ["USER", "META"],
            "META": ["USER", "META", "IA"],
            "default": ["USER", "IA", "PulMind", "NVNC"],
        }
        
        self.selection_priority = ["NVNC", "PULMIND", "IA", "META"]
    
    def select_rags(
        self,
        intent: Optional[Dict[str, Any]] = None,
        domains: Optional[List[str]] = None,
        mode: str = "balanced",
        include_user: bool = True,
        custom_rags: Optional[List[str]] = None,
    ) -> RAGSelection:
        """
        Select RAGs based on intent and domains
        
        Args:
            intent: Intent analysis result
            domains: List of domains to include
            mode: Query mode (fast, balanced, deep)
            include_user: Whether to always include USER RAG
            custom_rags: Custom list of RAGs to use (overrides others)
        
        Returns:
            RAGSelection with selected RAGs and their configs
        """
        selected_set: set = set()
        
        # Use custom RAGs if provided
        if custom_rags:
            for rag in custom_rags:
                if rag in self.rag_configs:
                    selected_set.add(rag)
            
            # Ensure USER is included if requested
            if include_user and "USER" in self.rag_configs:
                selected_set.add("USER")
            
            return self._create_selection(list(selected_set))
        
        # Always include USER if requested
        if include_user and "USER" in self.rag_configs:
            selected_set.add("USER")
        
        # Add required RAGs
        for rag_name, rag_cfg in self.rag_configs.items():
            if rag_cfg.required and rag_name != "USER":
                selected_set.add(rag_name)
        
        # Add RAGs from intent analysis
        if intent:
            intent_domains = intent.get("domains", [])
            if intent_domains:
                for domain in intent_domains:
                    domain_rag_list = self.domain_rags.get(domain, [])
                    for rag in domain_rag_list:
                        if rag in self.rag_configs:
                            selected_set.add(rag)
        
        # Add RAGs from explicit domains parameter
        if domains:
            for domain in domains:
                domain_rag_list = self.domain_rags.get(domain, [])
                for rag in domain_rag_list:
                    if rag in self.rag_configs:
                        selected_set.add(rag)
        
        # If no domains specified, use default
        if not intent and not domains:
            default_rags = self.domain_rags.get("default", [])
            for rag in default_rags:
                if rag in self.rag_configs:
                    selected_set.add(rag)
        
        # Add META for complex queries
        if intent:
            complexity = intent.get("complexity", "medium")
            if complexity == "high" and "META" in self.rag_configs:
                selected_set.add("META")
        
        # Apply mode-specific filtering
        selected_list = self._apply_mode_filtering(list(selected_set), mode)
        
        return self._create_selection(selected_list)
    
    def _apply_mode_filtering(self, rags: List[str], mode: str) -> List[str]:
        """
        Apply mode-specific filtering to RAG selection
        
        Args:
            rags: List of selected RAGs
            mode: Query mode
        
        Returns:
            Filtered list of RAGs
        """
        settings = get_settings()
        mode_config = settings.get_mode(mode)
        
        # Fast mode: limit to essential RAGs
        if mode == "fast":
            essential = ["USER"]
            for rag in rags:
                if rag in essential or self.rag_configs.get(rag, {}).required:
                    essential.append(rag)
            return list(set(essential))
        
        # Balanced and deep modes: use priority ordering
        prioritized = []
        for rag in self.selection_priority:
            if rag in rags and rag not in prioritized:
                prioritized.append(rag)
        
        # Add remaining RAGs not in priority list
        for rag in rags:
            if rag not in prioritized:
                prioritized.append(rag)
        
        return prioritized
    
    def _create_selection(self, rags: List[str]) -> RAGSelection:
        """Create RAGSelection from list of RAG names"""
        rag_configs = {rag: self.rag_configs[rag] for rag in rags if rag in self.rag_configs}
        weights = {rag: self.rag_configs[rag].base_weight for rag in rags if rag in self.rag_configs}
        trust_scores = {rag: self.rag_configs[rag].trust_score for rag in rags if rag in self.rag_configs}
        collection_names = {rag: self.rag_configs[rag].collection for rag in rags if rag in self.rag_configs}
        
        return RAGSelection(
            selected_rags=rags,
            rag_configs=rag_configs,
            weights=weights,
            trust_scores=trust_scores,
            collection_names=collection_names,
        )
    
    def get_weight(self, rag_name: str) -> float:
        """Get weight for a specific RAG"""
        if rag_name in self.rag_configs:
            return self.rag_configs[rag_name].base_weight
        return 1.0
    
    def get_trust_score(self, rag_name: str) -> float:
        """Get trust score for a specific RAG"""
        if rag_name in self.rag_configs:
            return self.rag_configs[rag_name].trust_score
        return 0.8
    
    def get_collection(self, rag_name: str) -> str:
        """Get collection name for a RAG"""
        if rag_name in self.rag_configs:
            return self.rag_configs[rag_name].collection
        return f"rag_{rag_name.lower()}"
    
    def get_required_rags(self) -> List[str]:
        """Get list of required RAGs"""
        return [name for name, cfg in self.rag_configs.items() if cfg.required]
    
    def get_available_rags(self) -> List[str]:
        """Get list of all available RAGs"""
        return list(self.rag_configs.keys())
    
    def get_dynamic_weights(self, question: str) -> Dict[str, float]:
        """
        Get dynamic weights based on question content
        
        Args:
            question: The query question
        
        Returns:
            Dictionary of RAG names to weight multipliers
        """
        dynamic_config = self.config.get("dynamic_weights", {})
        keyword_boosts = dynamic_config.get("keyword_boosts", [])
        
        weights = {rag: 1.0 for rag in self.rag_configs}
        
        question_lower = question.lower()
        for boost_cfg in keyword_boosts:
            keywords = boost_cfg.get("keywords", [])
            boost_rags = boost_cfg.get("boost_rags", [])
            multiplier = boost_cfg.get("multiplier", 1.0)
            
            for keyword in keywords:
                if keyword.lower() in question_lower:
                    for rag in boost_rags:
                        if rag in weights:
                            weights[rag] *= multiplier
        
        return weights
    
    def get_rag_priority(self, rag_name: str) -> int:
        """Get priority index for a RAG (lower = higher priority)"""
        try:
            return self.selection_priority.index(rag_name)
        except ValueError:
            return len(self.selection_priority)


# Global selector instance
_selector: Optional[RAGSelector] = None


def get_rag_selector() -> RAGSelector:
    """Get the global RAGSelector instance"""
    global _selector
    if _selector is None:
        _selector = RAGSelector()
    return _selector


def reset_rag_selector() -> None:
    """Reset the global RAGSelector instance"""
    global _selector
    _selector = None
