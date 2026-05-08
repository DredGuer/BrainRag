"""
Configuration management for Multi-RAG Obsidian
Uses Pydantic Settings with YAML and environment variable support
"""
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class QdrantConfig(BaseSettings):
    """Qdrant vector database configuration"""
    host: str = "localhost"
    port: int = 6333
    storage_path: str = "./data/qdrant"
    timeout: int = 30


class OllamaConfig(BaseSettings):
    """Ollama LLM configuration"""
    host: str = "http://localhost:11434"
    default_model: str = "mistral"
    reflection_model: str = "mistral"
    synthesis_model: str = "mistral-nemo"
    timeout: int = 120


class EmbeddingsConfig(BaseSettings):
    """Embedding model configuration"""
    model: str = "BAAI/bge-m3"
    batch_size: int = 32
    cache_size: int = 2000
    device: str = "cpu"  # or "cuda"


class ChunkingConfig(BaseSettings):
    """Document chunking configuration"""
    chunk_size: int = 800
    chunk_overlap: int = 120
    separator: str = "\n\n"


class RetrievalConfig(BaseSettings):
    """Retrieval configuration"""
    top_k_per_rag: int = 8
    final_top_k: int = 12
    use_bm25: bool = True
    use_vector: bool = True
    use_graph: bool = True
    use_reranker: bool = True


class GraphConfig(BaseSettings):
    """Graph exploration configuration"""
    max_depth: int = 2
    max_nodes: int = 25
    bfs_max_depth: int = 2


class ReflectionConfig(BaseSettings):
    """Reflection loop configuration"""
    enabled: bool = True
    max_axes: int = 4
    contradiction_check: bool = True
    auto_save_answer: bool = True


class MemoryConfig(BaseSettings):
    """Memory configuration"""
    session_enabled: bool = True
    auto_generate_notes: bool = True
    deduplicate_questions: bool = True
    session_timeout: int = 3600  # 1 hour


class ModeConfig(BaseSettings):
    """Query mode configuration"""
    reflection: bool = False
    graph_depth: int = 0
    top_k: int = 6
    contradiction_check: bool = False
    bm25_enabled: bool = True
    vector_enabled: bool = True
    graph_enabled: bool = False


class ModesConfig(BaseSettings):
    """All query modes configuration"""
    fast: ModeConfig = Field(default_factory=lambda: ModeConfig(
        reflection=False,
        graph_depth=0,
        top_k=6,
        contradiction_check=False,
        bm25_enabled=True,
        vector_enabled=True,
        graph_enabled=False
    ))
    balanced: ModeConfig = Field(default_factory=lambda: ModeConfig(
        reflection=True,
        graph_depth=1,
        top_k=10,
        contradiction_check=False,
        bm25_enabled=True,
        vector_enabled=True,
        graph_enabled=True
    ))
    deep: ModeConfig = Field(default_factory=lambda: ModeConfig(
        reflection=True,
        graph_depth=2,
        top_k=16,
        contradiction_check=True,
        bm25_enabled=True,
        vector_enabled=True,
        graph_enabled=True
    ))


class LoggingConfig(BaseSettings):
    """Logging configuration"""
    level: str = "INFO"
    format: str = "json"
    output: str = "console"
    file_path: str = "./logs/multi-rag-obsidian.log"
    rotation: str = "10 MB"
    retention: str = "10 days"


class FeedbackConfig(BaseSettings):
    """Feedback configuration"""
    enabled: bool = True
    storage: str = "sqlite"
    db_path: str = "./data/feedback.db"


class CacheConfig(BaseSettings):
    """Cache configuration"""
    enabled: bool = False
    redis_host: str = "localhost"
    redis_port: int = 6379
    ttl: int = 3600


class VaultConfig(BaseSettings):
    """Obsidian vault configuration"""
    path: str = "./vault_example"
    auto_generated_path: str = "./vault_example/USER/auto-generated"
    supported_extensions: List[str] = [".md"]


class AppConfig(BaseSettings):
    """Application configuration"""
    name: str = "Multi-RAG Obsidian"
    environment: str = "local"
    debug: bool = True
    host: str = "0.0.0.0"
    port: int = 8000


class Settings(BaseSettings):
    """
    Main configuration settings for Multi-RAG Obsidian
    Loads from YAML files and environment variables
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )
    
    # Sub-configurations
    app: AppConfig = Field(default_factory=AppConfig)
    vault: VaultConfig = Field(default_factory=VaultConfig)
    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    reflection: ReflectionConfig = Field(default_factory=ReflectionConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    modes: ModesConfig = Field(default_factory=ModesConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    feedback: FeedbackConfig = Field(default_factory=FeedbackConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    
    # Additional settings not in sub-configs
    sqlite_db_path: str = "./data/multi-rag-obsidian.db"
    
    @classmethod
    def from_yaml(cls, yaml_path: Union[str, Path]) -> "Settings":
        """
        Load settings from YAML file and merge with environment variables
        """
        yaml_path = Path(yaml_path)
        if not yaml_path.exists():
            return cls()
            
        with open(yaml_path, "r", encoding="utf-8") as f:
            yaml_data = yaml.safe_load(f) or {}
        
        # Flatten nested YAML data for Pydantic
        flat_data = cls._flatten_dict(yaml_data)
        
        # Convert to environment variable format (uppercase, underscores)
        env_data = {}
        for key, value in flat_data.items():
            env_key = key.upper().replace(".", "_").replace("-", "_")
            env_data[env_key] = value
        
        # Create instance with YAML data
        return cls(**flat_data)
    
    @staticmethod
    def _flatten_dict(d: Dict[str, Any], parent_key: str = "", sep: str = ".") -> Dict[str, Any]:
        """Flatten nested dictionary"""
        items: Dict[str, Any] = {}
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.update(Settings._flatten_dict(v, new_key, sep))
            else:
                items[new_key] = v
        return items
    
    def get_mode(self, mode_name: str) -> ModeConfig:
        """Get query mode configuration"""
        mode_map = {
            "fast": self.modes.fast,
            "balanced": self.modes.balanced,
            "deep": self.modes.deep,
        }
        return mode_map.get(mode_name, self.modes.balanced)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert settings to dictionary"""
        return self.model_dump()


# Global settings instance
_settings: Optional[Settings] = None


def get_settings() -> Settings:
    """
    Get the global settings instance
    Loads from YAML and environment variables on first call
    """
    global _settings
    if _settings is None:
        # Try to load from YAML first
        yaml_paths = [
            Path("config/settings.yaml"),
            Path("./config/settings.yaml"),
            Path("settings.yaml"),
        ]
        
        for yaml_path in yaml_paths:
            if yaml_path.exists():
                _settings = Settings.from_yaml(yaml_path)
                break
        else:
            _settings = Settings()
        
        # Apply environment variable overrides
        _settings = Settings()
        
    return _settings


def reset_settings() -> None:
    """Reset the global settings instance (useful for testing)"""
    global _settings
    _settings = None
