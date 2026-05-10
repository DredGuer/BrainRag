"""
File system watcher for automatic indexation of Obsidian vault
Uses watchdog to monitor changes and trigger re-indexing
"""
import time
from pathlib import Path
from typing import Any, Dict, Optional, Set

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from .indexer import Indexer, BatchIndexer
from .markdown_parser import get_note_domain, parse_note
from .chunker import chunk_note
from ..core.config import Settings, get_settings
from ..core.logging import get_logger


logger = get_logger("watcher")


class VaultHandler(FileSystemEventHandler):
    """
    Event handler for vault file changes
    """
    
    def __init__(
        self,
        indexer: Indexer,
        rag_config: Dict[str, Any],
        vault_path: Path,
        auto_generated_path: Optional[Path] = None,
        debounce_seconds: float = 1.0,
    ):
        self.indexer = indexer
        self.rag_config = rag_config
        self.vault_path = vault_path
        self.auto_generated_path = auto_generated_path or vault_path / "USER_DATA" / "auto-generated"
        self.debounce_seconds = debounce_seconds
        
        # Track modified files to debounce
        self.modified_files: Dict[str, float] = {}
        
        # Track indexed files to avoid re-indexing
        self.indexed_files: Set[str] = set()
        
        # Track pending operations
        self.pending: Set[str] = set()
    
    def _get_collection_for_path(self, file_path: Path) -> Optional[str]:
        """
        Get the Qdrant collection name for a file path
        
        Args:
            file_path: Path to the file
        
        Returns:
            Collection name or None
        """
        # Check if in auto-generated (don't index)
        if self.auto_generated_path and self.auto_generated_path in file_path.parents:
            return None
        
        # Get domain from path
        domain = get_note_domain(file_path)
        if not domain:
            return None
        
        # Find matching RAG config
        for rag_name, rag_cfg in self.rag_config.get("rags", {}).items():
            if domain == rag_name:
                return rag_cfg.get("collection", f"rag_{rag_name.lower()}")
        
        return None
    
    def _should_index(self, file_path: Path) -> bool:
        """
        Check if a file should be indexed
        
        Args:
            file_path: Path to the file
        
        Returns:
            True if file should be indexed
        """
        # Only index .md files
        if not file_path.name.endswith(".md"):
            return False
        
        # Don't index auto-generated files
        if self.auto_generated_path and self.auto_generated_path in file_path.parents:
            return False
        
        # Don't re-index files that are already pending
        if str(file_path) in self.pending:
            return False
        
        return True
    
    def _index_file(self, file_path: Path) -> bool:
        """
        Index a single file
        
        Args:
            file_path: Path to the file
        
        Returns:
            True if indexing was successful
        """
        collection = self._get_collection_for_path(file_path)
        if not collection:
            logger.debug("No collection for file", path=str(file_path))
            return False
        
        try:
            # Parse and chunk the note
            note = parse_note(file_path)
            
            # Get chunking settings
            settings = get_settings()
            chunks = chunk_note(
                note,
                chunk_size=settings.chunking.chunk_size,
                overlap=settings.chunking.chunk_overlap,
            )
            
            # Index chunks
            self.indexer.index_chunks(chunks, collection)
            
            # Mark as indexed
            self.indexed_files.add(str(file_path))
            self.modified_files.pop(str(file_path), None)
            
            logger.info("Indexed file", path=str(file_path), chunks=len(chunks), collection=collection)
            return True
            
        except Exception as e:
            logger.error("Failed to index file", path=str(file_path), error=str(e))
            return False
        finally:
            self.pending.discard(str(file_path))
    
    def _delete_file(self, file_path: Path) -> bool:
        """
        Delete a file's chunks from Qdrant
        
        Args:
            file_path: Path to the file
        
        Returns:
            True if deletion was successful
        """
        collection = self._get_collection_for_path(file_path)
        if not collection:
            return False
        
        try:
            deleted = self.indexer.delete_note(str(file_path), collection)
            self.indexed_files.discard(str(file_path))
            logger.info("Deleted file from index", path=str(file_path), deleted_count=deleted)
            return True
        except Exception as e:
            logger.error("Failed to delete file", path=str(file_path), error=str(e))
            return False
    
    def on_modified(self, event: Any) -> None:
        """Handle file modification"""
        if not event.is_directory:
            file_path = Path(event.src_path)
            if self._should_index(file_path):
                # Debounce: wait for multiple modifications to settle
                self.modified_files[str(file_path)] = time.time()
                self.pending.add(str(file_path))
    
    def on_created(self, event: Any) -> None:
        """Handle file creation"""
        if not event.is_directory:
            file_path = Path(event.src_path)
            if self._should_index(file_path):
                self.modified_files[str(file_path)] = time.time()
                self.pending.add(str(file_path))
    
    def on_deleted(self, event: Any) -> None:
        """Handle file deletion"""
        if not event.is_directory:
            file_path = Path(event.src_path)
            if self._should_index(file_path):
                self._delete_file(file_path)
    
    def on_moved(self, event: Any) -> None:
        """Handle file move/rename"""
        if not event.is_directory:
            old_path = Path(event.src_path)
            new_path = Path(event.dest_path)
            
            # Delete old index
            if self._should_index(old_path):
                self._delete_file(old_path)
            
            # Index new location
            if self._should_index(new_path):
                self.modified_files[str(new_path)] = time.time()
                self.pending.add(str(new_path))
    
    def process_pending(self) -> None:
        """
        Process all pending file operations
        Should be called periodically
        """
        now = time.time()
        
        # Process files that haven't been modified recently
        to_process = []
        for file_path, mod_time in list(self.modified_files.items()):
            if now - mod_time >= self.debounce_seconds:
                to_process.append(Path(file_path))
                del self.modified_files[file_path]
        
        for file_path in to_process:
            if file_path.exists():
                self._index_file(file_path)
            else:
                self._delete_file(file_path)


class VaultWatcher:
    """
    Manages the file system watcher for a vault
    """
    
    def __init__(
        self,
        vault_path: Path,
        indexer: Indexer,
        rag_config: Dict[str, Any],
        auto_generated_path: Optional[Path] = None,
        debounce_seconds: float = 1.0,
    ):
        self.vault_path = vault_path
        self.indexer = indexer
        self.rag_config = rag_config
        self.auto_generated_path = auto_generated_path
        self.debounce_seconds = debounce_seconds
        
        self.observer: Optional[Observer] = None
        self.handler: Optional[VaultHandler] = None
    
    def start(self) -> None:
        """Start watching the vault"""
        logger.info("Starting vault watcher", path=str(self.vault_path))
        
        self.handler = VaultHandler(
            indexer=self.indexer,
            rag_config=self.rag_config,
            vault_path=self.vault_path,
            auto_generated_path=self.auto_generated_path,
            debounce_seconds=self.debounce_seconds,
        )
        
        self.observer = Observer()
        self.observer.schedule(
            self.handler,
            str(self.vault_path),
            recursive=True
        )
        self.observer.start()
        
        logger.info("Vault watcher started")
    
    def stop(self) -> None:
        """Stop watching the vault"""
        if self.observer:
            self.observer.stop()
            self.observer.join()
            logger.info("Vault watcher stopped")
    
    def process_pending(self) -> None:
        """Process pending file operations"""
        if self.handler:
            self.handler.process_pending()
    
    def __enter__(self):
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()


def start_watcher(
    vault_path: Path,
    indexer: Indexer,
    rag_config: Dict[str, Any],
    auto_generated_path: Optional[Path] = None,
    debounce_seconds: float = 1.0,
) -> VaultWatcher:
    """
    Start a vault watcher
    
    Args:
        vault_path: Path to the Obsidian vault
        indexer: Indexer instance
        rag_config: RAG configuration
        auto_generated_path: Path to auto-generated folder (won't be indexed)
        debounce_seconds: Debounce time for file modifications
    
    Returns:
        VaultWatcher instance
    """
    watcher = VaultWatcher(
        vault_path=vault_path,
        indexer=indexer,
        rag_config=rag_config,
        auto_generated_path=auto_generated_path,
        debounce_seconds=debounce_seconds,
    )
    watcher.start()
    return watcher


def load_rag_config(config_path: Path) -> Dict[str, Any]:
    """Load RAG configuration from YAML file"""
    import yaml
    if not config_path.exists():
        return {"rags": {}, "domain_rags": {}}
    
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {"rags": {}, "domain_rags": {}}


def create_and_start_watcher(
    settings: Optional[Settings] = None,
    rag_config_path: Optional[Path] = None,
) -> VaultWatcher:
    """
    Create and start a watcher with default configuration
    
    Args:
        settings: Application settings
        rag_config_path: Path to RAG config YAML
    
    Returns:
        VaultWatcher instance
    """
    if settings is None:
        settings = get_settings()
    
    if rag_config_path is None:
        rag_config_path = Path("config/rag_config.yaml")
    
    rag_config = load_rag_config(rag_config_path)
    vault_path = Path(settings.vault.path)
    auto_generated_path = Path(settings.vault.auto_generated_path)
    
    # Create indexer
    indexer = Indexer(
        qdrant_host=settings.qdrant.host,
        qdrant_port=settings.qdrant.port,
        model_name=settings.embeddings.model,
        batch_size=settings.embeddings.batch_size,
        cache_size=settings.embeddings.cache_size,
        device=settings.embeddings.device,
    )
    indexer.connect()
    
    # Start watcher
    watcher = start_watcher(
        vault_path=vault_path,
        indexer=indexer,
        rag_config=rag_config,
        auto_generated_path=auto_generated_path,
        debounce_seconds=1.0,
    )
    
    return watcher
