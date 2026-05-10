#!/usr/bin/env python3
"""
Indexing script for Obsidian vault
Indexes all notes into Qdrant collections
"""
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.indexing.indexer import Indexer, BatchIndexer
from app.indexing.markdown_parser import parse_note, get_note_domain
from app.indexing.chunker import chunk_note


logger = get_logger("index_obsidian")


def load_rag_config(config_path: Path) -> Dict[str, Any]:
    """Load RAG configuration from YAML"""
    if not config_path.exists():
        logger.warning("RAG config not found", path=str(config_path))
        return {"rags": {}}
    
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {"rags": {}}


def find_markdown_files(vault_path: Path, extensions: list = None) -> list:
    """
    Find all Markdown files in a vault
    
    Args:
        vault_path: Path to the vault
        extensions: File extensions to include
    
    Returns:
        List of Path objects
    """
    if extensions is None:
        extensions = [".md"]
    
    md_files = []
    for ext in extensions:
        md_files.extend(vault_path.rglob(f"*{ext}"))
    
    return md_files


def get_domain_from_path(file_path: Path) -> Optional[str]:
    """
    Get domain from file path
    
    Args:
        file_path: Path to the file
    
    Returns:
        Domain name or None
    """
    path_str = str(file_path).lower()
    for domain in ['user_data', 'base_1', 'base_2', 'base_3', 'base_4']:
        if f'/{domain}/' in path_str or f'\\{domain}\\' in path_str:
            return domain.upper()
    return None


def index_single_note(
    file_path: Path,
    indexer: Indexer,
    rag_config: Dict[str, Any],
    chunk_size: int = 800,
    overlap: int = 120,
) -> Tuple[bool, int, Optional[str]]:
    """
    Index a single note file
    
    Args:
        file_path: Path to the note
        indexer: Indexer instance
        rag_config: RAG configuration
        chunk_size: Chunk size
        overlap: Overlap between chunks
    
    Returns:
        Tuple of (success, chunk_count, collection_name)
    """
    try:
        # Get domain from path
        domain = get_domain_from_path(file_path)
        if not domain:
            logger.debug("No domain found for file", path=str(file_path))
            return False, 0, None
        
        # Find matching collection
        collection_name = None
        for rag_name, rag_cfg in rag_config.get("rags", {}).items():
            if domain == rag_name:
                collection_name = rag_cfg.get("collection", f"rag_{rag_name.lower()}")
                break
        
        if not collection_name:
            logger.debug("No collection found for domain", domain=domain, path=str(file_path))
            return False, 0, None
        
        # Parse note
        note = parse_note(file_path)
        
        # Chunk note
        chunks = chunk_note(note, chunk_size=chunk_size, overlap=overlap)
        
        # Index chunks
        indexed = indexer.index_chunks(chunks, collection_name)
        
        logger.info("Indexed note", path=str(file_path), chunks=len(chunks), collection=collection_name)
        return True, len(chunks), collection_name
        
    except Exception as e:
        logger.error("Failed to index note", path=str(file_path), error=str(e))
        return False, 0, None


def index_vault(
    vault_path: Path,
    rag_config: Dict[str, Any],
    indexer: Indexer,
    chunk_size: int = 800,
    overlap: int = 120,
    max_workers: int = 4,
    skip_existing: bool = False,
) -> Dict[str, Any]:
    """
    Index all notes in a vault
    
    Args:
        vault_path: Path to the vault
        rag_config: RAG configuration
        indexer: Indexer instance
        chunk_size: Chunk size
        overlap: Overlap between chunks
        max_workers: Number of parallel workers
        skip_existing: Skip files that are already indexed
    
    Returns:
        Dictionary with indexing statistics
    """
    # Find all Markdown files
    md_files = find_markdown_files(vault_path)
    total_files = len(md_files)
    
    logger.info("Starting vault indexing", vault=str(vault_path), files=total_files)
    
    stats = {
        "total_files": total_files,
        "indexed_files": 0,
        "failed_files": 0,
        "total_chunks": 0,
        "by_collection": {},
        "by_domain": {},
    }
    
    # Process files
    for md_file in md_files:
        # Skip auto-generated files
        if "auto-generated" in str(md_file):
            continue
        
        success, chunk_count, collection = index_single_note(
            md_file,
            indexer,
            rag_config,
            chunk_size=chunk_size,
            overlap=overlap,
        )
        
        if success:
            stats["indexed_files"] += 1
            stats["total_chunks"] += chunk_count
            
            if collection:
                if collection not in stats["by_collection"]:
                    stats["by_collection"][collection] = {"files": 0, "chunks": 0}
                stats["by_collection"][collection]["files"] += 1
                stats["by_collection"][collection]["chunks"] += chunk_count
            
            domain = get_domain_from_path(md_file)
            if domain:
                if domain not in stats["by_domain"]:
                    stats["by_domain"][domain] = {"files": 0, "chunks": 0}
                stats["by_domain"][domain]["files"] += 1
                stats["by_domain"][domain]["chunks"] += chunk_count
        else:
            stats["failed_files"] += 1
    
    logger.info("Indexing complete", **{k: v for k, v in stats.items() if k != "by_collection" and k != "by_domain"})
    
    if stats["by_collection"]:
        logger.info("By collection:")
        for collection, data in stats["by_collection"].items():
            logger.info(f"  {collection}: {data['files']} files, {data['chunks']} chunks")
    
    if stats["by_domain"]:
        logger.info("By domain:")
        for domain, data in stats["by_domain"].items():
            logger.info(f"  {domain}: {data['files']} files, {data['chunks']} chunks")
    
    return stats


def reindex_note(
    file_path: Path,
    indexer: Indexer,
    rag_config: Dict[str, Any],
    chunk_size: int = 800,
    overlap: int = 120,
) -> bool:
    """
    Re-index a single note (delete old, add new)
    
    Args:
        file_path: Path to the note
        indexer: Indexer instance
        rag_config: RAG configuration
        chunk_size: Chunk size
        overlap: Overlap between chunks
    
    Returns:
        True if successful
    """
    domain = get_domain_from_path(file_path)
    if not domain:
        return False
    
    collection_name = None
    for rag_name, rag_cfg in rag_config.get("rags", {}).items():
        if domain == rag_name:
            collection_name = rag_cfg.get("collection", f"rag_{rag_name.lower()}")
            break
    
    if not collection_name:
        return False
    
    try:
        # Delete old chunks
        deleted = indexer.delete_note(str(file_path), collection_name)
        logger.info("Deleted old chunks", path=str(file_path), deleted=deleted)
        
        # Index new chunks
        note = parse_note(file_path)
        chunks = chunk_note(note, chunk_size=chunk_size, overlap=overlap)
        indexed = indexer.index_chunks(chunks, collection_name)
        
        logger.info("Re-indexed note", path=str(file_path), chunks=len(chunks))
        return True
        
    except Exception as e:
        logger.error("Failed to re-index note", path=str(file_path), error=str(e))
        return False


def main():
    """Main entry point for script"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Index Obsidian vault for Multi-RAG")
    parser.add_argument("vault", nargs="?", default=None, help="Path to Obsidian vault (default: from config)")
    parser.add_argument("--config", default="config/rag_config.yaml", help="Path to RAG config YAML")
    parser.add_argument("--settings", default="config/settings.yaml", help="Path to settings YAML")
    parser.add_argument("--chunk-size", type=int, default=None, help="Chunk size (default: from config)")
    parser.add_argument("--overlap", type=int, default=None, help="Overlap size (default: from config)")
    parser.add_argument("--reindex", action="store_true", help="Re-index all notes (delete and re-add)")
    parser.add_argument("--file", help="Index a single file")
    parser.add_argument("--stats", action="store_true", help="Show indexing statistics")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel workers")
    
    args = parser.parse_args()
    
    # Load settings
    settings = get_settings()
    if args.settings:
        settings_path = Path(args.settings)
        if settings_path.exists():
            settings = Settings.from_yaml(settings_path)
    
    # Load RAG config
    rag_config_path = Path(args.config)
    if not rag_config_path.exists():
        print(f"Error: RAG config not found: {rag_config_path}")
        sys.exit(1)
    
    rag_config = load_rag_config(rag_config_path)
    
    # Get vault path
    if args.vault:
        vault_path = Path(args.vault)
    else:
        vault_path = Path(settings.vault.path)
    
    if not vault_path.exists():
        print(f"Error: Vault path not found: {vault_path}")
        sys.exit(1)
    
    # Get chunking parameters
    chunk_size = args.chunk_size or settings.chunking.chunk_size
    overlap = args.overlap or settings.chunking.chunk_overlap
    
    # Create indexer with embedding configuration
    use_ollama = getattr(settings.embeddings, 'use_ollama', True)
    indexer = Indexer(
        qdrant_host=settings.qdrant.host,
        qdrant_port=settings.qdrant.port,
        model_name=settings.embeddings.model,
        batch_size=settings.embeddings.batch_size,
        cache_size=settings.embeddings.cache_size,
        device=settings.embeddings.device,
        use_ollama=use_ollama,
        ollama_host=settings.ollama.host,
    )
    indexer.connect()
    
    try:
        if args.file:
            # Index single file
            file_path = Path(args.file)
            if not file_path.exists():
                print(f"Error: File not found: {file_path}")
                sys.exit(1)
            
            if args.reindex:
                if reindex_note(file_path, indexer, rag_config, chunk_size, overlap):
                    print(f"✓ Re-indexed: {file_path}")
                else:
                    print(f"✗ Failed to re-index: {file_path}")
                    sys.exit(1)
            else:
                success, chunk_count, collection = index_single_note(
                    file_path, indexer, rag_config, chunk_size, overlap
                )
                if success:
                    print(f"✓ Indexed: {file_path} ({chunk_count} chunks)")
                else:
                    print(f"✗ Failed to index: {file_path}")
                    sys.exit(1)
        
        elif args.stats:
            # Show collection stats
            collections = indexer.list_collections()
            print("Qdrant Collection Statistics:")
            for collection in collections:
                stats = indexer.get_collection_stats(collection)
                print(f"  {collection}:")
                print(f"    Vectors: {stats['vectors_count']}")
                print(f"    Size: {stats['vector_size']}")
        
        else:
            # Index entire vault
            stats = index_vault(
                vault_path=vault_path,
                rag_config=rag_config,
                indexer=indexer,
                chunk_size=chunk_size,
                overlap=overlap,
                max_workers=args.workers,
            )
            
            print("\nIndexing Summary:")
            print(f"  Total files: {stats['total_files']}")
            print(f"  Indexed: {stats['indexed_files']}")
            print(f"  Failed: {stats['failed_files']}")
            print(f"  Total chunks: {stats['total_chunks']}")
            
            if stats["failed_files"] > 0:
                sys.exit(1)
    
    finally:
        indexer.close()


if __name__ == "__main__":
    main()
