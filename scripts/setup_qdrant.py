#!/usr/bin/env python3
"""
Setup script for Qdrant collections
Creates all necessary collections for the Multi-RAG Obsidian system
"""
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from app.core.config import Settings, get_settings
from app.core.logging import get_logger


logger = get_logger("setup_qdrant")


def load_rag_config(config_path: Path) -> Dict[str, Any]:
    """Load RAG configuration from YAML"""
    if not config_path.exists():
        logger.warning("RAG config not found", path=str(config_path))
        return {"rags": {}}
    
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f) or {"rags": {}}


def get_vector_size(model_name: str) -> int:
    """
    Get vector size for an embedding model
    
    Args:
        model_name: Name of the embedding model
    
    Returns:
        Vector dimension size
    """
    # Common model sizes
    model_sizes = {
        "BAAI/bge-m3": 768,
        "BAAI/bge-base-en-v1.5": 768,
        "BAAI/bge-small-en-v1.5": 384,
        "multilingual-e5-large": 1024,
        "multilingual-e5-base": 768,
        "paraphrase-multilingual-mpnet-base-v2": 768,
        "all-MiniLM-L6-v2": 384,
        # Ollama models
        "nomic-embed-text": 768,
        "nomic-embed-text:latest": 768,
        "nomic-embed-text-v2-moe": 1024,
        "nomic-embed-text-v2-moe:latest": 1024,
    }
    
    # Try exact match first
    if model_name in model_sizes:
        return model_sizes[model_name]
    
    # Try without :latest suffix
    if model_name.endswith(":latest"):
        base_name = model_name[:-7]
        if base_name in model_sizes:
            return model_sizes[base_name]
    
    return model_sizes.get(model_name, 1024)  # Default to 1024 for Ollama models


def create_collection(client: QdrantClient, collection_name: str, vector_size: int) -> bool:
    """
    Create a Qdrant collection if it doesn't exist
    
    Args:
        client: Qdrant client
        collection_name: Name of the collection
        vector_size: Size of embedding vectors
    
    Returns:
        True if created, False if already exists
    """
    existing = [c.name for c in client.get_collections().collections]
    
    if collection_name in existing:
        logger.info("Collection already exists", collection=collection_name)
        return False
    
    logger.info("Creating collection", collection=collection_name, size=vector_size)
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE
        )
    )
    return True


def setup_collections(
    qdrant_host: str = "localhost",
    qdrant_port: int = 6333,
    config_path: Optional[Path] = None,
    model_name: Optional[str] = None,
    settings: Optional[Settings] = None,
) -> Dict[str, Any]:
    """
    Setup all Qdrant collections for Multi-RAG Obsidian
    
    Args:
        qdrant_host: Qdrant server host
        qdrant_port: Qdrant server port
        config_path: Path to RAG config YAML
        model_name: Embedding model name
        settings: Application settings
    
    Returns:
        Dictionary with setup results
    """
    # Load settings if not provided
    if settings is None:
        settings = get_settings()
    
    # Use settings values if not overridden
    if qdrant_host == "localhost" and settings.qdrant.host != "localhost":
        qdrant_host = settings.qdrant.host
    if qdrant_port == 6333 and settings.qdrant.port != 6333:
        qdrant_port = settings.qdrant.port
    if model_name is None:
        model_name = settings.embeddings.model
    if config_path is None:
        config_path = Path("config/rag_config.yaml")
    
    # Load RAG config
    rag_config = load_rag_config(config_path)
    
    # Get vector size
    vector_size = get_vector_size(model_name)
    logger.info("Using vector size", size=vector_size, model=model_name)
    
    # Connect to Qdrant
    client = QdrantClient(host=qdrant_host, port=qdrant_port)
    
    results = {
        "created": [],
        "existing": [],
        "errors": [],
        "vector_size": vector_size,
        "qdrant_host": qdrant_host,
        "qdrant_port": qdrant_port,
    }
    
    # Create collections for each RAG
    for rag_name, rag_cfg in rag_config.get("rags", {}).items():
        collection_name = rag_cfg.get("collection", f"rag_{rag_name.lower()}")
        
        try:
            created = create_collection(client, collection_name, vector_size)
            if created:
                results["created"].append(collection_name)
            else:
                results["existing"].append(collection_name)
        except Exception as e:
            results["errors"].append({
                "collection": collection_name,
                "error": str(e)
            })
    
    # Create additional collections if needed
    additional_collections = ["sessions", "feedback", "meta"]
    for collection in additional_collections:
        collection_name = f"multi_rag_{collection}"
        try:
            created = create_collection(client, collection_name, vector_size)
            if created:
                results["created"].append(collection_name)
            else:
                results["existing"].append(collection_name)
        except Exception as e:
            results["errors"].append({
                "collection": collection_name,
                "error": str(e)
            })
    
    # Print summary
    logger.info("Setup complete")
    logger.info(f"  Created: {len(results['created'])} collections")
    logger.info(f"  Existing: {len(results['existing'])} collections")
    if results["errors"]:
        logger.warning(f"  Errors: {len(results['errors'])}")
        for error in results["errors"]:
            logger.error("Error", **error)
    
    client.close()
    return results


def list_collections(qdrant_host: str = "localhost", qdrant_port: int = 6333) -> list:
    """
    List all collections in Qdrant
    
    Args:
        qdrant_host: Qdrant server host
        qdrant_port: Qdrant server port
    
    Returns:
        List of collection names
    """
    client = QdrantClient(host=qdrant_host, port=qdrant_port)
    collections = client.get_collections()
    client.close()
    return [c.name for c in collections.collections]


def delete_collection(collection_name: str, qdrant_host: str = "localhost", qdrant_port: int = 6333) -> bool:
    """
    Delete a collection from Qdrant
    
    Args:
        collection_name: Name of collection to delete
        qdrant_host: Qdrant server host
        qdrant_port: Qdrant server port
    
    Returns:
        True if deletion was successful
    """
    client = QdrantClient(host=qdrant_host, port=qdrant_port)
    try:
        client.delete_collection(collection_name)
        logger.info("Deleted collection", collection=collection_name)
        return True
    except Exception as e:
        logger.error("Failed to delete collection", collection=collection_name, error=str(e))
        return False
    finally:
        client.close()


def check_qdrant_health(qdrant_host: str = "localhost", qdrant_port: int = 6333) -> bool:
    """
    Check if Qdrant is running and accessible
    
    Args:
        qdrant_host: Qdrant server host
        qdrant_port: Qdrant server port
    
    Returns:
        True if Qdrant is healthy
    """
    client = QdrantClient(host=qdrant_host, port=qdrant_port)
    try:
        client.get_collections()
        return True
    except Exception:
        return False
    finally:
        client.close()


def main():
    """Main entry point for script"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Setup Qdrant collections for Multi-RAG Obsidian")
    parser.add_argument("--host", default="localhost", help="Qdrant host")
    parser.add_argument("--port", type=int, default=6333, help="Qdrant port")
    parser.add_argument("--config", default="config/rag_config.yaml", help="Path to RAG config YAML")
    parser.add_argument("--model", default=None, help="Embedding model name")
    parser.add_argument("--list", action="store_true", help="List existing collections")
    parser.add_argument("--delete", help="Delete a specific collection")
    parser.add_argument("--health", action="store_true", help="Check Qdrant health")
    parser.add_argument("--recreate", action="store_true", help="Delete and recreate all collections")
    
    args = parser.parse_args()
    
    if args.health:
        if check_qdrant_health(args.host, args.port):
            print("✓ Qdrant is running and accessible")
            sys.exit(0)
        else:
            print("✗ Qdrant is not accessible")
            sys.exit(1)
    
    if args.list:
        collections = list_collections(args.host, args.port)
        print("Qdrant Collections:")
        for collection in sorted(collections):
            print(f"  - {collection}")
        sys.exit(0)
    
    if args.delete:
        if delete_collection(args.delete, args.host, args.port):
            print(f"✓ Deleted collection: {args.delete}")
        else:
            print(f"✗ Failed to delete collection: {args.delete}")
        sys.exit(0)
    
    # Setup collections
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)
    
    if args.recreate:
        # Delete all Multi-RAG collections first
        client = QdrantClient(host=args.host, port=args.port)
        existing = list_collections(args.host, args.port)
        for collection in existing:
            if collection.startswith("rag_") or collection.startswith("multi_rag_"):
                delete_collection(collection, args.host, args.port)
        client.close()
    
    results = setup_collections(
        qdrant_host=args.host,
        qdrant_port=args.port,
        config_path=config_path,
        model_name=args.model,
    )
    
    print("\nQdrant Setup Results:")
    print(f"  Vector size: {results['vector_size']}")
    print(f"  Created collections: {len(results['created'])}")
    for collection in results['created']:
        print(f"    - {collection}")
    print(f"  Existing collections: {len(results['existing'])}")
    for collection in results['existing']:
        print(f"    - {collection}")
    
    if results['errors']:
        print(f"  Errors: {len(results['errors'])}")
        for error in results['errors']:
            print(f"    - {error['collection']}: {error['error']}")
        sys.exit(1)
    
    sys.exit(0)


if __name__ == "__main__":
    main()
