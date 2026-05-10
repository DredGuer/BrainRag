"""
Qdrant client configuration and singleton.
"""

from qdrant_client import QdrantClient
from app.core.config import get_settings

# Singleton client
_qdrant_client: QdrantClient = None


def get_qdrant_client() -> QdrantClient:
    """Get or create the Qdrant client singleton."""
    global _qdrant_client
    if _qdrant_client is None:
        settings = get_settings()
        _qdrant_client = QdrantClient(
            host=settings.qdrant.host,
            port=settings.qdrant.port,
        )
    return _qdrant_client


def reset_qdrant_client():
    """Reset the Qdrant client (useful for testing)."""
    global _qdrant_client
    if _qdrant_client is not None:
        _qdrant_client.close()
    _qdrant_client = None
