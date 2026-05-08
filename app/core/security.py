"""
Security utilities for Multi-RAG Obsidian
"""
import hashlib
import hmac
import secrets
from typing import Optional


def generate_request_id() -> str:
    """Generate a unique request ID"""
    return secrets.token_urlsafe(16)


def generate_question_hash(question: str, salt: Optional[str] = None) -> str:
    """
    Generate a hash for a question (used for deduplication)
    
    Args:
        question: The question text
        salt: Optional salt for additional uniqueness
    
    Returns:
        MD5 hash (first 16 characters)
    """
    if salt:
        text = f"{question}:{salt}"
    else:
        text = question
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:16]


def generate_session_id() -> str:
    """Generate a unique session ID"""
    return secrets.token_urlsafe(32)


def sanitize_filename(text: str) -> str:
    """
    Sanitize text for use as a filename
    
    Args:
        text: Text to sanitize
    
    Returns:
        Safe filename
    """
    import re
    # Remove invalid characters
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", text)
    # Replace spaces with underscores
    text = text.replace(" ", "_")
    # Limit length
    return text[:200]


def generate_hmac_signature(data: str, secret: str) -> str:
    """
    Generate HMAC signature for data
    
    Args:
        data: Data to sign
        secret: Secret key
    
    Returns:
        Hex-encoded HMAC signature
    """
    return hmac.new(
        secret.encode("utf-8"),
        data.encode("utf-8"),
        hashlib.sha256
    ).hexdigest()


def verify_hmac_signature(data: str, secret: str, signature: str) -> bool:
    """
    Verify HMAC signature
    
    Args:
        data: Original data
        secret: Secret key
        signature: Signature to verify
    
    Returns:
        True if signature is valid
    """
    expected = generate_hmac_signature(data, secret)
    return hmac.compare_digest(expected, signature)


def create_safe_path(base_path: str, *path_components: str) -> str:
    """
    Create a safe path by joining components and normalizing
    
    Args:
        base_path: Base directory path
        path_components: Additional path components
    
    Returns:
        Normalized, safe path
    """
    from pathlib import Path
    path = Path(base_path)
    for component in path_components:
        path = path / Path(component)
    return str(path.resolve())


class InputSanitizer:
    """
    Sanitize user input for various contexts
    """
    
    @staticmethod
    def sanitize_query(query: str, max_length: int = 10000) -> str:
        """Sanitize a search query"""
        query = query.strip()
        if len(query) > max_length:
            query = query[:max_length]
        return query
    
    @staticmethod
    def sanitize_markdown(content: str, max_length: int = 100000) -> str:
        """Sanitize markdown content"""
        content = content.strip()
        if len(content) > max_length:
            content = content[:max_length]
        return content
    
    @staticmethod
    def sanitize_metadata(metadata: dict, max_depth: int = 3) -> dict:
        """Sanitize metadata dictionary"""
        def clean(value: any, depth: int = 0) -> any:
            if depth > max_depth:
                return None
            if isinstance(value, dict):
                return {k: clean(v, depth + 1) for k, v in value.items() if isinstance(k, str)}
            elif isinstance(value, list):
                return [clean(v, depth + 1) for v in value]
            elif isinstance(value, str):
                return value[:1000]  # Limit string length
            return value
        return clean(metadata)
