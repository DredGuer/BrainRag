"""
Frontmatter utilities for Obsidian notes
Handles YAML frontmatter parsing, validation, and generation
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

import yaml


@dataclass
class Frontmatter:
    """Represents YAML frontmatter"""
    data: Dict[str, Any] = field(default_factory=dict)
    raw: str = ""
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get a value from frontmatter"""
        return self.data.get(key, default)
    
    def set(self, key: str, value: Any) -> None:
        """Set a value in frontmatter"""
        self.data[key] = value
    
    def to_yaml(self) -> str:
        """Convert to YAML string"""
        return yaml.dump(self.data, allow_unicode=True, sort_keys=False)
    
    def to_markdown(self) -> str:
        """Convert to Markdown frontmatter block"""
        yaml_str = self.to_yaml()
        return f"---\n{yaml_str}---"


# Default frontmatter for different note types
DEFAULT_FRONTMATTER = {
    "concept": {
        "type": "concept",
        "domain": None,
        "status": "draft",
        "importance_score": 0.5,
        "trust_score": 0.8,
        "recency_score": 0.5,
        "usage_frequency": 0,
        "contradiction_score": 0.0,
        "tags": [],
        "created": None,
        "modified": None,
    },
    "rag_answer": {
        "type": "rag_answer",
        "auto": True,
        "created": None,
        "question_hash": "",
        "rags_used": [],
        "confidence": None,
        "feedback": None,
        "tags": ["auto-generated", "rag-answer"],
    },
    "note": {
        "type": "note",
        "title": "",
        "tags": [],
        "created": None,
        "modified": None,
    },
}


def get_default_frontmatter(note_type: str = "concept") -> Dict[str, Any]:
    """
    Get default frontmatter for a note type
    
    Args:
        note_type: Type of note (concept, rag_answer, note)
    
    Returns:
        Default frontmatter dictionary
    """
    return DEFAULT_FRONTMATTER.get(note_type, {}).copy()


def create_frontmatter(
    note_type: str = "concept",
    domain: Optional[str] = None,
    title: Optional[str] = None,
    tags: Optional[List[str]] = None,
    **extra: Dict[str, Any]
) -> Frontmatter:
    """
    Create a new frontmatter instance
    
    Args:
        note_type: Type of note
        domain: Domain for the note
        title: Title of the note
        tags: List of tags
        extra: Additional frontmatter fields
    
    Returns:
        Frontmatter instance
    """
    fm = get_default_frontmatter(note_type)
    fm["type"] = note_type
    
    if domain:
        fm["domain"] = domain
    if title:
        fm["title"] = title
    if tags:
        fm["tags"] = tags
    
    fm.update(extra)
    
    # Set timestamps
    now = datetime.now().isoformat()
    if fm.get("created") is None:
        fm["created"] = now
    fm["modified"] = now
    
    return Frontmatter(data=fm)


def parse_frontmatter(yaml_str: str) -> Frontmatter:
    """
    Parse YAML string into Frontmatter
    
    Args:
        yaml_str: YAML string
    
    Returns:
        Frontmatter instance
    """
    data = yaml.safe_load(yaml_str) or {}
    return Frontmatter(data=data, raw=yaml_str)


def validate_frontmatter(frontmatter: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate and normalize frontmatter
    
    Args:
        frontmatter: Frontmatter dictionary
    
    Returns:
        Validated frontmatter
    """
    validated = frontmatter.copy()
    
    # Ensure required fields
    if "type" not in validated:
        validated["type"] = "note"
    
    # Validate and convert scores
    score_fields = ["importance_score", "trust_score", "recency_score", "contradiction_score"]
    for field in score_fields:
        if field in validated:
            try:
                validated[field] = float(validated[field])
            except (ValueError, TypeError):
                validated[field] = 0.5 if field == "importance_score" else 0.8
    
    # Validate tags
    if "tags" in validated:
        if isinstance(validated["tags"], str):
            validated["tags"] = [tag.strip() for tag in validated["tags"].split(",") if tag.strip()]
        elif not isinstance(validated["tags"], list):
            validated["tags"] = []
    else:
        validated["tags"] = []
    
    # Validate domain (base)
    valid_domains = ["USER_DATA", "BASE_1", "BASE_2", "BASE_3", "BASE_4", None]
    if "domain" in validated and validated["domain"] not in valid_domains:
        validated["domain"] = validated["domain"].upper() if validated["domain"] else None
    
    # Validate dates
    for date_field in ["created", "modified", "last_indexed"]:
        if date_field in validated:
            if isinstance(validated[date_field], str):
                try:
                    datetime.fromisoformat(validated[date_field])
                except ValueError:
                    validated[date_field] = None
    
    return validated


def extract_metadata_from_content(content: str) -> Dict[str, Any]:
    """
    Extract metadata from Markdown content (without frontmatter)
    
    Args:
        content: Markdown content
    
    Returns:
        Extracted metadata dictionary
    """
    import re
    metadata = {}
    
    # Extract title (first H1)
    h1_match = re.search(r'^#\s+(.+)$', content, re.MULTILINE)
    if h1_match:
        metadata["title"] = h1_match.group(1).strip()
    
    # Extract tags (#tag)
    tag_matches = re.findall(r'#(\w+)', content)
    if tag_matches:
        metadata["tags"] = list(set(tag_matches))
    
    return metadata


def generate_note_frontmatter(
    title: str,
    domain: Optional[str] = None,
    note_type: str = "concept",
    tags: Optional[List[str]] = None,
    trust_score: float = 0.8,
    importance_score: float = 0.5,
    **extra: Dict[str, Any]
) -> str:
    """
    Generate a complete frontmatter string for a new note
    
    Args:
        title: Note title
        domain: Domain
        note_type: Type of note
        tags: List of tags
        trust_score: Trust score (0-1)
        importance_score: Importance score (0-1)
        extra: Additional fields
    
    Returns:
        YAML frontmatter string
    """
    fm_data = {
        "type": note_type,
        "title": title,
        "created": datetime.now().isoformat(),
        "modified": datetime.now().isoformat(),
    }
    
    if domain:
        fm_data["domain"] = domain
    if tags:
        fm_data["tags"] = tags
    
    fm_data["trust_score"] = trust_score
    fm_data["importance_score"] = importance_score
    
    fm_data.update(extra)
    
    return yaml.dump(fm_data, allow_unicode=True, sort_keys=False)


def update_frontmatter(frontmatter: Dict[str, Any], updates: Dict[str, Any]) -> Dict[str, Any]:
    """
    Update frontmatter with new values
    
    Args:
        frontmatter: Current frontmatter
        updates: Updates to apply
    
    Returns:
        Updated frontmatter
    """
    updated = frontmatter.copy()
    updated.update(updates)
    return validate_frontmatter(updated)


def get_frontmatter_for_rag_answer(
    question: str,
    rags_used: List[str],
    confidence: Optional[float] = None,
    question_hash: Optional[str] = None,
) -> str:
    """
    Generate frontmatter for a RAG answer note
    
    Args:
        question: The question asked
        rags_used: List of RAGs used
        confidence: Confidence score
        question_hash: Hash of the question
    
    Returns:
        YAML frontmatter string
    """
    fm_data = {
        "type": "rag_answer",
        "auto": True,
        "created": datetime.now().isoformat(),
        "question": question[:200] if len(question) > 200 else question,
        "rags_used": rags_used,
        "tags": ["auto-generated", "rag-answer"],
    }
    
    if confidence is not None:
        fm_data["confidence"] = round(confidence, 2)
    if question_hash:
        fm_data["question_hash"] = question_hash
    
    return yaml.dump(fm_data, allow_unicode=True, sort_keys=False)
