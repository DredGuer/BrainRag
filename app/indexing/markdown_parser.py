"""
Markdown parser for Obsidian notes
Extracts frontmatter, wikilinks, and processes content
"""
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

import frontmatter
import yaml


@dataclass
class ParsedNote:
    """Represents a parsed Obsidian note"""
    path: str
    title: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    wikilinks: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    domain: Optional[str] = None
    trust_score: float = 0.8
    importance_score: float = 0.5
    recency_score: float = 0.5
    created: Optional[datetime] = None
    modified: Optional[datetime] = None
    chunk_count: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "path": self.path,
            "title": self.title,
            "content": self.content,
            "metadata": self.metadata,
            "wikilinks": self.wikilinks,
            "tags": self.tags,
            "domain": self.domain,
            "trust_score": self.trust_score,
            "importance_score": self.importance_score,
            "recency_score": self.recency_score,
            "created": self.created.isoformat() if self.created else None,
            "modified": self.modified.isoformat() if self.modified else None,
            "chunk_count": self.chunk_count,
        }


def extract_wikilinks(content: str) -> List[str]:
    """
    Extract all wikilinks [[...]] from Markdown content
    
    Args:
        content: Markdown content
    
    Returns:
        List of wikilink targets (without aliases)
    """
    # Pattern: [[link|alias]] or [[link]]
    pattern = r'\[\[([^\]]+)\]\]'
    matches = re.findall(pattern, content)
    
    # Handle aliases: [[link|alias]] -> link
    links = []
    for match in matches:
        link = match.split('|')[0].strip()
        if link:  # Skip empty links
            links.append(link)
    
    return list(set(links))  # Return unique links


def extract_wikilinks_with_context(content: str) -> Dict[str, List[int]]:
    """
    Extract wikilinks with their positions in the content
    
    Args:
        content: Markdown content
    
    Returns:
        Dict mapping link to list of positions (character indices)
    """
    pattern = r'\[\[([^\]]+)\]\]'
    matches = list(re.finditer(pattern, content))
    
    links = {}
    for match in matches:
        link = match.group(1).split('|')[0].strip()
        if link:
            if link not in links:
                links[link] = []
            links[link].append(match.start())
    
    return links


def extract_tags(content: str, metadata: Dict[str, Any]) -> List[str]:
    """
    Extract tags from content and metadata
    
    Args:
        content: Markdown content
        metadata: Frontmatter metadata
    
    Returns:
        List of unique tags
    """
    tags: set = set()
    
    # Tags from metadata
    if 'tags' in metadata:
        if isinstance(metadata['tags'], list):
            tags.update(metadata['tags'])
        elif isinstance(metadata['tags'], str):
            tags.update(metadata['tags'].split(','))
    
    # Tags from content (#tag format)
    tag_pattern = r'#(\w+)'
    content_tags = re.findall(tag_pattern, content)
    tags.update(content_tags)
    
    return [tag.strip().lower() for tag in tags if tag.strip()]


def extract_domain(path: str, metadata: Dict[str, Any]) -> Optional[str]:
    """
    Extract domain from note path or metadata
    
    Args:
        path: File path
        metadata: Frontmatter metadata
    
    Returns:
        Domain name or None
    """
    # First check metadata
    if 'domain' in metadata:
        return metadata['domain']
    
    # Then check path
    path_lower = path.lower()
    for domain in ['user_data', 'base_1', 'base_2', 'base_3', 'base_4']:
        if f"/{domain}/" in path_lower or f"\\{domain}\\" in path_lower:
            return domain.upper()
    
    return None


def extract_trust_score(metadata: Dict[str, Any]) -> float:
    """
    Extract trust score from metadata
    
    Args:
        metadata: Frontmatter metadata
    
    Returns:
        Trust score (0.0-1.0)
    """
    trust = metadata.get('trust_score', 0.8)
    if isinstance(trust, str):
        try:
            trust = float(trust)
        except ValueError:
            trust = 0.8
    return float(trust)


def extract_importance_score(metadata: Dict[str, Any]) -> float:
    """
    Extract importance score from metadata
    
    Args:
        metadata: Frontmatter metadata
    
    Returns:
        Importance score (0.0-1.0)
    """
    importance = metadata.get('importance_score', 0.5)
    if isinstance(importance, str):
        try:
            importance = float(importance)
        except ValueError:
            importance = 0.5
    return float(importance)


def parse_note(file_path: Path) -> ParsedNote:
    """
    Parse an Obsidian note from a file
    
    Args:
        file_path: Path to the Markdown file
    
    Returns:
        ParsedNote instance
    
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file is not valid Markdown
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Note file not found: {file_path}")
    
    # Load file
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Parse frontmatter
    post = frontmatter.loads(content)
    metadata = dict(post.metadata) if post.metadata else {}
    
    # Extract information
    title = metadata.get('title', file_path.stem)
    wikilinks = extract_wikilinks(post.content)
    tags = extract_tags(post.content, metadata)
    domain = extract_domain(str(file_path), metadata)
    trust_score = extract_trust_score(metadata)
    importance_score = extract_importance_score(metadata)
    
    # Get file timestamps
    stat = file_path.stat()
    created = datetime.fromtimestamp(stat.st_ctime)
    modified = datetime.fromtimestamp(stat.st_mtime)
    
    # Calculate recency score (0-1, newer = higher)
    now = datetime.now()
    age_days = (now - modified).days
    if age_days < 7:
        recency_score = 1.0
    elif age_days < 30:
        recency_score = 0.8
    elif age_days < 90:
        recency_score = 0.6
    elif age_days < 180:
        recency_score = 0.4
    else:
        recency_score = 0.2
    
    # Use relative path to avoid filesystem length limits
    import os
    relative_path = os.path.relpath(file_path, start=Path.cwd())
    
    return ParsedNote(
        path=relative_path,
        title=title,
        content=post.content,
        metadata=metadata,
        wikilinks=wikilinks,
        tags=tags,
        domain=domain,
        trust_score=trust_score,
        importance_score=importance_score,
        recency_score=recency_score,
        created=created,
        modified=modified,
    )


def parse_note_from_string(content: str, path: str = "") -> ParsedNote:
    """
    Parse a note from a string (useful for testing)
    
    Args:
        content: Markdown content
        path: Optional file path
    
    Returns:
        ParsedNote instance
    """
    post = frontmatter.load(content)
    metadata = dict(post.metadata) if post.metadata else {}
    
    wikilinks = extract_wikilinks(post.content)
    tags = extract_tags(post.content, metadata)
    domain = extract_domain(path, metadata)
    trust_score = extract_trust_score(metadata)
    importance_score = extract_importance_score(metadata)
    
    return ParsedNote(
        path=path,
        title=metadata.get('title', 'Untitled'),
        content=post.content,
        metadata=metadata,
        wikilinks=wikilinks,
        tags=tags,
        domain=domain,
        trust_score=trust_score,
        importance_score=importance_score,
    )


def get_note_domain(file_path: Path) -> Optional[str]:
    """
    Quick function to get domain from file path
    
    Args:
        file_path: Path to the note
    
    Returns:
        Domain name or None
    """
    path_str = str(file_path).lower()
    for domain in ['user_data', 'base_1', 'base_2', 'base_3', 'base_4']:
        if f"/{domain}/" in path_str or f"\\{domain}\\" in path_str:
            return domain.upper()
    return None


def extract_all_metadata(file_path: Path) -> Dict[str, Any]:
    """
    Extract all metadata from a note file
    
    Args:
        file_path: Path to the note
    
    Returns:
        Dictionary with all extracted metadata
    """
    note = parse_note(file_path)
    return {
        "path": note.path,
        "title": note.title,
        "domain": note.domain,
        "tags": note.tags,
        "wikilinks": note.wikilinks,
        "metadata": note.metadata,
        "trust_score": note.trust_score,
        "importance_score": note.importance_score,
        "recency_score": note.recency_score,
        "created": note.created.isoformat() if note.created else None,
        "modified": note.modified.isoformat() if note.modified else None,
        "content_length": len(note.content),
    }
