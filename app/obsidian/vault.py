"""
Obsidian Vault module
Manages access to Obsidian notes and vault structure
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from datetime import datetime

import frontmatter
import yaml

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.indexing.markdown_parser import parse_note, ParsedNote
from app.indexing.chunker import chunk_note, Chunk


logger = get_logger("vault")


@dataclass
class VaultStats:
    """Statistics about an Obsidian vault"""
    total_notes: int = 0
    total_chunks: int = 0
    by_domain: Dict[str, int] = field(default_factory=dict)
    by_tag: Dict[str, int] = field(default_factory=dict)
    by_status: Dict[str, int] = field(default_factory=dict)
    total_wikilinks: int = 0
    unique_wikilinks: int = 0
    last_updated: Optional[datetime] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_notes": self.total_notes,
            "total_chunks": self.total_chunks,
            "by_domain": self.by_domain,
            "by_tag": self.by_tag,
            "by_status": self.by_status,
            "total_wikilinks": self.total_wikilinks,
            "unique_wikilinks": self.unique_wikilinks,
            "last_updated": self.last_updated.isoformat() if self.last_updated else None,
        }


@dataclass
class NoteInfo:
    """Information about a single note"""
    path: Path
    title: str
    domain: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    wikilinks: List[str] = field(default_factory=list)
    status: str = "draft"
    trust_score: float = 0.8
    importance_score: float = 0.5
    recency_score: float = 0.5
    created: Optional[datetime] = None
    modified: Optional[datetime] = None
    chunk_count: int = 0
    word_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": str(self.path),
            "title": self.title,
            "domain": self.domain,
            "tags": self.tags,
            "wikilinks": self.wikilinks,
            "status": self.status,
            "trust_score": self.trust_score,
            "importance_score": self.importance_score,
            "recency_score": self.recency_score,
            "created": self.created.isoformat() if self.created else None,
            "modified": self.modified.isoformat() if self.modified else None,
            "chunk_count": self.chunk_count,
            "word_count": self.word_count,
            "metadata": self.metadata,
        }


class ObsidianVault:
    """
    Manages an Obsidian vault and provides access to notes
    """
    
    def __init__(self, vault_path: Optional[Path] = None):
        self.settings = get_settings()
        self.vault_path = vault_path or Path(self.settings.vault.path)
        self.auto_generated_path = Path(self.settings.vault.auto_generated_path)
        
        # Cache
        self._note_cache: Dict[str, NoteInfo] = {}
        self._stats: Optional[VaultStats] = None
        
        logger.info("Obsidian vault initialized", path=str(self.vault_path))
    
    def _get_domain_from_path(self, path: Path) -> Optional[str]:
        """Get domain from note path"""
        relative = path.relative_to(self.vault_path)
        parts = list(relative.parts)
        if parts:
            domain = parts[0].upper()
            if domain in ["USER_DATA", "BASE_1", "BASE_2", "BASE_3", "BASE_4"]:
                return domain
        return None
    
    def list_notes(self, domain: Optional[str] = None, recursive: bool = True) -> List[Path]:
        """
        List all Markdown notes in the vault
        
        Args:
            domain: Filter by base (USER_DATA, BASE_1, BASE_2, BASE_3, BASE_4)
            recursive: Search recursively
        
        Returns:
            List of Path objects
        """
        notes = []
        
        if domain:
            # Search in specific domain
            domain_path = self.vault_path / domain
            if domain_path.exists():
                notes.extend(domain_path.rglob("*.md"))
        else:
            # Search entire vault
            notes.extend(self.vault_path.rglob("*.md"))
        
        # Exclude auto-generated
        auto_gen_str = str(self.auto_generated_path)
        notes = [p for p in notes if auto_gen_str not in str(p)]
        
        return sorted(set(notes))
    
    def get_note(self, path: Path) -> Optional[NoteInfo]:
        """
        Get information about a note
        
        Args:
            path: Path to the note
        
        Returns:
            NoteInfo or None if not found
        """
        path_str = str(path)
        
        if path_str in self._note_cache:
            return self._note_cache[path_str]
        
        if not path.exists():
            return None
        
        try:
            parsed = parse_note(path)
            
            # Calculate word count
            words = len(parsed.content.split())
            
            # Create NoteInfo
            note_info = NoteInfo(
                path=path,
                title=parsed.title,
                domain=parsed.domain,
                tags=parsed.tags,
                wikilinks=parsed.wikilinks,
                status=parsed.metadata.get("status", "draft"),
                trust_score=parsed.trust_score,
                importance_score=parsed.importance_score,
                recency_score=parsed.recency_score,
                created=parsed.created,
                modified=parsed.modified,
                chunk_count=0,
                word_count=words,
                metadata=parsed.metadata,
            )
            
            self._note_cache[path_str] = note_info
            return note_info
            
        except Exception as e:
            logger.error("Failed to parse note", path=str(path), error=str(e))
            return None
    
    def get_note_with_chunks(self, path: Path, chunk_size: int = 800, overlap: int = 120) -> Tuple[Optional[NoteInfo], List[Chunk]]:
        """
        Get note info and its chunks
        
        Args:
            path: Path to the note
            chunk_size: Chunk size
            overlap: Overlap between chunks
        
        Returns:
            Tuple of (NoteInfo, List[Chunk])
        """
        note_info = self.get_note(path)
        if not note_info:
            return None, []
        
        try:
            parsed = parse_note(path)
            chunks = chunk_note(parsed, chunk_size=chunk_size, overlap=overlap)
            note_info.chunk_count = len(chunks)
            return note_info, chunks
        except Exception as e:
            logger.error("Failed to chunk note", path=str(path), error=str(e))
            return note_info, []
    
    def get_notes_by_domain(self, domain: str) -> List[NoteInfo]:
        """
        Get all notes in a specific domain
        
        Args:
            domain: Domain name
        
        Returns:
            List of NoteInfo
        """
        notes = []
        paths = self.list_notes(domain=domain)
        
        for path in paths:
            note_info = self.get_note(path)
            if note_info:
                notes.append(note_info)
        
        return notes
    
    def get_notes_by_tag(self, tag: str) -> List[NoteInfo]:
        """
        Get all notes with a specific tag
        
        Args:
            tag: Tag to search for
        
        Returns:
            List of NoteInfo
        """
        notes = []
        paths = self.list_notes()
        
        for path in paths:
            note_info = self.get_note(path)
            if note_info and tag.lower() in [t.lower() for t in note_info.tags]:
                notes.append(note_info)
        
        return notes
    
    def get_notes_by_wikilink(self, link: str) -> List[NoteInfo]:
        """
        Get all notes that link to a specific wikilink
        
        Args:
            link: Wikilink to search for
        
        Returns:
            List of NoteInfo
        """
        notes = []
        paths = self.list_notes()
        
        for path in paths:
            note_info = self.get_note(path)
            if note_info and link in note_info.wikilinks:
                notes.append(note_info)
        
        return notes
    
    def get_stats(self, refresh: bool = False) -> VaultStats:
        """
        Get statistics about the vault
        
        Args:
            refresh: Force refresh of statistics
        
        Returns:
            VaultStats
        """
        if self._stats is not None and not refresh:
            return self._stats
        
        stats = VaultStats()
        paths = self.list_notes()
        
        stats.total_notes = len(paths)
        
        all_wikilinks: Set[str] = set()
        
        for path in paths:
            note_info = self.get_note(path)
            if not note_info:
                continue
            
            # Update domain stats
            if note_info.domain:
                stats.by_domain[note_info.domain] = stats.by_domain.get(note_info.domain, 0) + 1
            
            # Update tag stats
            for tag in note_info.tags:
                stats.by_tag[tag] = stats.by_tag.get(tag, 0) + 1
            
            # Update status stats
            stats.by_status[note_info.status] = stats.by_status.get(note_info.status, 0) + 1
            
            # Collect wikilinks
            all_wikilinks.update(note_info.wikilinks)
            stats.total_wikilinks += len(note_info.wikilinks)
            
            stats.total_chunks += note_info.chunk_count
        
        stats.unique_wikilinks = len(all_wikilinks)
        stats.last_updated = datetime.now()
        
        self._stats = stats
        return stats
    
    def search(self, query: str, limit: int = 10) -> List[NoteInfo]:
        """
        Simple text search in notes
        
        Args:
            query: Search query
            limit: Maximum number of results
        
        Returns:
            List of matching NoteInfo
        """
        query_lower = query.lower()
        results = []
        
        paths = self.list_notes()
        for path in paths:
            note_info = self.get_note(path)
            if not note_info:
                continue
            
            # Check title
            if query_lower in note_info.title.lower():
                results.append(note_info)
                continue
            
            # Check content
            try:
                parsed = parse_note(path)
                if query_lower in parsed.content.lower():
                    results.append(note_info)
            except:
                pass
            
            if len(results) >= limit:
                break
        
        return results
    
    def get_recent_notes(self, days: int = 30, limit: int = 10) -> List[NoteInfo]:
        """
        Get recently modified notes
        
        Args:
            days: Number of days to look back
            limit: Maximum number of results
        
        Returns:
            List of NoteInfo sorted by modification date
        """
        import time
        
        cutoff = time.time() - (days * 24 * 60 * 60)
        results = []
        
        paths = self.list_notes()
        for path in paths:
            note_info = self.get_note(path)
            if not note_info or not note_info.modified:
                continue
            
            mod_time = note_info.modified.timestamp()
            if mod_time >= cutoff:
                results.append(note_info)
        
        # Sort by modification date descending
        results.sort(key=lambda x: x.modified.timestamp() if x.modified else 0, reverse=True)
        
        return results[:limit]
    
    def get_popular_notes(self, limit: int = 10) -> List[NoteInfo]:
        """
        Get most important notes (by importance_score * usage_frequency)
        
        Args:
            limit: Maximum number of results
        
        Returns:
            List of NoteInfo sorted by popularity
        """
        notes = []
        paths = self.list_notes()
        
        for path in paths:
            note_info = self.get_note(path)
            if not note_info:
                continue
            
            # Calculate popularity score
            usage = note_info.metadata.get("usage_frequency", 0)
            popularity = note_info.importance_score * usage
            note_info.metadata["_popularity"] = popularity
            notes.append(note_info)
        
        notes.sort(key=lambda x: x.metadata.get("_popularity", 0), reverse=True)
        
        return notes[:limit]
    
    def clear_cache(self) -> None:
        """Clear the note cache"""
        self._note_cache.clear()
        self._stats = None


class MultiVaultManager:
    """
    Manages multiple Obsidian vaults
    """
    
    def __init__(self):
        self.vaults: Dict[str, ObsidianVault] = {}
    
    def add_vault(self, name: str, vault_path: Path) -> None:
        """Add a vault"""
        self.vaults[name] = ObsidianVault(vault_path)
    
    def get_vault(self, name: str) -> Optional[ObsidianVault]:
        """Get a vault by name"""
        return self.vaults.get(name)
    
    def search_all(self, query: str, limit: int = 10) -> Dict[str, List[NoteInfo]]:
        """Search across all vaults"""
        results = {}
        for name, vault in self.vaults.items():
            results[name] = vault.search(query, limit)
        return results


def get_vault(vault_path: Optional[Path] = None) -> ObsidianVault:
    """
    Get the default Obsidian vault
    
    Args:
        vault_path: Optional path to vault
    
    Returns:
        ObsidianVault instance
    """
    return ObsidianVault(vault_path)
