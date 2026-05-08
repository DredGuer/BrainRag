"""
Wikilinks module
Handles extraction, resolution, and management of Obsidian wikilinks
"""
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.indexing.markdown_parser import extract_wikilinks as extract_from_content


logger = get_logger("wikilinks")


# Wikilink pattern: [[link|alias]] or [[link]]
WIKILINK_PATTERN = re.compile(r'\[\[([^\]]+)\]\]')

# Pattern to extract link and alias: [[link|alias]]
WIKILINK_WITH_ALIAS_PATTERN = re.compile(r'\[\[([^|\]]+)\|([^\]]+)\]\]')

# Pattern for simple link: [[link]]
WIKILINK_SIMPLE_PATTERN = re.compile(r'\[\[([^|\]]+)\]\]')


@dataclass
class Wikilink:
    """Represents an Obsidian wikilink"""
    target: str
    alias: Optional[str] = None
    display_text: str = ""
    
    def __post_init__(self):
        if self.alias is None:
            self.display_text = self.target
        else:
            self.display_text = self.alias
    
    @property
    def is_valid(self) -> bool:
        """Check if the wikilink is valid"""
        return bool(self.target.strip())
    
    def to_markdown(self) -> str:
        """Convert back to Markdown wikilink"""
        if self.alias:
            return f"[[{self.target}|{self.alias}]]"
        return f"[[{self.target}]]"
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "target": self.target,
            "alias": self.alias,
            "display_text": self.display_text,
        }


@dataclass
class LinkResolution:
    """Result of resolving a wikilink"""
    wikilink: Wikilink
    resolved_path: Optional[Path] = None
    exists: bool = False
    note_title: Optional[str] = None
    is_absolute: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "wikilink": self.wikilink.to_dict(),
            "resolved_path": str(self.resolved_path) if self.resolved_path else None,
            "exists": self.exists,
            "note_title": self.note_title,
            "is_absolute": self.is_absolute,
        }


class WikilinkResolver:
    """
    Resolves Obsidian wikilinks to actual file paths
    """
    
    def __init__(self, vault_path: Optional[Path] = None):
        self.settings = get_settings()
        self.vault_path = vault_path or Path(self.settings.vault.path)
        self._note_title_cache: Dict[str, Path] = {}
        self._build_cache()
    
    def _build_cache(self) -> None:
        """Build cache of note titles to paths"""
        self._note_title_cache.clear()
        
        # Find all markdown files
        md_files = list(self.vault_path.rglob("*.md"))
        
        for md_file in md_files:
            try:
                # Extract title from filename (without extension)
                title = md_file.stem
                self._note_title_cache[title.lower()] = md_file
                
                # Also try to extract from frontmatter
                import frontmatter
                with open(md_file, 'r', encoding='utf-8') as f:
                    post = frontmatter.load(f)
                    if post.metadata and 'title' in post.metadata:
                        title = post.metadata['title']
                        self._note_title_cache[title.lower()] = md_file
            except Exception as e:
                logger.debug("Failed to cache note title", path=str(md_file), error=str(e))
    
    def extract_wikilinks(self, content: str) -> List[Wikilink]:
        """
        Extract all wikilinks from content
        
        Args:
            content: Markdown content
        
        Returns:
            List of Wikilink objects
        """
        wikilinks = []
        
        for match in WIKILINK_PATTERN.finditer(content):
            full_link = match.group(1)
            
            # Check for alias
            if '|' in full_link:
                parts = full_link.split('|', 1)
                target = parts[0].strip()
                alias = parts[1].strip()
            else:
                target = full_link.strip()
                alias = None
            
            wikilink = Wikilink(target=target, alias=alias)
            if wikilink.is_valid:
                wikilinks.append(wikilink)
        
        return wikilinks
    
    def extract_wikilink_targets(self, content: str) -> List[str]:
        """
        Extract just the targets from wikilinks (without aliases)
        
        Args:
            content: Markdown content
        
        Returns:
            List of target strings
        """
        return [wl.target for wl in self.extract_wikilinks(content)]
    
    def resolve_wikilink(self, wikilink: Wikilink, source_path: Optional[Path] = None) -> LinkResolution:
        """
        Resolve a wikilink to a file path
        
        Args:
            wikilink: Wikilink to resolve
            source_path: Path of the source file (for relative resolution)
        
        Returns:
            LinkResolution with resolved path
        """
        target = wikilink.target
        
        # Try direct match by title
        resolved_path = self._note_title_cache.get(target.lower())
        
        if resolved_path:
            return LinkResolution(
                wikilink=wikilink,
                resolved_path=resolved_path,
                exists=True,
                note_title=resolved_path.stem,
            )
        
        # Try with .md extension
        target_with_ext = f"{target}.md"
        resolved_path = self._note_title_cache.get(target_with_ext.lower())
        
        if resolved_path:
            return LinkResolution(
                wikilink=wikilink,
                resolved_path=resolved_path,
                exists=True,
                note_title=resolved_path.stem,
            )
        
        # Try relative path from source
        if source_path:
            relative_path = self._resolve_relative(target, source_path)
            if relative_path and relative_path.exists():
                return LinkResolution(
                    wikilink=wikilink,
                    resolved_path=relative_path,
                    exists=True,
                    note_title=relative_path.stem,
                )
        
        # Try as subdirectory
        for path in self._note_title_cache.values():
            if target.lower() in str(path).lower():
                return LinkResolution(
                    wikilink=wikilink,
                    resolved_path=path,
                    exists=True,
                    note_title=path.stem,
                )
        
        # Not found
        return LinkResolution(
            wikilink=wikilink,
            resolved_path=None,
            exists=False,
        )
    
    def _resolve_relative(self, target: str, source_path: Path) -> Optional[Path]:
        """
        Resolve a relative wikilink from a source path
        
        Args:
            target: Wikilink target
            source_path: Source file path
        
        Returns:
            Resolved path or None
        """
        # Try various relative paths
        source_dir = source_path.parent
        
        # Try target.md in same directory
        candidate = source_dir / f"{target}.md"
        if candidate.exists():
            return candidate
        
        # Try target as directory
        candidate_dir = source_dir / target
        if candidate_dir.exists():
            # Look for index.md or main.md
            for index_file in ["index.md", "main.md", "README.md"]:
                index_path = candidate_dir / index_file
                if index_path.exists():
                    return index_path
        
        # Try target.md in subdirectories
        for subdir in source_dir.iterdir():
            if subdir.is_dir():
                candidate = subdir / f"{target}.md"
                if candidate.exists():
                    return candidate
        
        # Try absolute from vault root
        candidate = self.vault_path / f"{target}.md"
        if candidate.exists():
            return candidate
        
        return None
    
    def resolve_all_in_content(self, content: str, source_path: Optional[Path] = None) -> List[LinkResolution]:
        """
        Resolve all wikilinks in content
        
        Args:
            content: Markdown content
            source_path: Source file path
        
        Returns:
            List of LinkResolution
        """
        wikilinks = self.extract_wikilinks(content)
        return [self.resolve_wikilink(wl, source_path) for wl in wikilinks]
    
    def get_backlinks(self, target: str) -> List[Path]:
        """
        Get all notes that link to a target
        
        Args:
            target: Wikilink target to find backlinks for
        
        Returns:
            List of Path objects linking to the target
        """
        backlinks = []
        
        md_files = list(self.vault_path.rglob("*.md"))
        
        for md_file in md_files:
            try:
                with open(md_file, 'r', encoding='utf-8') as f:
                    content = f.read()
                
                wikilinks = self.extract_wikilink_targets(content)
                if target in wikilinks:
                    backlinks.append(md_file)
            except Exception as e:
                logger.debug("Failed to check backlinks", path=str(md_file), error=str(e))
        
        return backlinks
    
    def get_graph_connections(self, note_path: Path) -> Dict[str, List[Path]]:
        """
        Get incoming and outgoing connections for a note
        
        Args:
            note_path: Path to the note
        
        Returns:
            Dictionary with 'incoming' and 'outgoing' connections
        """
        note_title = note_path.stem
        
        # Get incoming (backlinks)
        incoming = self.get_backlinks(note_title)
        
        # Get outgoing (wikilinks from this note)
        outgoing = []
        try:
            with open(note_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            wikilinks = self.extract_wikilink_targets(content)
            for link in wikilinks:
                resolution = self.resolve_wikilink(Wikilink(target=link), note_path)
                if resolution.resolved_path:
                    outgoing.append(resolution.resolved_path)
        except Exception as e:
            logger.debug("Failed to get outgoing links", path=str(note_path), error=str(e))
        
        return {
            "incoming": incoming,
            "outgoing": outgoing,
        }
    
    def refresh_cache(self) -> None:
        """Refresh the note title cache"""
        self._build_cache()


# Singleton resolver instance
_resolver: Optional[WikilinkResolver] = None


def get_wikilink_resolver() -> WikilinkResolver:
    """Get the global WikilinkResolver instance"""
    global _resolver
    if _resolver is None:
        _resolver = WikilinkResolver()
    return _resolver


def extract_wikilinks(content: str) -> List[str]:
    """
    Extract wikilink targets from content (simple version)
    
    Args:
        content: Markdown content
    
    Returns:
        List of wikilink target strings
    """
    return extract_from_content(content)


def resolve_wikilinks(
    content: str,
    source_path: Optional[Path] = None,
) -> List[LinkResolution]:
    """
    Extract and resolve all wikilinks in content
    
    Args:
        content: Markdown content
        source_path: Source file path
    
    Returns:
        List of resolved wikilinks
    """
    resolver = get_wikilink_resolver()
    return resolver.resolve_all_in_content(content, source_path)


def find_orphaned_links(self, vault_path: Optional[Path] = None) -> List[Tuple[str, Path]]:
    """
    Find wikilinks that don't point to existing notes
    
    Args:
        vault_path: Path to vault
    
    Returns:
        List of (broken_link, source_path) tuples
    """
    resolver = WikilinkResolver(vault_path)
    broken_links = []
    
    md_files = list(resolver.vault_path.rglob("*.md"))
    
    for md_file in md_files:
        try:
            with open(md_file, 'r', encoding='utf-8') as f:
                content = f.read()
            
            wikilinks = resolver.extract_wikilinks(content)
            for wl in wikilinks:
                resolution = resolver.resolve_wikilink(wl, md_file)
                if not resolution.exists:
                    broken_links.append((wl.target, md_file))
        except Exception as e:
            logger.debug("Failed to check for broken links", path=str(md_file), error=str(e))
    
    return broken_links
