"""
Chunking module for splitting notes into manageable pieces
"""
import re
from dataclasses import dataclass, field
from typing import List, Optional, Callable

from .markdown_parser import ParsedNote


@dataclass
class Chunk:
    """Represents a chunk of a note"""
    text: str
    note_path: str
    chunk_index: int
    metadata: dict = field(default_factory=dict)
    start_char: int = 0
    end_char: int = 0
    
    def to_dict(self) -> dict:
        """Convert to dictionary"""
        return {
            "text": self.text,
            "note_path": self.note_path,
            "chunk_index": self.chunk_index,
            "metadata": self.metadata,
            "start_char": self.start_char,
            "end_char": self.end_char,
        }


def get_default_chunk_separator() -> str:
    """Get the default separator for chunking"""
    return "\n\n"


def split_text(text: str, chunk_size: int, overlap: int, separator: str = "\n\n") -> List[str]:
    """
    Split text into chunks with overlap, respecting sentence boundaries
    
    Args:
        text: Text to split
        chunk_size: Size of each chunk in characters
        overlap: Overlap between chunks in characters
        separator: Preferred separator for splitting
    
    Returns:
        List of text chunks
    """
    if not text or len(text) <= chunk_size:
        return [text] if text.strip() else []
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        # If we're at the end, just take the rest
        if end >= len(text):
            chunk = text[start:].strip()
            if chunk:
                chunks.append(chunk)
            break
        
        # Try to find a good split point
        split_pos = find_split_point(text, end, start, separator)
        
        chunk = text[start:split_pos].strip()
        if chunk:
            chunks.append(chunk)
        
        # Move start forward (with overlap)
        start = split_pos - overlap
        if start <= 0:
            start = 0
        
        # Prevent infinite loop
        if start >= len(text):
            break
    
    return chunks


def find_split_point(text: str, ideal_pos: int, min_pos: int, separator: str) -> int:
    """
    Find a good split point near ideal_pos
    
    Args:
        text: Full text
        ideal_pos: Ideal position to split at
        min_pos: Minimum position to accept
        separator: Preferred separator
    
    Returns:
        Position to split at
    """
    # Search forward for separator
    for i in range(ideal_pos, min(ideal_pos + 100, len(text))):
        if text[i] in separator:
            return i
    
    # Search backward for separator
    for i in range(ideal_pos - 1, max(min_pos, ideal_pos - 100) - 1, -1):
        if text[i] in separator:
            return i + 1  # Split after the separator
    
    # If no separator found, split at sentence boundary
    sentence_endings = ['.', '!', '?']
    for i in range(ideal_pos, min(ideal_pos + 50, len(text))):
        if text[i] in sentence_endings:
            return i + 1
    
    for i in range(ideal_pos - 1, max(min_pos, ideal_pos - 50) - 1, -1):
        if text[i] in sentence_endings:
            return i + 1
    
    # Fallback to ideal position
    return ideal_pos


def chunk_note(
    note: ParsedNote,
    chunk_size: int = 800,
    overlap: int = 120,
    separator: str = "\n\n",
    include_metadata: bool = True,
) -> List[Chunk]:
    """
    Split a note into chunks
    
    Args:
        note: Parsed note to chunk
        chunk_size: Size of each chunk in characters
        overlap: Overlap between chunks in characters
        separator: Separator for splitting text
        include_metadata: Whether to include note metadata in each chunk
    
    Returns:
        List of Chunk objects
    """
    chunks = []
    text = note.content
    
    if not text.strip():
        return chunks
    
    # Split text into raw chunks
    raw_chunks = split_text(text, chunk_size, overlap, separator)
    
    # Create Chunk objects
    start_char = 0
    for idx, chunk_text in enumerate(raw_chunks):
        end_char = start_char + len(chunk_text)
        
        # Build metadata
        metadata = {}
        if include_metadata:
            metadata.update(note.metadata)
            metadata.update({
                'title': note.title,
                'wikilinks': note.wikilinks,
                'tags': note.tags,
                'domain': note.domain,
                'trust_score': note.trust_score,
                'importance_score': note.importance_score,
                'recency_score': note.recency_score,
                'note_path': note.path,
                'chunk_index': idx,
                'total_chunks': len(raw_chunks),
            })
        
        chunk = Chunk(
            text=chunk_text,
            note_path=note.path,
            chunk_index=idx,
            metadata=metadata,
            start_char=start_char,
            end_char=end_char,
        )
        chunks.append(chunk)
        
        # Update start_char for next chunk (with overlap)
        start_char = end_char - overlap
        if start_char < 0:
            start_char = 0
    
    return chunks


def chunk_note_semantic(
    note: ParsedNote,
    chunk_size: int = 800,
    overlap: int = 120,
    separator: str = "\n\n",
) -> List[Chunk]:
    """
    Split a note into semantic chunks (by paragraphs/sections)
    
    Args:
        note: Parsed note to chunk
        chunk_size: Maximum size per chunk
        overlap: Overlap between chunks
        separator: Separator for splitting
    
    Returns:
        List of Chunk objects
    """
    # Split by paragraphs first
    paragraphs = re.split(r'\n\n+', note.content)
    paragraphs = [p.strip() for p in paragraphs if p.strip()]
    
    if not paragraphs:
        return []
    
    chunks = []
    current_chunk = []
    current_size = 0
    chunk_idx = 0
    
    for para in paragraphs:
        para_size = len(para)
        
        # If paragraph is too big, split it
        if para_size > chunk_size + overlap:
            para_chunks = split_text(para, chunk_size, overlap, separator)
            for para_chunk in para_chunks:
                if current_chunk and current_size + len(para_chunk) + 1 <= chunk_size:
                    current_chunk.append(para_chunk)
                    current_size += len(para_chunk) + 1
                else:
                    if current_chunk:
                        chunks.append(Chunk(
                            text=' '.join(current_chunk),
                            note_path=note.path,
                            chunk_index=chunk_idx,
                            metadata={
                                'title': note.title,
                                'domain': note.domain,
                                'trust_score': note.trust_score,
                                'importance_score': note.importance_score,
                            }
                        ))
                        chunk_idx += 1
                    current_chunk = [para_chunk]
                    current_size = len(para_chunk)
            continue
        
        # Add paragraph to current chunk
        if current_chunk and current_size + para_size + 1 <= chunk_size:
            current_chunk.append(para)
            current_size += para_size + 1
        else:
            if current_chunk:
                chunks.append(Chunk(
                    text=' '.join(current_chunk),
                    note_path=note.path,
                    chunk_index=chunk_idx,
                    metadata={
                        'title': note.title,
                        'domain': note.domain,
                        'trust_score': note.trust_score,
                        'importance_score': note.importance_score,
                    }
                ))
                chunk_idx += 1
            current_chunk = [para]
            current_size = para_size
    
    # Add last chunk
    if current_chunk:
        chunks.append(Chunk(
            text=' '.join(current_chunk),
            note_path=note.path,
            chunk_index=chunk_idx,
            metadata={
                'title': note.title,
                'domain': note.domain,
                'trust_score': note.trust_score,
                'importance_score': note.importance_score,
            }
        ))
    
    return chunks


class ChunkingStrategy:
    """
    Strategy pattern for different chunking approaches
    """
    
    def __init__(self, chunk_size: int = 800, overlap: int = 120):
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk(self, note: ParsedNote) -> List[Chunk]:
        """Chunk the note using this strategy"""
        raise NotImplementedError


class BasicChunkingStrategy(ChunkingStrategy):
    """Basic character-based chunking"""
    
    def __init__(self, chunk_size: int = 800, overlap: int = 120, separator: str = "\n\n"):
        super().__init__(chunk_size, overlap)
        self.separator = separator
    
    def chunk(self, note: ParsedNote) -> List[Chunk]:
        return chunk_note(note, self.chunk_size, self.overlap, self.separator)


class SemanticChunkingStrategy(ChunkingStrategy):
    """Semantic paragraph-based chunking"""
    
    def chunk(self, note: ParsedNote) -> List[Chunk]:
        return chunk_note_semantic(note, self.chunk_size, self.overlap)


class HierarchicalChunkingStrategy(ChunkingStrategy):
    """
    Hierarchical chunking: first by sections, then by paragraphs
    Useful for well-structured documents
    """
    
    def __init__(self, chunk_size: int = 800, overlap: int = 120, 
                 max_section_size: int = 2000):
        super().__init__(chunk_size, overlap)
        self.max_section_size = max_section_size
    
    def chunk(self, note: ParsedNote) -> List[Chunk]:
        # Split by sections (Markdown headers)
        sections = re.split(r'(?m)^#{1,6}\s+.*$', note.content)
        sections = [s.strip() for s in sections if s.strip()]
        
        chunks = []
        chunk_idx = 0
        
        for section in sections:
            # Split section into chunks
            section_chunks = split_text(
                section, 
                min(self.chunk_size, self.max_section_size),
                self.overlap
            )
            
            for chunk_text in section_chunks:
                chunks.append(Chunk(
                    text=chunk_text,
                    note_path=note.path,
                    chunk_index=chunk_idx,
                    metadata={
                        'title': note.title,
                        'domain': note.domain,
                        'trust_score': note.trust_score,
                        'importance_score': note.importance_score,
                        'section': section[:50] + '...' if len(section) > 50 else section,
                    }
                ))
                chunk_idx += 1
        
        return chunks


def get_chunking_strategy(strategy: str = "basic", **kwargs) -> ChunkingStrategy:
    """
    Factory function for chunking strategies
    
    Args:
        strategy: Strategy name ('basic', 'semantic', 'hierarchical')
        kwargs: Additional arguments for the strategy
    
    Returns:
        ChunkingStrategy instance
    """
    strategies = {
        "basic": BasicChunkingStrategy,
        "semantic": SemanticChunkingStrategy,
        "hierarchical": HierarchicalChunkingStrategy,
    }
    
    strategy_class = strategies.get(strategy, BasicChunkingStrategy)
    return strategy_class(**kwargs)
