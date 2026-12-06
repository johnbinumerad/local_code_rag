"""Text chunking module for the RAG system.

This module provides the TextChunker class for splitting text into overlapping chunks
suitable for embedding and retrieval.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import tiktoken


@dataclass
class TextChunk:
    """Represents a chunk of text with metadata for source tracing.
    
    Attributes:
        content: The actual text content of the chunk.
        file_path: Path to the source file (optional for standalone usage).
        start_line: Line number where this chunk starts (1-indexed).
        end_line: Line number where this chunk ends (1-indexed).
        token_count: Number of tokens in this chunk.
    """
    content: str
    file_path: Optional[Path] = None
    start_line: int = 1
    end_line: int = 1
    token_count: int = 0


class TextChunker:
    """Splits text into overlapping chunks for embedding and retrieval.
    
    Uses tiktoken with cl100k_base encoding for tokenization.
    
    Attributes:
        chunk_size: Maximum number of tokens per chunk (default: 500).
        overlap: Number of overlapping tokens between chunks (default: 50).
    
    Example:
        >>> chunker = TextChunker(chunk_size=500, overlap=50)
        >>> chunks = chunker.chunk_text("Your long text here...")
        >>> for chunk in chunks:
        ...     print(f"Lines {chunk.start_line}-{chunk.end_line}: {chunk.token_count} tokens")
    """
    
    def __init__(self, chunk_size: int = 500, overlap: int = 50):
        """Initialize the TextChunker.
        
        Args:
            chunk_size: Maximum number of tokens per chunk (default: 500).
            overlap: Number of overlapping tokens between chunks (default: 50).
        
        Raises:
            ValueError: If chunk_size <= 0 or overlap < 0 or overlap >= chunk_size.
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0:
            raise ValueError("overlap must be non-negative")
        if overlap >= chunk_size:
            raise ValueError("overlap must be less than chunk_size")
        
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._encoder = tiktoken.get_encoding("cl100k_base")
    
    def _tokenize(self, text: str) -> List[int]:
        """Tokenize text into token IDs.
        
        Args:
            text: Text to tokenize.
        
        Returns:
            List of token IDs.
        """
        return self._encoder.encode(text, disallowed_special=())
    
    def _token_count(self, text: str) -> int:
        """Count tokens in text.
        
        Args:
            text: Text to count tokens for.
        
        Returns:
            Number of tokens.
        """
        return len(self._tokenize(text))
    
    def chunk_text(
        self,
        text: str,
        file_path: Optional[Path] = None,
        start_line: int = 1
    ) -> List[TextChunk]:
        """Split text into overlapping chunks.
        
        Handles edge cases:
        - Empty text: Returns empty list
        - Text shorter than chunk_size: Returns single chunk
        
        Args:
            text: The text to chunk.
            file_path: Optional path to the source file for traceability.
            start_line: The line number in the file where text starts (1-indexed).
        
        Returns:
            List of TextChunk objects with metadata.
        """
        # Handle empty text
        if not text or not text.strip():
            return []
        
        tokens = self._tokenize(text)
        total_tokens = len(tokens)
        
        # Handle text shorter than chunk size
        if total_tokens <= self.chunk_size:
            return [TextChunk(
                content=text.strip(),
                file_path=file_path,
                start_line=start_line,
                end_line=start_line + text.count('\n'),
                token_count=total_tokens
            )]
        
        chunks: List[TextChunk] = []
        current_pos = 0
        
        while current_pos < total_tokens:
            # Calculate chunk boundaries
            chunk_end = min(current_pos + self.chunk_size, total_tokens)
            chunk_tokens = tokens[current_pos:chunk_end]
            
            # Decode tokens back to text
            chunk_content = self._encoder.decode(chunk_tokens)
            
            # Calculate line numbers for this chunk
            # Decode all text up to current position to find where we are in the original text
            prefix_tokens = tokens[:current_pos]
            prefix_text = self._encoder.decode(prefix_tokens)
            
            # Start line is original start_line + number of newlines in prefix
            chunk_start_line = start_line + prefix_text.count('\n')
            
            # End line is start line + newlines in this chunk segment
            chunk_end_line = chunk_start_line + chunk_content.count('\n')
            
            chunks.append(TextChunk(
                content=chunk_content.strip(),
                file_path=file_path,
                start_line=chunk_start_line,
                end_line=chunk_end_line,
                token_count=len(chunk_tokens)
            ))
            
            # Move position, accounting for overlap
            # Check if we've reached the end
            if chunk_end >= total_tokens:
                break
            
            # Move forward by chunk_size - overlap
            current_pos += (self.chunk_size - self.overlap)
        
        return chunks
    
    def chunk_file(self, file_path: Path) -> List[TextChunk]:
        """Read and chunk a file.
        
        Args:
            file_path: Path to the file to chunk.
        
        Returns:
            List of TextChunk objects.
        
        Raises:
            FileNotFoundError: If the file doesn't exist.
            IOError: If the file cannot be read.
        """
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        try:
            content = file_path.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            # Fallback to latin-1 if UTF-8 fails
            content = file_path.read_text(encoding='latin-1')
        
        return self.chunk_text(content, file_path=file_path, start_line=1)


def chunk_text_simple(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Convenience function to chunk text without metadata.
    
    Args:
        text: The text to chunk.
        chunk_size: Maximum tokens per chunk.
        overlap: Overlapping tokens between chunks.
    
    Returns:
        List of text chunks as strings.
    """
    chunker = TextChunker(chunk_size=chunk_size, overlap=overlap)
    chunks = chunker.chunk_text(text)
    return [chunk.content for chunk in chunks]