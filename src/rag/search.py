"""Search module for the RAG system.

This module provides the SearchEngine class for semantic search
across indexed file contents.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .chunking import TextChunk, TextChunker
from .discovery import FileDiscovery
from .embeddings import EmbeddingGenerator
from .vector_store import VectorStore


@dataclass
class SearchResult:
    """Represents a search result with source information.
    
    Attributes:
        content: The text content of the matching chunk.
        file_path: Path to the source file.
        start_line: Line number where the chunk starts (1-indexed).
        end_line: Line number where the chunk ends (1-indexed).
        score: Similarity score between 0 and 1 (higher is better).
    """
    content: str
    file_path: Path
    start_line: int
    end_line: int
    score: float
    
    def __repr__(self) -> str:
        """String representation of SearchResult."""
        return (
            f"SearchResult(file_path={self.file_path}, "
            f"lines={self.start_line}-{self.end_line}, score={self.score:.3f})"
        )


class SearchEngine:
    """Search engine combining embedding generation and vector storage.
    
    This class provides semantic search capabilities by:
    1. Discovering files in a directory
    2. Chunking file contents
    3. Generating embeddings for chunks
    4. Storing embeddings in a vector store
    5. Searching by computing similarity to query embeddings
    
    Attributes:
        embedder: The embedding generator for text.
        vector_store: The vector store for embeddings.
        chunker: The text chunker for splitting files.
        discovery: The file discovery for finding files to index.
    
    Example:
        >>> engine = SearchEngine()
        >>> engine.index_directory(Path("my_project"))
        >>> results = engine.search("how to authenticate users", top_k=5)
        >>> for result in results:
        ...     print(f"{result.file_path}:{result.start_line} - {result.score:.3f}")
    """
    
    DEFAULT_TOP_K = 5
    INDEX_PATH = Path(".kiro/specs/local-file-rag/index")
    
    def __init__(
        self,
        embedder: Optional[EmbeddingGenerator] = None,
        vector_store: Optional[VectorStore] = None,
        chunk_size: int = 500,
        overlap: int = 50
    ):
        """Initialize the SearchEngine.
        
        Args:
            embedder: Optional EmbeddingGenerator instance. Creates default if not provided.
            vector_store: Optional VectorStore instance. Creates default if not provided.
            chunk_size: Maximum tokens per chunk for indexing (default: 500).
            overlap: Token overlap between chunks (default: 50).
        """
        self.embedder = embedder or EmbeddingGenerator()
        self.vector_store = vector_store or VectorStore(dimension=self.embedder.dimension)
        self.chunker = TextChunker(chunk_size=chunk_size, overlap=overlap)
        self.discovery: Optional[FileDiscovery] = None
        self._indexed = False
    
    @property
    def is_indexed(self) -> bool:
        """Check if the engine has an index."""
        return self._indexed and not self.vector_store.is_empty
    
    def index_directory(self, directory_path: Path | str) -> int:
        """Discover, chunk, embed, and store all files in a directory.
        
        This method:
        1. Discovers all supported files in the directory
        2. Chunks each file's content
        3. Generates embeddings for all chunks
        4. Stores embeddings in the vector store
        
        Args:
            directory_path: Path to the directory to index.
        
        Returns:
            Number of chunks indexed.
        
        Raises:
            ValueError: If directory_path is not a valid directory.
            IOError: If files cannot be read.
        """
        dir_path = Path(directory_path)
        
        if not dir_path.is_dir():
            raise ValueError(f"Directory not found: {directory_path}")
        
        # Initialize file discovery
        self.discovery = FileDiscovery(dir_path)
        
        # Discover all files
        files = self.discovery.discover_files()
        
        if not files:
            # No files found, but not an error
            self._indexed = True
            return 0
        
        # Collect all chunks from all files
        all_chunks: List[TextChunk] = []
        
        for file_path in files:
            try:
                chunks = self.chunker.chunk_file(file_path)
                all_chunks.extend(chunks)
            except (IOError, OSError) as e:
                # Skip files that can't be read
                print(f"Warning: Could not read {file_path}: {e}")
                continue
        
        if not all_chunks:
            self._indexed = True
            return 0
        
        # Generate embeddings for all chunks
        texts = [chunk.content for chunk in all_chunks]
        embeddings = self.embedder.encode(texts)
        
        # Add chunks and embeddings to vector store
        self.vector_store.add_chunks(all_chunks, embeddings)
        
        # Mark as indexed
        self._indexed = True
        
        return len(all_chunks)
    
    def search(self, query: str, top_k: int = 5) -> List[SearchResult]:
        """Perform semantic search for the given query.
        
        Generates an embedding for the query, searches the vector store
        for similar chunks, and returns results with source information.
        
        Args:
            query: The search query string.
            top_k: Number of results to return (default: 5).
        
        Returns:
            List of SearchResult objects sorted by similarity score (descending).
            Returns empty list if no results found or index is empty.
        """
        # Handle empty index
        if self.vector_store.is_empty:
            return []
        
        # Handle empty query
        if not query or not query.strip():
            return []
        
        # Ensure top_k is positive
        top_k = max(1, top_k)
        
        # Generate embedding for query
        query_embedding = self.embedder.encode_single(query)
        
        # Search vector store
        raw_results: List[Tuple[TextChunk, float]] = self.vector_store.search(
            query_embedding,
            top_k=top_k
        )
        
        # Convert to SearchResult objects
        results: List[SearchResult] = []
        for chunk, score in raw_results:
            # Validate score bounds (should already be 0-1, but ensure)
            score = max(0.0, min(1.0, score))
            
            results.append(SearchResult(
                content=chunk.content,
                file_path=chunk.file_path or Path(""),
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                score=score
            ))
        
        # Sort by score descending (highest similarity first)
        results.sort(key=lambda r: r.score, reverse=True)
        
        return results
    
    def save_index(self, index_path: Optional[Path] = None) -> None:
        """Save the index to disk.
        
        Args:
            index_path: Path to save the index. Uses default path if not provided.
        """
        path = index_path or self.INDEX_PATH
        self.vector_store.save(path)
    
    def load_index(self, index_path: Optional[Path] = None) -> bool:
        """Load the index from disk.
        
        Args:
            index_path: Path to load the index from. Uses default path if not provided.
        
        Returns:
            True if index was loaded successfully, False if no index exists.
        """
        path = index_path or self.INDEX_PATH
        
        try:
            self.vector_store.load(path)
            self._indexed = True
            return True
        except FileNotFoundError:
            return False
    
    def get_stats(self) -> dict:
        """Get statistics about the current index.
        
        Returns:
            Dictionary with index statistics.
        """
        return {
            "is_indexed": self._indexed,
            "total_chunks": self.vector_store.total_chunks,
            "is_empty": self.vector_store.is_empty,
            "embedding_dimension": self.embedder.dimension,
            "model": self.embedder.model_name
        }


def create_search_engine(
    dimension: int = 384,
    chunk_size: int = 500,
    overlap: int = 50
) -> SearchEngine:
    """Convenience function to create a SearchEngine instance.
    
    Args:
        dimension: Embedding dimension (default: 384).
        chunk_size: Maximum tokens per chunk (default: 500).
        overlap: Token overlap between chunks (default: 50).
    
    Returns:
        A new SearchEngine instance.
    """
    embedder = EmbeddingGenerator()
    vector_store = VectorStore(dimension=dimension)
    return SearchEngine(
        embedder=embedder,
        vector_store=vector_store,
        chunk_size=chunk_size,
        overlap=overlap
    )