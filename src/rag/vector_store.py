"""Vector storage module for the RAG system.

This module provides the VectorStore class for storing and querying embeddings
using FAISS for vector operations and SQLite for metadata persistence.
"""

import sqlite3
from pathlib import Path
from typing import List, Optional, Tuple

import faiss
import numpy as np

from .chunking import TextChunk


class VectorStore:
    """Stores embeddings with FAISS and metadata with SQLite.
    
    This class manages vector storage using FAISS for efficient similarity search
    and SQLite for persisting chunk metadata.
    
    Attributes:
        dimension: Dimension of embedding vectors.
        storage_path: Base path for index and metadata storage.
    
    Example:
        >>> store = VectorStore(dimension=384, storage_path=Path(".kiro/index"))
        >>> store.add_chunks(chunks, embeddings)
        >>> store.save(Path("index"))
        >>> store.load(Path("index"))
        >>> results = store.search(query_embedding, top_k=5)
    """
    
    def __init__(self, dimension: int = 384, storage_path: Optional[Path] = None):
        """Initialize the VectorStore.
        
        Args:
            dimension: Dimension of embedding vectors (default: 384).
            storage_path: Base path for storing index and metadata files.
        """
        self.dimension = dimension
        self.storage_path = storage_path or Path(".kiro/specs/local-file-rag/index")
        
        # FAISS index for embeddings
        self._index: Optional[faiss.Index] = None
        self._index = faiss.IndexFlatL2(dimension)  # L2 distance index
        
        # SQLite connection and cursor
        self._conn: Optional[sqlite3.Connection] = None
        self._cursor: Optional[sqlite3.Cursor] = None
        
        # Track chunk count for index consistency
        self._chunk_count: int = 0
    
    def _init_database(self, db_path: Path) -> None:
        """Initialize the SQLite database.
        
        Args:
            db_path: Path to the SQLite database file.
        """
        # Ensure parent directory exists
        db_path.parent.mkdir(parents=True, exist_ok=True)
        
        self._conn = sqlite3.connect(str(db_path))
        self._cursor = self._conn.cursor()
        
        # Create chunks table
        self._cursor.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY,
                text TEXT NOT NULL,
                source_file TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                start_token INTEGER NOT NULL,
                end_token INTEGER NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                token_count INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # Create index metadata table
        self._cursor.execute("""
            CREATE TABLE IF NOT EXISTS index_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)
        
        self._conn.commit()
    
    def _ensure_index(self) -> None:
        """Ensure FAISS index exists."""
        if self._index is None:
            self._index = faiss.IndexFlatL2(self.dimension)
    
    def add_chunks(self, chunks: List[TextChunk], embeddings: np.ndarray) -> None:
        """Add chunks and their embeddings to the store.
        
        Args:
            chunks: List of TextChunk objects to store.
            embeddings: 2D numpy array of embeddings (N x dimension).
        
        Raises:
            ValueError: If embeddings shape doesn't match chunks length or dimension.
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Number of chunks ({len(chunks)}) must match number of embeddings ({len(embeddings)})"
            )
        
        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be a 2D array")
        
        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension ({embeddings.shape[1]}) must match store dimension ({self.dimension})"
            )
        
        # Ensure index exists
        self._ensure_index()
        
        # Ensure database is initialized if we have a storage path
        if self.storage_path and not self._conn:
            db_path = self.storage_path / "metadata.db"
            self._init_database(db_path)
        
        # Add embeddings to FAISS index
        # Convert to float32 if needed
        embeddings_float32 = embeddings.astype('float32')
        self._index.add(embeddings_float32)
        
        # Store metadata in SQLite
        if self._cursor:
            start_id = self._chunk_count
            for i, chunk in enumerate(chunks):
                self._cursor.execute("""
                    INSERT INTO chunks (text, source_file, chunk_index, start_token, end_token, start_line, end_line, token_count)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    chunk.content,
                    str(chunk.file_path) if chunk.file_path else "",
                    start_id + i,
                    chunk.start_line,  # Using line numbers as token positions
                    chunk.end_line,
                    chunk.start_line,
                    chunk.end_line,
                    chunk.token_count
                ))
            
            self._conn.commit()
        
        self._chunk_count += len(chunks)
    
    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5
    ) -> List[Tuple[TextChunk, float]]:
        """Search for similar chunks using the query embedding.
        
        Args:
            query_embedding: The query embedding vector (1D array or 2D with single row).
            top_k: Number of results to return (default: 5).
        
        Returns:
            List of tuples containing (TextChunk, score) pairs.
            Score is distance-based (lower is better), will be converted to similarity.
        """
        if self._index is None or self._index.ntotal == 0:
            return []
        
        # Ensure query has correct shape (1 x dimension)
        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        query_embedding = query_embedding.astype('float32')
        
        # Search the index
        distances, indices = self._index.search(query_embedding, min(top_k, self._index.ntotal))
        
        results: List[Tuple[TextChunk, float]] = []
        
        if self._cursor:
            for dist, idx in zip(distances[0], indices[0]):
                if idx < 0:  # Invalid index
                    continue
                
                self._cursor.execute("""
                    SELECT text, source_file, start_line, end_line, token_count
                    FROM chunks WHERE id = ?
                """, (int(idx) + 1,))  # SQLite IDs are 1-indexed, convert numpy int to Python int
                
                row = self._cursor.fetchone()
                if row:
                    text, source_file, start_line, end_line, token_count = row
                    chunk = TextChunk(
                        content=text,
                        file_path=Path(source_file) if source_file else None,
                        start_line=start_line,
                        end_line=end_line,
                        token_count=token_count
                    )
                    
                    # Convert L2 distance to similarity score (0-1)
                    # Using exponential decay: similarity = exp(-distance)
                    # This maps distance 0 to similarity 1, large distances to ~0
                    # We also normalize by a typical max distance
                    max_dist = self.dimension ** 0.5  # Approximate max L2 distance
                    similarity = max(0.0, 1.0 - dist / max_dist)
                    
                    results.append((chunk, similarity))
        
        return results
    
    def save(self, index_path: Path) -> None:
        """Persist the index and metadata to disk.
        
        Args:
            index_path: Directory path where index files will be saved.
        """
        # Ensure directory exists
        index_path.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        if self._index is not None:
            index_file = index_path / "vector.index"
            faiss.write_index(self._index, str(index_file))
        
        # Save SQLite database
        if self._conn:
            db_path = index_path / "metadata.db"
            self._conn.close()
            
            # Reconnect to save to the target location
            self._conn = sqlite3.connect(str(db_path))
            self._cursor = self._conn.cursor()
            self._conn.commit()
    
    def load(self, index_path: Path) -> None:
        """Load the index and metadata from disk.
        
        Args:
            index_path: Directory path where index files are stored.
        
        Raises:
            FileNotFoundError: If index files don't exist at the given path.
        """
        index_file = index_path / "vector.index"
        db_path = index_path / "metadata.db"
        
        if not index_file.exists() or not db_path.exists():
            raise FileNotFoundError(f"Index not found at {index_path}")
        
        # Load FAISS index
        self._index = faiss.read_index(str(index_file))
        
        # Load SQLite database
        self._conn = sqlite3.connect(str(db_path))
        self._cursor = self._conn.cursor()
        
        # Get chunk count
        self._cursor.execute("SELECT COUNT(*) FROM chunks")
        self._chunk_count = self._cursor.fetchone()[0]
    
    def close(self) -> None:
        """Close database connections and clear resources."""
        if self._conn:
            self._conn.close()
            self._conn = None
            self._cursor = None
    
    @property
    def is_empty(self) -> bool:
        """Check if the store contains any chunks."""
        return self._index is None or self._index.ntotal == 0
    
    @property
    def total_chunks(self) -> int:
        """Get the total number of chunks in the store."""
        return self._chunk_count
    
    def __del__(self):
        """Cleanup on deletion."""
        self.close()


def create_vector_store(
    dimension: int = 384,
    storage_path: Optional[Path] = None
) -> VectorStore:
    """Convenience function to create a VectorStore instance.
    
    Args:
        dimension: Dimension of embedding vectors.
        storage_path: Base path for storing index and metadata.
    
    Returns:
        A new VectorStore instance.
    """
    return VectorStore(dimension=dimension, storage_path=storage_path)