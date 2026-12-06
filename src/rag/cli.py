"""CLI interface for the RAG system.

This module provides the command-line interface for indexing files,
searching content, and asking questions.
"""

import click
from pathlib import Path
from typing import Optional

from . import __version__
from .config import (
    CHUNK_SIZE_TOKENS,
    CHUNK_OVERLAP_TOKENS,
    DEFAULT_TOP_K,
    MAX_TOP_K,
    INDEX_DIR,
)
from .embeddings import EmbeddingGenerator
from .search import SearchEngine
from .answer import AnswerGenerator, Answer
from .vector_store import VectorStore


class RAGCLI:
    """CLI handler for RAG commands.
    
    This class wires up the SearchEngine and AnswerGenerator to provide
    the CLI functionality for index, search, and ask commands.
    """
    
    def __init__(
        self,
        chunk_size: int = CHUNK_SIZE_TOKENS,
        overlap: int = CHUNK_OVERLAP_TOKENS,
    ):
        """Initialize the CLI handler.
        
        Args:
            chunk_size: Maximum tokens per chunk for indexing.
            overlap: Token overlap between chunks.
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._engine: Optional[SearchEngine] = None
        self._generator: Optional[AnswerGenerator] = None
    
    @property
    def engine(self) -> SearchEngine:
        """Get or create the SearchEngine instance."""
        if self._engine is None:
            self._engine = SearchEngine(
                chunk_size=self.chunk_size,
                overlap=self.overlap
            )
            # Try to load existing index
            self._engine.load_index(INDEX_DIR)
        return self._engine
    
    @property
    def generator(self) -> AnswerGenerator:
        """Get or create the AnswerGenerator instance."""
        if self._generator is None:
            self._generator = AnswerGenerator(search_engine=self.engine)
        return self._generator
    
    def index_command(
        self,
        workspace_path: Path,
        force: bool = False,
        show_progress: bool = True
    ) -> int:
        """Build or rebuild the index for a workspace.
        
        Args:
            workspace_path: Path to the workspace to index.
            force: If True, rebuild index even if one exists.
            show_progress: If True, show progress indicators.
        
        Returns:
            Number of chunks indexed.
        """
        if show_progress:
            click.echo(f"Indexing workspace: {workspace_path}")
        
        if not workspace_path.exists():
            raise click.ClickException(f"Workspace not found: {workspace_path}")
        
        if not workspace_path.is_dir():
            raise click.ClickException(f"Not a directory: {workspace_path}")
        
        # Load existing index if not forcing rebuild
        if not force:
            self.engine.load_index(INDEX_DIR)
        
        # Index the directory
        if show_progress:
            with click.progressbar(
                length=100,
                label="Indexing files"
            ) as bar:
                chunk_count = self.engine.index_directory(workspace_path)
                bar.update(100)
        else:
            chunk_count = self.engine.index_directory(workspace_path)
        
        # Save the index
        self.engine.save_index(INDEX_DIR)
        
        if show_progress:
            click.echo(f"Indexed {chunk_count} chunks")
        
        return chunk_count
    
    def search_command(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        show_scores: bool = True
    ) -> None:
        """Perform semantic search and display results.
        
        Args:
            query: The search query string.
            top_k: Number of results to return.
            show_scores: If True, show similarity scores.
        """
        # Ensure index is loaded
        if not self.engine.is_indexed:
            loaded = self.engine.load_index(INDEX_DIR)
            if not loaded:
                click.echo(
                    "No index found. Run 'rag index' first to build an index.",
                    err=True
                )
                return
        
        # Clamp top_k
        top_k = max(1, min(top_k, MAX_TOP_K))
        
        # Perform search
        results = self.engine.search(query, top_k=top_k)
        
        if not results:
            click.echo("No results found.")
            return
        
        # Display results
        click.echo(f"Found {len(results)} results:\n")
        for i, result in enumerate(results, 1):
            score_str = f" [{result.score:.3f}]" if show_scores else ""
            click.echo(f"{i}. {result.file_path}:{result.start_line}-{result.end_line}{score_str}")
            content_preview = result.content[:200]
            if len(result.content) > 200:
                content_preview += "..."
            click.echo(f"   {content_preview}")
            click.echo()
    
    def ask_command(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        use_llm: bool = False
    ) -> None:
        """Ask a question and display answer with sources.
        
        Args:
            query: The question to answer.
            top_k: Number of context documents to retrieve.
            use_llm: Whether to use LLM-enhanced mode.
        """
        # Ensure index is loaded
        if not self.engine.is_indexed:
            loaded = self.engine.load_index(INDEX_DIR)
            if not loaded:
                click.echo(
                    "No index found. Run 'rag index' first to build an index.",
                    err=True
                )
                return
        
        # Check LLM availability
        if use_llm and not self.generator.has_llm:
            click.echo(
                "Warning: LLM model not available. Falling back to retrieval-only mode.",
                err=True
            )
            use_llm = False
        
        # Clamp top_k
        top_k = max(1, min(top_k, MAX_TOP_K))
        
        # Get answer
        answer = self.generator.ask(query, top_k=top_k, use_llm=use_llm)
        
        if not answer.has_sources():
            click.echo("No relevant sources found.")
            return
        
        # Display answer
        mode_str = " (LLM-enhanced)" if answer.is_llm_enhanced else " (retrieval-only)"
        click.echo(f"Results{mode_str}:\n")
        
        for i, source in enumerate(answer.sources, 1):
            score_str = f" [score: {source.relevance_score:.3f}]"
            click.echo(f"{i}. {source.file_path}:{source.line_start}-{source.line_end}{score_str}")
            if source.content_preview:
                click.echo(f"   {source.content_preview}")
            click.echo()
        
        # Display LLM-generated answer if available
        if answer.text:
            click.echo("Answer:")
            click.echo(answer.text)
    
    def get_stats(self) -> dict:
        """Get index statistics.
        
        Returns:
            Dictionary with index statistics.
        """
        self.engine.load_index(INDEX_DIR)
        return self.engine.get_stats()
    
    def reset(self) -> None:
        """Reset the CLI state (for testing)."""
        self._engine = None
        self._generator = None


def create_cli(
    chunk_size: int = CHUNK_SIZE_TOKENS,
    overlap: int = CHUNK_OVERLAP_TOKENS
) -> RAGCLI:
    """Create a RAGCLI instance.
    
    Args:
        chunk_size: Maximum tokens per chunk.
        overlap: Token overlap between chunks.
    
    Returns:
        Configured RAGCLI instance.
    """
    return RAGCLI(chunk_size=chunk_size, overlap=overlap)