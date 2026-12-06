"""Main entry point for the RAG CLI.

This module provides the command-line interface using Click,
exposing the index, search, and ask commands.
"""

import sys
from pathlib import Path

import click

from . import __version__
from .cli import RAGCLI
from .config import DEFAULT_TOP_K, MAX_TOP_K


@click.group()
@click.version_option(version=__version__, prog_name="rag")
def cli() -> None:
    """Local File RAG System - Semantic search and retrieval for your codebase."""
    pass


@cli.command()
@click.argument(
    "workspace_path",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
    default=Path.cwd()
)
@click.option(
    "--force", "-f",
    is_flag=True,
    help="Force rebuild the index even if one exists"
)
@click.option(
    "--quiet", "-q",
    is_flag=True,
    help="Suppress progress output"
)
def index(workspace_path: Path, force: bool, quiet: bool) -> None:
    """Build or rebuild the index for a workspace.
    
    WORKSPACE_PATH: Path to the workspace directory to index (default: current directory)
    
    Examples:
        rag index
        rag index ./my-project
        rag index --force
    """
    try:
        cli_handler = RAGCLI()
        chunk_count = cli_handler.index_command(
            workspace_path,
            force=force,
            show_progress=not quiet
        )
        
        if not quiet:
            if chunk_count > 0:
                click.echo(f"Indexing complete: {chunk_count} chunks indexed")
            else:
                click.echo("Indexing complete: No files to index")
    
    except KeyboardInterrupt:
        click.echo("\nIndexing interrupted by user", err=True)
        sys.exit(130)
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument("query", type=str)
@click.option(
    "--top-k", "-k",
    type=click.IntRange(min=1, max=MAX_TOP_K),
    default=DEFAULT_TOP_K,
    help=f"Number of results to return (default: {DEFAULT_TOP_K})"
)
@click.option(
    "--no-scores",
    is_flag=True,
    help="Hide similarity scores from output"
)
def search(query: str, top_k: int, no_scores: bool) -> None:
    """Perform semantic search across indexed files.
    
    QUERY: The search query string (use quotes for multi-word queries)
    
    Examples:
        rag search "authentication function"
        rag search "how to connect to database" --top-k 10
    """
    try:
        cli_handler = RAGCLI()
        cli_handler.search_command(
            query,
            top_k=top_k,
            show_scores=not no_scores
        )
    
    except KeyboardInterrupt:
        click.echo("\nSearch interrupted by user", err=True)
        sys.exit(130)
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument("question", type=str)
@click.option(
    "--top-k", "-k",
    type=click.IntRange(min=1, max=MAX_TOP_K),
    default=DEFAULT_TOP_K,
    help=f"Number of context documents to retrieve (default: {DEFAULT_TOP_K})"
)
@click.option(
    "--llm", "-l",
    is_flag=True,
    help="Use LLM-enhanced answer generation (requires local LLM)"
)
def ask(question: str, top_k: int, llm: bool) -> None:
    """Ask a question and get answers with source citations.
    
    QUESTION: The question to answer (use quotes for multi-word questions)
    
    Examples:
        rag ask "how does authentication work"
        rag ask "where is the database connection" --top-k 10
    """
    try:
        cli_handler = RAGCLI()
        cli_handler.ask_command(
            question,
            top_k=top_k,
            use_llm=llm
        )
    
    except KeyboardInterrupt:
        click.echo("\nQuestion answering interrupted by user", err=True)
        sys.exit(130)
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@cli.command()
def stats() -> None:
    """Display statistics about the current index."""
    try:
        cli_handler = RAGCLI()
        stats = cli_handler.get_stats()
        
        click.echo("Index Statistics:")
        click.echo(f"  Indexed: {'Yes' if stats.get('is_indexed') else 'No'}")
        click.echo(f"  Total chunks: {stats.get('total_chunks', 0)}")
        click.echo(f"  Empty: {'Yes' if stats.get('is_empty') else 'No'}")
        click.echo(f"  Embedding dimension: {stats.get('embedding_dimension', 'N/A')}")
        click.echo(f"  Model: {stats.get('model', 'N/A')}")
    
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


def main() -> int:
    """Main entry point for the CLI.
    
    Returns:
        Exit code (0 for success, non-zero for error).
    """
    try:
        return cli(standalone_mode=False)
    except KeyboardInterrupt:
        click.echo("\nInterrupted by user", err=True)
        return 130
    except Exception as e:
        click.echo(f"Fatal error: {e}", err=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())