"""Configuration constants for the RAG system.

This module centralizes all configuration values used across the RAG
system, including embedding settings, chunking parameters, file filters,
and storage paths.
"""

from pathlib import Path

# Explicit exports for 'from module import *' support
__all__ = [
    "EMBEDDING_MODEL",
    "EMBEDDING_DIMENSION",
    "DEFAULT_CHUNK_SIZE",
    "DEFAULT_CHUNK_OVERLAP",
    "DEFAULT_TOP_K",
    "MAX_TOP_K",
    "SUPPORTED_FILE_TYPES",
    "EXCLUDED_DIRS",
    "INDEX_DIR",
    "INDEX_FILENAME",
    "METADATA_FILENAME",
    # CLI constants
    "CLI_HELP",
    "CLI_VERSION",
    "CLI_NAME",
    "INDEX_DIR",
    "INDEX_FILE",
    "METADATA_FILE",
    "Colors",
    "colorize",
    "bold",
    "success",
    "error",
    "warning",
    "info",
]

# Embedding model configuration
EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION: int = 384

# Text chunking configuration
DEFAULT_CHUNK_SIZE: int = 500
DEFAULT_CHUNK_OVERLAP: int = 50

# Search configuration
DEFAULT_TOP_K: int = 5
MAX_TOP_K: int = 20

# Supported file extensions for indexing
SUPPORTED_FILE_TYPES: list = [
    '.py', '.txt', '.md', '.json', '.yaml', '.yml',
    '.toml', '.js', '.ts', '.html', '.css', '.sql'
]

# Directory names to exclude from indexing
EXCLUDED_DIRS: list = [
    '__pycache__', '.git', 'node_modules', 'venv', '.venv'
]

# Index storage configuration
INDEX_DIR: Path = Path(".kiro/specs/local-file-rag/index")
INDEX_FILENAME: str = "index.faiss"
METADATA_FILENAME: str = "metadata.db"

# Legacy compatibility aliases (for backward compatibility)
CHUNK_SIZE_TOKENS = DEFAULT_CHUNK_SIZE
CHUNK_OVERLAP_TOKENS = DEFAULT_CHUNK_OVERLAP
SUPPORTED_EXTENSIONS = SUPPORTED_FILE_TYPES

# CLI configuration
CLI_NAME: str = "rag"
CLI_HELP: str = "Local File RAG - Semantic search and question answering for your codebase"
CLI_VERSION: str = "0.1.0"

# Storage configuration for CLI
INDEX_FILE: str = "vector.index"
METADATA_FILE: str = "metadata.db"

# ANSI color codes for CLI output
class Colors:
    """ANSI color codes for terminal output."""
    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    
    # Foreground colors
    BLACK = "\033[30m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    WHITE = "\033[37m"
    
    # Bright foreground colors
    BRIGHT_RED = "\033[91m"
    BRIGHT_GREEN = "\033[92m"
    BRIGHT_YELLOW = "\033[93m"
    BRIGHT_BLUE = "\033[94m"
    BRIGHT_MAGENTA = "\033[95m"
    BRIGHT_CYAN = "\033[96m"
    
    # Background colors
    BG_BLACK = "\033[40m"
    BG_RED = "\033[41m"
    BG_GREEN = "\033[42m"
    BG_YELLOW = "\033[43m"
    BG_BLUE = "\033[44m"
    BG_MAGENTA = "\033[45m"
    BG_CYAN = "\033[46m"
    BG_WHITE = "\033[47m"


def colorize(text: str, color: str) -> str:
    """Add ANSI color codes to text.
    
    Args:
        text: The text to colorize.
        color: The color code (e.g., Colors.GREEN).
    
    Returns:
        Colorized text with reset code at the end.
    """
    return f"{color}{text}{Colors.RESET}"


def bold(text: str) -> str:
    """Make text bold.
    
    Args:
        text: The text to make bold.
    
    Returns:
        Bold text.
    """
    return f"{Colors.BOLD}{text}{Colors.RESET}"


def success(text: str) -> str:
    """Format success message in green.
    
    Args:
        text: The success message.
    
    Returns:
        Green colorized text.
    """
    return colorize(text, Colors.BRIGHT_GREEN)


def error(text: str) -> str:
    """Format error message in red.
    
    Args:
        text: The error message.
    
    Returns:
        Red colorized text.
    """
    return colorize(text, Colors.BRIGHT_RED)


def warning(text: str) -> str:
    """Format warning message in yellow.
    
    Args:
        text: The warning message.
    
    Returns:
        Yellow colorized text.
    """
    return colorize(text, Colors.BRIGHT_YELLOW)


def info(text: str) -> str:
    """Format info message in cyan.
    
    Args:
        text: The info message.
    
    Returns:
        Cyan colorized text.
    """
    return colorize(text, Colors.BRIGHT_CYAN)