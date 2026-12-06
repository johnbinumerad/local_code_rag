"""File discovery module for the RAG system.

This module provides functionality to recursively discover and filter files
in a workspace directory for indexing.
"""

from pathlib import Path
from typing import List


# Supported file extensions for indexing
SUPPORTED_EXTENSIONS = frozenset({
    '.py', '.txt', '.md', '.json', '.yaml', '.yml',
    '.toml', '.js', '.ts', '.html', '.css', '.sql'
})

# Directory names to exclude from indexing
EXCLUDED_DIRS = frozenset({
    '__pycache__', '.git', 'node_modules', 'venv', '.venv'
})


class FileDiscovery:
    """Discovers files in a workspace directory for indexing.
    
    This class recursively scans a workspace directory and filters files
    based on supported file types and exclusion rules.
    
    Attributes:
        root_path: The root directory path to scan.
    """
    
    def __init__(self, root_path: Path | str) -> None:
        """Initialize FileDiscovery with a root directory path.
        
        Args:
            root_path: The root directory path to scan for files.
        """
        self.root_path = Path(root_path)
        if not self.root_path.is_dir():
            raise ValueError(f"Root path is not a valid directory: {root_path}")
    
    def discover_files(self) -> List[Path]:
        """Discover all supported files in the workspace.
        
        Recursively scans the root directory and returns a list of
        file paths that match the supported file types and pass
        the exclusion filters.
        
        Returns:
            List of Path objects for discovered files.
        """
        discovered: List[Path] = []
        
        for item in self.root_path.rglob('*'):
            # Skip if not a file
            if not item.is_file():
                continue
            
            # Exclude hidden files (starting with .)
            if self._is_hidden(item):
                continue
            
            # Exclude files in excluded directories
            if self._is_in_excluded_dir(item):
                continue
            
            # Check if file has supported extension
            if self.is_supported_file(item):
                discovered.append(item)
        
        return discovered
    
    def is_supported_file(self, file_path: Path) -> bool:
        """Check if a file has a supported extension.
        
        Args:
            file_path: The file path to check.
            
        Returns:
            True if the file extension is supported, False otherwise.
        """
        return file_path.suffix.lower() in SUPPORTED_EXTENSIONS
    
    def _is_hidden(self, path: Path) -> bool:
        """Check if a path is hidden (starts with a dot).
        
        Args:
            path: The path to check.
            
        Returns:
            True if the path is hidden, False otherwise.
        """
        # Check if any part of the path starts with a dot
        for part in path.parts:
            if part.startswith('.') and part not in {'.', '..'}:
                return True
        return False
    
    def _is_in_excluded_dir(self, path: Path) -> bool:
        """Check if a path is inside an excluded directory.
        
        Args:
            path: The file path to check.
            
        Returns:
            True if the path is in an excluded directory, False otherwise.
        """
        path_parts = path.parts
        root_parts = self.root_path.parts
        
        # Get relative parts
        if len(path_parts) <= len(root_parts):
            return False
        
        relative_parts = path_parts[len(root_parts):]
        
        # Check if any relative part is an excluded directory
        for part in relative_parts:
            if part in EXCLUDED_DIRS:
                return True
        return False
    
    def read_file(self, path: Path | str) -> str:
        """Read file content as a string.
        
        Args:
            path: The file path to read.
            
        Returns:
            The file content as a string.
            
        Raises:
            FileNotFoundError: If the file does not exist.
            IOError: If the file cannot be read.
        """
        file_path = Path(path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        
        try:
            # Try UTF-8 first
            return file_path.read_text(encoding='utf-8')
        except UnicodeDecodeError:
            # Fallback to latin-1 for files with different encodings
            return file_path.read_text(encoding='latin-1')