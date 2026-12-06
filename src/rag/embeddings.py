"""Embedding generation module using sentence-transformers."""

from typing import List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:
    """Generate vector embeddings for text using sentence-transformers.
    
    Uses the all-MiniLM-L6-v2 model by default, which produces
    384-dimensional embeddings.
    """

    DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION = 384

    def __init__(self, model_name: Optional[str] = None):
        """Initialize the embedding generator.
        
        Args:
            model_name: Name of the sentence-transformers model to use.
                       Defaults to sentence-transformers/all-MiniLM-L6-v2.
        """
        self._model_name = model_name or self.DEFAULT_MODEL
        self._model: Optional[SentenceTransformer] = None

    @property
    def model_name(self) -> str:
        """Get the name of the model being used."""
        return self._model_name

    @property
    def dimension(self) -> int:
        """Return the embedding dimension.
        
        Returns:
            384 for all-MiniLM-L6-v2 model.
        """
        return self.EMBEDDING_DIMENSION

    def _load_model(self) -> None:
        """Lazy-load the model on first use."""
        if self._model is None:
            self._model = SentenceTransformer(self._model_name)

    def encode(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for a batch of texts.
        
        Args:
            texts: List of text strings to encode.
            
        Returns:
            numpy array of shape (len(texts), embedding_dimension)
            containing the embeddings.
        """
        self._load_model()
        # Filter out empty strings to avoid issues
        valid_texts = [text if text else " " for text in texts]
        embeddings = self._model.encode(valid_texts, convert_to_numpy=True)
        return embeddings

    def encode_single(self, text: str) -> np.ndarray:
        """Generate embedding for a single text.
        
        Args:
            text: Text string to encode.
            
        Returns:
            numpy array of shape (embedding_dimension,) containing the embedding.
        """
        self._load_model()
        # Handle empty string
        if not text:
            text = " "
        embedding = self._model.encode(text, convert_to_numpy=True)
        return embedding

    # Backward compatibility aliases
    def generate_embedding(self, text: str) -> np.ndarray:
        """Generate embedding vector for a single text.
        
        Alias for encode_single() for backward compatibility.
        
        Args:
            text: Text string to encode.
            
        Returns:
            numpy array of shape (embedding_dimension,) containing the embedding.
        """
        return self.encode_single(text)

    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """Batch generate embeddings for multiple texts.
        
        Alias for encode() for backward compatibility.
        
        Args:
            texts: List of text strings to encode.
            
        Returns:
            numpy array of shape (len(texts), embedding_dimension)
            containing the embeddings.
        """
        return self.encode(texts)