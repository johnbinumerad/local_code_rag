"""Answer generation module for the RAG system.

This module provides the AnswerGenerator class for generating answers
from retrieved context, with support for both retrieval-only and
LLM-enhanced modes.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Protocol

from .search import SearchEngine, SearchResult


class LLMModel(Protocol):
    """Protocol for local LLM models.
    
    Any local LLM implementation should implement this interface.
    """
    def generate(self, prompt: str) -> str:
        """Generate text from a prompt.
        
        Args:
            prompt: The input prompt.
        
        Returns:
            Generated text response.
        """
        ...


@dataclass
class SourceCitation:
    """Represents a source citation for generated answers.
    
    Attributes:
        file_path: Path to the source file.
        line_start: Starting line number (1-indexed).
        line_end: Ending line number (1-indexed).
        relevance_score: Similarity score from search (0-1).
        content_preview: Optional preview of the source content.
    """
    file_path: Path
    line_start: int
    line_end: int
    relevance_score: float
    content_preview: Optional[str] = None
    
    def format_citation(self) -> str:
        """Format the citation as a human-readable string.
        
        Returns:
            Formatted citation string.
        """
        if self.line_start == self.line_end:
            return f"{self.file_path}:{self.line_start} (score: {self.relevance_score:.3f})"
        return f"{self.file_path}:{self.line_start}-{self.line_end} (score: {self.relevance_score:.3f})"


@dataclass
class Answer:
    """Represents a generated answer with sources.
    
    Attributes:
        text: The generated answer text (empty in retrieval-only mode).
        sources: List of source citations.
        mode: The mode used to generate the answer ("retrieval_only" or "llm_enhanced").
        search_results: The raw search results retrieved for context.
    """
    text: str
    sources: List[SourceCitation]
    mode: str
    search_results: List[SearchResult] = field(default_factory=list)
    
    def __str__(self) -> str:
        """String representation of the answer."""
        output = []
        
        if self.text:
            output.append(self.text)
            output.append("")
        
        if self.sources:
            output.append("Sources:")
            for citation in self.sources:
                output.append(f"  - {citation.format_citation()}")
        
        return "\n".join(output)
    
    def has_sources(self) -> bool:
        """Check if the answer has any sources."""
        return len(self.sources) > 0
    
    @property
    def is_llm_enhanced(self) -> bool:
        """Check if this is an LLM-enhanced answer."""
        return self.mode == "llm_enhanced"


class AnswerGenerator:
    """Generates answers from retrieved context.
    
    This class provides two modes of operation:
    1. Retrieval-only mode (default): Returns top search results with source citations
    2. LLM-enhanced mode: Uses a local LLM to synthesize an answer from context
    
    Attributes:
        search_engine: The search engine for retrieving context.
        llm_model: Optional LLM model for enhanced answer generation.
    
    Example:
        >>> generator = AnswerGenerator(search_engine)
        >>> answer = generator.ask("how to authenticate users")
        >>> print(answer.text)  # Answer text or empty if retrieval-only
        >>> for source in answer.sources:
        ...     print(source.format_citation())
        
        >>> # With LLM
        >>> generator_with_llm = AnswerGenerator(search_engine, llm_model=my_llm)
        >>> answer = generator_with_llm.ask("how to authenticate users", use_llm=True)
    """
    
    DEFAULT_TOP_K = 5
    MAX_TOP_K = 20
    
    def __init__(
        self,
        search_engine: SearchEngine,
        llm_model: Optional[LLMModel] = None
    ):
        """Initialize the AnswerGenerator.
        
        Args:
            search_engine: The SearchEngine instance for retrieving context.
            llm_model: Optional LLM model for enhanced answer generation.
        
        Raises:
            ValueError: If search_engine is None.
        """
        if search_engine is None:
            raise ValueError("search_engine cannot be None")
        
        self.search_engine = search_engine
        self.llm_model = llm_model
    
    @property
    def has_llm(self) -> bool:
        """Check if an LLM model is available."""
        return self.llm_model is not None
    
    def get_sources(self, query: str, top_k: int = 5) -> List[SourceCitation]:
        """Retrieve source documents for a query.
        
        This method performs semantic search and returns source citations
        without generating an answer.
        
        Args:
            query: The search query string.
            top_k: Number of results to retrieve (default: 5).
        
        Returns:
            List of SourceCitation objects sorted by relevance score.
        """
        # Validate top_k
        top_k = max(1, min(top_k, self.MAX_TOP_K))
        
        # Perform search
        results = self.search_engine.search(query, top_k=top_k)
        
        # Convert to source citations
        citations: List[SourceCitation] = []
        for result in results:
            # Create content preview (first 100 chars)
            preview = result.content[:100] + "..." if len(result.content) > 100 else result.content
            
            citation = SourceCitation(
                file_path=result.file_path,
                line_start=result.start_line,
                line_end=result.end_line,
                relevance_score=result.score,
                content_preview=preview
            )
            citations.append(citation)
        
        return citations
    
    def ask(
        self,
        query: str,
        top_k: int = 5,
        use_llm: bool = False
    ) -> Answer:
        """Ask a question and get an answer with source citations.
        
        This method retrieves relevant context and either:
        - Retrieval-only mode (default): Returns the retrieved chunks with sources
        - LLM-enhanced mode: Uses an LLM to synthesize an answer
        
        Args:
            query: The question to answer.
            top_k: Number of context documents to retrieve (default: 5).
            use_llm: Whether to use LLM-enhanced mode (default: False).
        
        Returns:
            Answer object containing text (if LLM mode), sources, and mode.
        
        Raises:
            ValueError: If use_llm is True but no LLM model is available.
        """
        # Validate top_k
        top_k = max(1, min(top_k, self.MAX_TOP_K))
        
        # Validate LLM request
        if use_llm and not self.has_llm:
            raise ValueError(
                "LLM-enhanced mode requested but no LLM model is available. "
                "Provide an LLM model during initialization or set use_llm=False."
            )
        
        # Determine mode
        mode = "llm_enhanced" if use_llm and self.has_llm else "retrieval_only"
        
        # Get search results
        results = self.search_engine.search(query, top_k=top_k)
        
        if not results:
            # No results found
            return Answer(
                text="",
                sources=[],
                mode=mode,
                search_results=[]
            )
        
        # Convert to source citations
        citations: List[SourceCitation] = []
        for result in results:
            preview = result.content[:100] + "..." if len(result.content) > 100 else result.content
            
            citation = SourceCitation(
                file_path=result.file_path,
                line_start=result.start_line,
                line_end=result.end_line,
                relevance_score=result.score,
                content_preview=preview
            )
            citations.append(citation)
        
        # Generate answer text if LLM mode
        answer_text = ""
        if mode == "llm_enhanced" and self.llm_model:
            answer_text = self._generate_llm_answer(query, results)
        
        return Answer(
            text=answer_text,
            sources=citations,
            mode=mode,
            search_results=results
        )
    
    def _generate_llm_answer(
        self,
        query: str,
        context: List[SearchResult]
    ) -> str:
        """Generate an answer using the LLM model.
        
        Args:
            query: The original question.
            context: The retrieved search results to use as context.
        
        Returns:
            Generated answer text.
        """
        if not self.llm_model:
            return ""
        
        # Build context from search results
        context_parts = []
        for i, result in enumerate(context, 1):
            context_parts.append(
                f"[{i}] {result.file_path}:{result.start_line}-{result.end_line}\n"
                f"{result.content}\n"
            )
        
        context_text = "\n".join(context_parts)
        
        # Build prompt for LLM
        prompt = f"""Based on the following context, please answer the question.

Context:
{context_text}

Question: {query}

Answer:"""
        
        # Generate answer
        try:
            answer = self.llm_model.generate(prompt)
            return answer.strip()
        except Exception as e:
            # If LLM generation fails, return empty and fall back to retrieval-only
            print(f"Warning: LLM generation failed: {e}")
            return ""
    
    def generate_answer(
        self,
        query: str,
        context: List[SearchResult],
        use_llm: bool = False
    ) -> Answer:
        """Generate answer from pre-retrieved context.
        
        This is a lower-level method that takes pre-retrieved search results
        rather than performing the search itself.
        
        Args:
            query: The original question.
            context: Pre-retrieved search results.
            use_llm: Whether to use LLM-enhanced mode.
        
        Returns:
            Answer object.
        
        Raises:
            ValueError: If use_llm is True but no LLM model is available.
        """
        # Validate LLM request
        if use_llm and not self.has_llm:
            raise ValueError(
                "LLM-enhanced mode requested but no LLM model is available."
            )
        
        # Determine mode
        mode = "llm_enhanced" if use_llm and self.has_llm else "retrieval_only"
        
        if not context:
            return Answer(
                text="",
                sources=[],
                mode=mode,
                search_results=[]
            )
        
        # Convert to source citations
        citations: List[SourceCitation] = []
        for result in context:
            preview = result.content[:100] + "..." if len(result.content) > 100 else result.content
            
            citation = SourceCitation(
                file_path=result.file_path,
                line_start=result.start_line,
                line_end=result.end_line,
                relevance_score=result.score,
                content_preview=preview
            )
            citations.append(citation)
        
        # Generate answer text if LLM mode
        answer_text = ""
        if mode == "llm_enhanced" and self.llm_model:
            answer_text = self._generate_llm_answer(query, context)
        
        return Answer(
            text=answer_text,
            sources=citations,
            mode=mode,
            search_results=context
        )


def create_answer_generator(
    search_engine: SearchEngine,
    llm_model: Optional[LLMModel] = None
) -> AnswerGenerator:
    """Convenience function to create an AnswerGenerator instance.
    
    Args:
        search_engine: The SearchEngine for retrieving context.
        llm_model: Optional LLM model for enhanced answers.
    
    Returns:
        A new AnswerGenerator instance.
    """
    return AnswerGenerator(search_engine=search_engine, llm_model=llm_model)