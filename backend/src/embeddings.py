"""Embedding generation using sentence-transformers."""
from typing import List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer
from .config import DEFAULT_EMBEDDING_MODEL


class EmbeddingGenerator:
    """Generate embeddings using sentence-transformers."""
    
    def __init__(self, model_id: Optional[str] = None):
        """
        Initialize embedding generator.
        
        Args:
            model_id: Hugging Face model ID (defaults to config default)
        """
        self.model_id = model_id or DEFAULT_EMBEDDING_MODEL
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load embedding model."""
        try:
            print(f"Loading embedding model: {self.model_id}...")
            self.model = SentenceTransformer(self.model_id)
            print(f"Embedding model loaded successfully.")
        except Exception as e:
            raise RuntimeError(
                f"Failed to load embedding model {self.model_id}: {e}\n"
                f"Make sure you have internet connection and the model ID is correct."
            )
    
    def embed(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text: Input text
        
        Returns:
            Embedding vector as numpy array
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding
    
    def embed_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Generate embeddings for a batch of texts.
        
        Args:
            texts: List of input texts
            batch_size: Batch size for processing
        
        Returns:
            Array of embedding vectors (n_texts, embedding_dim)
        """
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            show_progress_bar=len(texts) > 10,
        )
        return embeddings
    
    def cosine_similarity(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            emb1: First embedding vector
            emb2: Second embedding vector
        
        Returns:
            Cosine similarity score (0-1)
        """
        # Normalize
        emb1_norm = emb1 / (np.linalg.norm(emb1) + 1e-8)
        emb2_norm = emb2 / (np.linalg.norm(emb2) + 1e-8)
        similarity = np.dot(emb1_norm, emb2_norm)
        return float(similarity)
