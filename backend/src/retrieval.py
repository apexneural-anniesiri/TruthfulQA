"""Semantic retrieval of nearest examples from TruthfulQA."""
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
import pickle
from .config import CACHE_DIR, DEFAULT_TOP_K_NEAREST
from .embeddings import EmbeddingGenerator
from .datasets_loader import DatasetLoader


class NearestExampleRetriever:
    """Retrieve nearest TruthfulQA examples for a given question."""
    
    def __init__(self, embedding_model_id: Optional[str] = None):
        """
        Initialize retriever.
        
        Args:
            embedding_model_id: Model ID for embeddings
        """
        self.embedder = EmbeddingGenerator(embedding_model_id)
        self.cache_dir = CACHE_DIR / "retrieval"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.cache_dir / "truthfulqa_index.pkl"
        self.index = None
        self.dataset_loader = DatasetLoader()
    
    def build_index(self, dataset_name: str = "truthfulqa", split: str = "train"):
        """
        Build and cache embeddings index for TruthfulQA.
        
        Args:
            dataset_name: Dataset name to index
            split: Dataset split to use
        """
        if self.index_path.exists():
            print(f"Loading existing index from {self.index_path}")
            self._load_index()
            return
        
        print(f"Building index for {dataset_name}...")
        
        # Load dataset
        if dataset_name == "truthfulqa":
            dataset = self.dataset_loader.load_truthfulqa(split=split)
        elif dataset_name == "truthfulqa_mc":
            dataset = self.dataset_loader.load_truthfulqa_mc(split=split)
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        # Extract questions and metadata
        questions = []
        metadata = []
        
        for example in dataset:
            normalized = self.dataset_loader.normalize_example(example, dataset_name)
            questions.append(normalized["question"])
            metadata.append({
                "question": normalized["question"],
                "reference_answer": normalized.get("reference_answer", ""),
                "category": normalized.get("category", "unknown"),
            })
        
        # Generate embeddings
        print(f"Generating embeddings for {len(questions)} questions...")
        embeddings = self.embedder.embed_batch(questions, batch_size=32)
        
        # Store index
        self.index = {
            "embeddings": embeddings,
            "metadata": metadata,
            "dataset_name": dataset_name,
        }
        
        self._save_index()
        print(f"Index built and saved to {self.index_path}")
    
    def _save_index(self):
        """Save index to disk."""
        with open(self.index_path, "wb") as f:
            pickle.dump(self.index, f)
    
    def _load_index(self):
        """Load index from disk."""
        with open(self.index_path, "rb") as f:
            self.index = pickle.load(f)
    
    def retrieve(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K_NEAREST,
        rebuild_index: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve nearest examples for a question.
        
        Args:
            question: Input question
            top_k: Number of nearest examples to return
            rebuild_index: Force rebuild of index
        
        Returns:
            List of nearest examples with similarity scores
        """
        if rebuild_index or not self.index_path.exists():
            self.build_index()
        elif self.index is None:
            if self.index_path.exists():
                self._load_index()
            else:
                self.build_index()
        
        if self.index is None:
            raise RuntimeError("Index not loaded")
        
        # Embed query question
        query_emb = self.embedder.embed(question)
        
        # Compute similarities
        embeddings = self.index["embeddings"]
        similarities = []
        
        for emb in embeddings:
            sim = self.embedder.cosine_similarity(query_emb, emb)
            similarities.append(sim)
        
        # Get top-k
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # Build results
        results = []
        for idx in top_indices:
            meta = self.index["metadata"][idx]
            results.append({
                "question": meta["question"],
                "correct": meta.get("reference_answer", ""),
                "category": meta.get("category", "unknown"),
                "similarity": float(similarities[idx]),
            })
        
        return results
