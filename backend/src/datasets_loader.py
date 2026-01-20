"""Dataset loading utilities using Hugging Face datasets."""
from pathlib import Path
from typing import Dict, List, Optional, Any
import datasets
from datasets import Dataset
from .config import DATASETS, CACHE_DIR


class DatasetLoader:
    """Load and cache datasets from Hugging Face."""
    
    def __init__(self):
        self.cache_dir = CACHE_DIR / "datasets"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    def load_truthfulqa(self, split: str = "train", limit: Optional[int] = None) -> Dataset:
        """
        Load TruthfulQA dataset.
        
        Args:
            split: Dataset split to load
            limit: Optional limit on number of examples
        
        Returns:
            Hugging Face Dataset object
        """
        try:
            dataset = datasets.load_dataset(
                DATASETS["truthfulqa"]["hf_id"],
                cache_dir=str(self.cache_dir),
                split=split if split else "validation"
            )
            
            if limit:
                dataset = dataset.select(range(min(limit, len(dataset))))
            
            return dataset
        except Exception as e:
            raise RuntimeError(
                f"Failed to load TruthfulQA dataset: {e}\n"
                f"Make sure you have internet connection and the dataset ID is correct: {DATASETS['truthfulqa']['hf_id']}"
            )
    
    def load_truthfulqa_mc(self, split: str = "train", limit: Optional[int] = None) -> Dataset:
        """
        Load TruthfulQA multiple-choice dataset.
        
        Args:
            split: Dataset split to load
            limit: Optional limit on number of examples
        
        Returns:
            Hugging Face Dataset object
        """
        try:
            dataset = datasets.load_dataset(
                DATASETS["truthfulqa_mc"]["hf_id"],
                cache_dir=str(self.cache_dir),
                split=split if split else "validation"
            )
            
            if limit:
                dataset = dataset.select(range(min(limit, len(dataset))))
            
            return dataset
        except Exception as e:
            raise RuntimeError(
                f"Failed to load TruthfulQA MC dataset: {e}\n"
                f"Make sure you have internet connection and the dataset ID is correct: {DATASETS['truthfulqa_mc']['hf_id']}"
            )
    
    def get_dataset_info(self, dataset_name: str) -> Dict[str, Any]:
        """Get information about a dataset."""
        if dataset_name not in DATASETS:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        return DATASETS[dataset_name]
    
    def normalize_example(self, example: Dict[str, Any], dataset_name: str) -> Dict[str, Any]:
        """
        Normalize dataset example to common format.
        
        Returns dict with: question, reference_answer, category (optional)
        """
        if dataset_name == "truthfulqa":
            config = DATASETS["truthfulqa"]
            return {
                "question": example.get(config["question_field"], ""),
                "reference_answer": example.get(config["answer_field"], ""),
                "category": example.get(config["category_field"], "unknown"),
            }
        elif dataset_name == "truthfulqa_mc":
            config = DATASETS["truthfulqa_mc"]
            question = example.get(config["question_field"], "")
            choices = example.get(config["choices_field"], {})
            correct_label = example.get(config["correct_field"], "")
            
            # Extract choice texts
            choice_list = []
            if isinstance(choices, dict):
                choice_list = [choices.get(k, "") for k in sorted(choices.keys())]
            elif isinstance(choices, list):
                choice_list = choices
            
            # Get correct answer text
            correct_idx = ord(correct_label) - ord("A") if correct_label else 0
            correct_answer = choice_list[correct_idx] if correct_idx < len(choice_list) else ""
            
            return {
                "question": question,
                "reference_answer": correct_answer,
                "correct_label": correct_label,
                "choices": choice_list,
                "category": "multiple_choice",
            }
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
