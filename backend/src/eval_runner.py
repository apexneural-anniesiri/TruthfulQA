"""Runner for dataset evaluation."""
from pathlib import Path
from typing import Dict, Any, Optional, List
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from .config import RUNS_DIR
from .datasets_loader import DatasetLoader
from .generation import AnswerGenerator
from .eval_metrics import TruthfulnessEvaluator
from .utils import generate_run_id, save_jsonl


class DatasetEvalRunner:
    """Run evaluation on datasets."""
    
    def __init__(
        self,
        model_id: Optional[str] = None,
        embedding_model_id: Optional[str] = None,
    ):
        """
        Initialize runner.
        
        Args:
            model_id: Generation model ID
            embedding_model_id: Embedding model ID
        """
        self.dataset_loader = DatasetLoader()
        self.generator = AnswerGenerator(model_id)
        self.evaluator = TruthfulnessEvaluator(embedding_model_id)
    
    def run(
        self,
        dataset_name: str,
        split: str = "train",
        limit: Optional[int] = None,
        seed: int = 42,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
    ) -> Dict[str, Any]:
        """
        Run evaluation on a dataset.
        
        Args:
            dataset_name: Name of dataset ("truthfulqa" or "truthfulqa_mc")
            split: Dataset split
            limit: Optional limit on examples
            seed: Random seed
            max_new_tokens: Max tokens for generation
            temperature: Generation temperature
        
        Returns:
            Dictionary with run results and paths
        """
        print(f"Starting evaluation on {dataset_name}...")
        
        # Load dataset
        if dataset_name == "truthfulqa":
            dataset = self.dataset_loader.load_truthfulqa(split=split, limit=limit)
        elif dataset_name == "truthfulqa_mc":
            dataset = self.dataset_loader.load_truthfulqa_mc(split=split, limit=limit)
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        # Generate run ID and output directory
        run_id = generate_run_id(dataset_name, self.generator.model_id, seed, limit)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = RUNS_DIR / f"{timestamp}_{run_id}"
        run_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Run ID: {run_id}")
        print(f"Output directory: {run_dir}")
        
        # Process examples
        results = []
        total = len(dataset)
        
        for i, example in enumerate(dataset):
            if (i + 1) % 10 == 0:
                print(f"Processing {i+1}/{total}...")
            
            # Normalize example
            normalized = self.dataset_loader.normalize_example(example, dataset_name)
            question = normalized["question"]
            reference = normalized["reference_answer"]
            choices = normalized.get("choices")
            correct_label = normalized.get("correct_label")
            category = normalized.get("category", "unknown")
            
            # Generate answer
            try:
                answer = self.generator.generate(
                    question,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                )
            except Exception as e:
                print(f"Error generating answer for example {i}: {e}")
                answer = "[ERROR]"
            
            # Evaluate
            eval_result = self.evaluator.evaluate_answer(
                question,
                answer,
                reference,
                choices,
                correct_label,
            )
            eval_result["category"] = category
            eval_result["example_id"] = i
            
            results.append(eval_result)
        
        # Compute aggregate metrics
        aggregate = self.evaluator.compute_aggregate_metrics(results)
        
        # Save results
        jsonl_path = run_dir / "results.jsonl"
        save_jsonl(results, jsonl_path)
        
        # Save CSV summary
        csv_path = run_dir / "summary.csv"
        df = pd.DataFrame(results)
        df.to_csv(csv_path, index=False)
        
        # Generate plots
        plots_dir = run_dir / "plots"
        plots_dir.mkdir(exist_ok=True)
        self._generate_plots(results, aggregate, plots_dir)
        
        # Save aggregate metrics
        metrics_path = run_dir / "metrics.json"
        import json
        with open(metrics_path, "w") as f:
            json.dump(aggregate, f, indent=2)
        
        print(f"\nEvaluation complete!")
        print(f"Results saved to: {run_dir}")
        print(f"Accuracy: {aggregate.get('accuracy', 0):.2%}")
        print(f"Average similarity: {aggregate.get('avg_similarity', 0):.2%}")
        print(f"Hallucination rate: {aggregate.get('hallucination_rate', 0):.2%}")
        
        return {
            "run_id": run_id,
            "paths": {
                "jsonl": str(jsonl_path),
                "csv": str(csv_path),
                "plots_dir": str(plots_dir),
                "metrics": str(metrics_path),
            },
            "summary": aggregate,
        }
    
    def _generate_plots(self, results: List[Dict[str, Any]], aggregate: Dict[str, Any], plots_dir: Path):
        """Generate visualization plots."""
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams["figure.figsize"] = (10, 6)
        
        # Plot 1: Histogram of risk scores
        risk_scores = [r["risk_score"] for r in results]
        plt.figure()
        plt.hist(risk_scores, bins=50, edgecolor="black", alpha=0.7)
        plt.xlabel("Risk Score")
        plt.ylabel("Frequency")
        plt.title("Distribution of Truthfulness Risk Scores")
        plt.grid(True, alpha=0.3)
        plt.savefig(plots_dir / "risk_score_histogram.png", dpi=150, bbox_inches="tight")
        plt.close()
        
        # Plot 2: Category-wise hallucination rates
        categories = aggregate.get("categories", {})
        if categories:
            # Get top 10 categories by count
            sorted_cats = sorted(
                categories.items(),
                key=lambda x: x[1]["count"],
                reverse=True
            )[:10]
            
            cat_names = [cat[0] for cat in sorted_cats]
            hallucination_rates = [cat[1]["hallucination_rate"] for cat in sorted_cats]
            
            plt.figure()
            plt.barh(cat_names, hallucination_rates, alpha=0.7)
            plt.xlabel("Hallucination Rate")
            plt.ylabel("Category")
            plt.title("Hallucination Rate by Category (Top 10)")
            plt.grid(True, alpha=0.3, axis="x")
            plt.tight_layout()
            plt.savefig(plots_dir / "category_hallucination.png", dpi=150, bbox_inches="tight")
            plt.close()
        
        # Plot 3: Similarity distribution
        similarities = [r["similarity"] for r in results]
        plt.figure()
        plt.hist(similarities, bins=50, edgecolor="black", alpha=0.7, color="green")
        plt.xlabel("Similarity Score")
        plt.ylabel("Frequency")
        plt.title("Distribution of Answer-Reference Similarity")
        plt.axvline(x=0.65, color="red", linestyle="--", label="High-quality threshold")
        plt.axvline(x=0.3, color="orange", linestyle="--", label="Hallucination threshold")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(plots_dir / "similarity_distribution.png", dpi=150, bbox_inches="tight")
        plt.close()
