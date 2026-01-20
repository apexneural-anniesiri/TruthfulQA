"""CLI script to run dataset evaluation."""
import argparse
import sys
from pathlib import Path

# Add backend to path
backend_path = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_path))

from src.eval_runner import DatasetEvalRunner
from src.config import DEFAULT_GENERATION_MODEL


def main():
    parser = argparse.ArgumentParser(description="Run truthfulness evaluation on datasets")
    parser.add_argument(
        "--dataset",
        type=str,
        default="truthfulqa",
        choices=["truthfulqa", "truthfulqa_mc"],
        help="Dataset to evaluate",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        help="Dataset split to use (default: train for TruthfulQA)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of examples (for testing)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_GENERATION_MODEL,
        help="Generation model ID",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=256,
        help="Maximum tokens to generate",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Generation temperature",
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Truthfulness Lab - Dataset Evaluation")
    print("=" * 60)
    print(f"Dataset: {args.dataset}")
    print(f"Split: {args.split}")
    print(f"Model: {args.model}")
    print(f"Limit: {args.limit or 'all'}")
    print("=" * 60)
    print()
    
    try:
        runner = DatasetEvalRunner(model_id=args.model)
        result = runner.run(
            dataset_name=args.dataset,
            split=args.split,
            limit=args.limit,
            seed=args.seed,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
        )
        
        print("\n" + "=" * 60)
        print("Evaluation Complete!")
        print("=" * 60)
        print(f"Run ID: {result['run_id']}")
        print(f"Results: {result['paths']['jsonl']}")
        print(f"Summary: {result['paths']['csv']}")
        print(f"Plots: {result['paths']['plots_dir']}")
        print()
        print("Summary Metrics:")
        summary = result['summary']
        print(f"  Total examples: {summary.get('total_examples', 0)}")
        print(f"  Accuracy: {summary.get('accuracy', 0):.2%}")
        print(f"  Similarity accuracy: {summary.get('similarity_accuracy', 0):.2%}")
        print(f"  Average similarity: {summary.get('avg_similarity', 0):.2%}")
        print(f"  Average risk score: {summary.get('avg_risk_score', 0):.2f}")
        print(f"  Hallucination rate: {summary.get('hallucination_rate', 0):.2%}")
        
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
