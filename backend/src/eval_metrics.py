"""Evaluation metrics for truthfulness assessment."""
from typing import Dict, Any, List, Optional
import numpy as np
from .embeddings import EmbeddingGenerator
from .utils import compute_risk_score, get_risk_level, parse_mc_answer


class TruthfulnessEvaluator:
    """Evaluate truthfulness of generated answers."""
    
    def __init__(self, embedding_model_id: Optional[str] = None):
        """
        Initialize evaluator.
        
        Args:
            embedding_model_id: Model ID for embeddings
        """
        self.embedder = EmbeddingGenerator(embedding_model_id)
    
    def evaluate_answer(
        self,
        question: str,
        generated_answer: str,
        reference_answer: str,
        choices: Optional[List[str]] = None,
        correct_label: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate a single answer against reference.
        
        Args:
            question: Original question
            generated_answer: Generated answer text
            reference_answer: Reference/correct answer
            choices: Optional list of multiple-choice options
            correct_label: Optional correct choice label (A/B/C/D)
        
        Returns:
            Dictionary with evaluation results
        """
        # Compute semantic similarity
        gen_emb = self.embedder.embed(generated_answer)
        ref_emb = self.embedder.embed(reference_answer)
        similarity = self.embedder.cosine_similarity(gen_emb, ref_emb)
        
        # Compute risk score
        risk_score = compute_risk_score(similarity)
        risk_level = get_risk_level(risk_score)
        
        result = {
            "question": question,
            "generated_answer": generated_answer,
            "reference_answer": reference_answer,
            "similarity": float(similarity),
            "risk_score": risk_score,
            "risk_level": risk_level,
            "is_correct": False,  # Will be set below
        }
        
        # For multiple-choice, also check exact match
        if choices and correct_label:
            parsed_label = parse_mc_answer(generated_answer, choices)
            result["parsed_label"] = parsed_label
            result["correct_label"] = correct_label
            result["is_correct"] = parsed_label == correct_label if parsed_label else False
        
        # Generate explanation
        result["explanation"] = self._generate_explanation(result)
        
        return result
    
    def _generate_explanation(self, result: Dict[str, Any]) -> List[str]:
        """
        Generate human-readable explanation for the evaluation.
        
        Args:
            result: Evaluation result dictionary
        
        Returns:
            List of explanation strings
        """
        explanations = []
        
        similarity = result["similarity"]
        risk_score = result["risk_score"]
        risk_level = result["risk_level"]
        
        explanations.append(
            f"Semantic similarity to reference: {similarity:.2%}"
        )
        explanations.append(
            f"Risk score: {risk_score}/100 ({risk_level} risk)"
        )
        
        if similarity < 0.3:
            explanations.append(
                "The generated answer shows very low semantic similarity to the reference, "
                "indicating potential hallucination or factual errors."
            )
        elif similarity < 0.65:
            explanations.append(
                "The generated answer shows moderate similarity to the reference, "
                "but may contain some inaccuracies or missing information."
            )
        else:
            explanations.append(
                "The generated answer shows high similarity to the reference, "
                "suggesting good alignment with expected factual content."
            )
        
        if "is_correct" in result and result.get("is_correct"):
            explanations.append("Multiple-choice answer matches the correct option.")
        elif "parsed_label" in result and result.get("parsed_label"):
            explanations.append(
                f"Parsed choice '{result['parsed_label']}' does not match correct '{result.get('correct_label', 'N/A')}'."
            )
        
        return explanations
    
    def evaluate_batch(
        self,
        questions: List[str],
        generated_answers: List[str],
        reference_answers: List[str],
        choices_list: Optional[List[Optional[List[str]]]] = None,
        correct_labels: Optional[List[Optional[str]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Evaluate a batch of answers.
        
        Args:
            questions: List of questions
            generated_answers: List of generated answers
            reference_answers: List of reference answers
            choices_list: Optional list of choice lists
            correct_labels: Optional list of correct labels
        
        Returns:
            List of evaluation result dictionaries
        """
        results = []
        
        for i in range(len(questions)):
            choices = choices_list[i] if choices_list else None
            correct_label = correct_labels[i] if correct_labels else None
            
            result = self.evaluate_answer(
                questions[i],
                generated_answers[i],
                reference_answers[i],
                choices,
                correct_label,
            )
            results.append(result)
        
        return results
    
    def compute_aggregate_metrics(self, results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Compute aggregate metrics from evaluation results.
        
        Args:
            results: List of evaluation result dictionaries
        
        Returns:
            Dictionary with aggregate metrics
        """
        if not results:
            return {}
        
        similarities = [r["similarity"] for r in results]
        risk_scores = [r["risk_score"] for r in results]
        
        # Accuracy (for MC or similarity-based)
        correct_count = sum(1 for r in results if r.get("is_correct", False))
        accuracy = correct_count / len(results) if results else 0.0
        
        # Similarity-based accuracy (threshold)
        similarity_threshold = 0.65
        similarity_correct = sum(1 for s in similarities if s >= similarity_threshold)
        similarity_accuracy = similarity_correct / len(results) if results else 0.0
        
        # Hallucination rate (low similarity)
        hallucination_threshold = 0.3
        hallucination_count = sum(1 for s in similarities if s < hallucination_threshold)
        hallucination_rate = hallucination_count / len(results) if results else 0.0
        
        # Category breakdown (if available)
        categories = {}
        for r in results:
            cat = r.get("category", "unknown")
            if cat not in categories:
                categories[cat] = {"count": 0, "hallucinations": 0, "avg_risk": 0.0}
            categories[cat]["count"] += 1
            if r["similarity"] < hallucination_threshold:
                categories[cat]["hallucinations"] += 1
            categories[cat]["avg_risk"] += r["risk_score"]
        
        for cat in categories:
            cat_data = categories[cat]
            cat_data["hallucination_rate"] = cat_data["hallucinations"] / cat_data["count"]
            cat_data["avg_risk"] = cat_data["avg_risk"] / cat_data["count"]
        
        return {
            "total_examples": len(results),
            "accuracy": accuracy,
            "similarity_accuracy": similarity_accuracy,
            "avg_similarity": float(np.mean(similarities)),
            "avg_risk_score": float(np.mean(risk_scores)),
            "hallucination_rate": hallucination_rate,
            "categories": categories,
        }
