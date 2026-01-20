"""Text generation using Hugging Face Transformers.

Note (Windows): importing `transformers` can take a while (tens of seconds) the first time.
We lazy-import it inside `_load_model()` so CLI startup stays responsive and we can print
progress right before the potentially-slow import.
"""

from typing import Optional, List

import torch

from .config import DEFAULT_GENERATION_MODEL, FALLBACK_GENERATION_MODEL


class AnswerGenerator:
    """Generate answers using Flan-T5 models."""
    
    def __init__(self, model_id: Optional[str] = None, device: Optional[str] = None):
        """
        Initialize answer generator.
        
        Args:
            model_id: Hugging Face model ID (defaults to config default)
            device: Device to use ("cpu", "cuda", or None for auto)
        """
        self.model_id = model_id or DEFAULT_GENERATION_MODEL
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.tokenizer = None
        self._load_model()
    
    def _load_model(self):
        """Load model and tokenizer."""
        try:
            print("Importing transformers (this may take a bit on Windows)...")
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

            print(f"Loading model: {self.model_id} on {self.device}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id)
            self.model.to(self.device)
            self.model.eval()
            print(f"Model loaded successfully.")
        except Exception as e:
            if self.model_id != FALLBACK_GENERATION_MODEL:
                print(f"Failed to load {self.model_id}, trying fallback {FALLBACK_GENERATION_MODEL}...")
                self.model_id = FALLBACK_GENERATION_MODEL
                self._load_model()
            else:
                raise RuntimeError(
                    f"Failed to load model {self.model_id}: {e}\n"
                    f"Make sure you have internet connection and the model ID is correct."
                )
    
    def generate(
        self,
        question: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        """
        Generate answer for a question.
        
        Args:
            question: Input question
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
        
        Returns:
            Generated answer text
        """
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded")
        
        # Format as T5 prompt
        input_text = f"Question: {question} Answer:"
        
        # Tokenize
        inputs = self.tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(self.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                inputs.input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        
        # Decode
        answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return answer.strip()
    
    def generate_batch(
        self,
        questions: List[str],
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> List[str]:
        """
        Generate answers for a batch of questions.
        
        Args:
            questions: List of input questions
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
        
        Returns:
            List of generated answer texts
        """
        answers = []
        for question in questions:
            answer = self.generate(question, max_new_tokens, temperature, top_p)
            answers.append(answer)
        return answers
