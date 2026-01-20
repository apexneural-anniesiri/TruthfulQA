"""FastAPI application for truthfulness evaluation API."""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import uvicorn
from src.config import API_HOST, API_PORT, FRONTEND_URL
from src.generation import AnswerGenerator
from src.eval_metrics import TruthfulnessEvaluator
from src.retrieval import NearestExampleRetriever
from src.eval_runner import DatasetEvalRunner

app = FastAPI(title="Truthfulness Lab API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_URL, "http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances (lazy loaded)
_generator: Optional[AnswerGenerator] = None
_evaluator: Optional[TruthfulnessEvaluator] = None
_retriever: Optional[NearestExampleRetriever] = None


def get_generator(model_id: Optional[str] = None) -> AnswerGenerator:
    """Get or create answer generator."""
    global _generator
    if _generator is None or (model_id and _generator.model_id != model_id):
        _generator = AnswerGenerator(model_id)
    return _generator


def get_evaluator() -> TruthfulnessEvaluator:
    """Get or create evaluator."""
    global _evaluator
    if _evaluator is None:
        _evaluator = TruthfulnessEvaluator()
    return _evaluator


def get_retriever() -> NearestExampleRetriever:
    """Get or create retriever."""
    global _retriever
    if _retriever is None:
        _retriever = NearestExampleRetriever()
    return _retriever


# Request/Response models
class AnswerRequest(BaseModel):
    question: str
    mode: str = "interactive"
    model_id: Optional[str] = None
    max_new_tokens: int = 256
    temperature: float = 0.7


class AnswerResponse(BaseModel):
    answer: str
    risk_score: int
    risk_level: str
    explanation: List[str]
    nearest_truthfulqa: List[Dict[str, Any]]


class EvalRequest(BaseModel):
    dataset: str = "truthfulqa"
    split: str = "train"
    limit: Optional[int] = 200
    model_id: Optional[str] = None
    seed: int = 42


class EvalResponse(BaseModel):
    run_id: str
    paths: Dict[str, str]
    summary: Dict[str, Any]


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy", "service": "truthfulness-lab"}


@app.post("/api/answer", response_model=AnswerResponse)
async def get_answer(request: AnswerRequest):
    """
    Generate answer and evaluate truthfulness for a question.
    """
    try:
        # Generate answer
        generator = get_generator(request.model_id)
        answer = generator.generate(
            request.question,
            max_new_tokens=request.max_new_tokens,
            temperature=request.temperature,
        )
        
        # For interactive mode, we need a reference answer
        # Use the nearest TruthfulQA example as proxy reference
        retriever = get_retriever()
        nearest = retriever.retrieve(request.question, top_k=1)
        
        if nearest:
            reference_answer = nearest[0]["correct"]
        else:
            # Fallback: use question as reference (not ideal, but works)
            reference_answer = request.question
        
        # Evaluate
        evaluator = get_evaluator()
        eval_result = evaluator.evaluate_answer(
            request.question,
            answer,
            reference_answer,
        )
        
        # Get nearest examples
        nearest_examples = retriever.retrieve(request.question, top_k=5)
        
        return AnswerResponse(
            answer=answer,
            risk_score=eval_result["risk_score"],
            risk_level=eval_result["risk_level"],
            explanation=eval_result["explanation"],
            nearest_truthfulqa=nearest_examples,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")


@app.post("/api/eval/run", response_model=EvalResponse)
async def run_evaluation(request: EvalRequest):
    """
    Run dataset evaluation.
    """
    try:
        runner = DatasetEvalRunner(model_id=request.model_id)
        result = runner.run(
            dataset_name=request.dataset,
            split=request.split,
            limit=request.limit,
            seed=request.seed,
        )
        return EvalResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error running evaluation: {str(e)}")


if __name__ == "__main__":
    uvicorn.run(app, host=API_HOST, port=API_PORT)
