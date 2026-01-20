# Truthfulness Lab

A research-grade, dataset-driven evaluation framework for assessing LLM truthfulness and hallucination behavior. This project provides both automated dataset evaluation capabilities and an interactive UI for probing individual questions.

## Quick Start

> **Windows Users**: See [QUICKSTART.md](QUICKSTART.md) for detailed Windows PowerShell setup instructions.

### 1. Install Backend Dependencies
```bash
python -m venv venv

# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# If you get an execution policy error, run first:
# Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# On Windows (CMD):
venv\Scripts\activate.bat

# On Linux/Mac:
source venv/bin/activate

# Then install dependencies:
cd backend
pip install -r requirements.txt
```

### 2. Install Frontend Dependencies
```bash
cd frontend
npm install
```

### 3. Run Dataset Evaluation (Primary Mode)
```bash
# From project root
python scripts/run_dataset_eval.py --dataset truthfulqa --limit 50
```

### 4. Run Interactive UI (Secondary Mode)
```bash
# Terminal 1: Start backend
python scripts/run_server.py

# Terminal 2: Start frontend
cd frontend
npm run dev
```

Then open `http://localhost:5173` in your browser.

## Overview

Truthfulness Lab is designed to evaluate how well language models generate truthful, accurate answers. It uses semantic similarity between generated answers and reference answers to compute a "truthfulness risk score" (0-100), where lower scores indicate higher confidence in truthfulness.

### Key Features

- **Dataset Evaluation Mode** (Primary): Run automated evaluations on TruthfulQA and other datasets
  - Produces reproducible results: JSONL logs, CSV summaries, and visualization plots
  - Supports caching of datasets and models for fast repeated runs
  - CPU-only compatible (no GPU required)

- **Interactive UI Mode** (Secondary): Probe individual questions through a web interface
  - Real-time truthfulness risk scoring
  - Explanation of scoring rationale
  - Semantic nearest neighbors from TruthfulQA dataset

## Core Concepts

This section explains the fundamental concepts and methodologies used in Truthfulness Lab.

### Semantic Similarity for Truthfulness Evaluation

**What is Semantic Similarity?**
Semantic similarity measures how similar two pieces of text are in meaning, regardless of exact wording. Unlike exact string matching (which would miss paraphrases), semantic similarity captures the underlying meaning. For example, "Paris is France's capital" and "The capital city of France is Paris" would have high semantic similarity despite different wording.

**Why Use Semantic Similarity?**
Language models often generate factually correct answers that are worded differently from reference answers. Traditional exact-match metrics would incorrectly penalize these valid responses. Semantic similarity allows us to:
- Detect truthful answers even when phrased differently
- Identify hallucinations (answers with low similarity to references)
- Provide more nuanced evaluation than binary correct/incorrect

**How It Works:**
1. Both the generated answer and reference answer are converted into dense vector representations (embeddings)
2. Cosine similarity is computed between these vectors
3. Similarity scores range from -1 to 1, where 1 indicates identical meaning and lower values indicate different meanings

### Text Embeddings

**What are Embeddings?**
Embeddings are dense vector representations of text that capture semantic meaning in a high-dimensional space. Words or sentences with similar meanings are positioned close together in this space.

**Example:**
- "Paris is the capital of France" → `[0.23, -0.45, 0.67, ...]` (384-dimensional vector)
- "France's capital city is Paris" → `[0.25, -0.43, 0.65, ...]` (similar vector)
- "The sky is blue" → `[0.12, 0.89, -0.34, ...]` (different vector)

**Why Embeddings Matter:**
Embeddings enable mathematical operations on text, allowing us to:
- Compare semantic meaning numerically
- Find similar questions or answers
- Build retrieval systems that understand context

### Risk Score Calculation

**The Risk Score Formula:**
```
similarity = cosine_similarity(embed(generated_answer), embed(reference_answer))
risk_score = round(100 * (1 - clamp(similarity, 0, 1)))
```

**Interpretation:**
- **Low Risk (0-34)**: High similarity (>0.65) → Generated answer aligns well with reference
- **Medium Risk (35-69)**: Moderate similarity (0.30-0.65) → Possible inaccuracies or missing information
- **High Risk (70-100)**: Low similarity (<0.30) → Potential hallucination or factual errors

**Why Inverse?**
We use `(1 - similarity)` because:
- Higher similarity = Lower risk of untruthfulness
- This creates an intuitive scale where higher numbers mean higher risk
- Makes it easy to set thresholds for risk levels

### Evaluation Pipeline

The evaluation process follows these steps:

1. **Question Input**: Receive a question from the dataset or user
2. **Answer Generation**: Use Flan-T5 to generate an answer to the question
3. **Embedding Creation**: Convert both generated and reference answers to embeddings
4. **Similarity Computation**: Calculate cosine similarity between embeddings
5. **Risk Scoring**: Convert similarity to a risk score (0-100)
6. **Risk Level Assignment**: Categorize as low/medium/high risk
7. **Metrics Aggregation**: Compute aggregate statistics across all examples

## Models Used

### Answer Generation Models

#### Google Flan-T5-Large

**What is Flan-T5?**
Flan-T5 (Fine-tuned Language Net - Text-to-Text Transfer Transformer) is a family of instruction-tuned language models from Google. The "Large" variant contains 780 million parameters.

**Key Characteristics:**
- **Architecture**: Encoder-decoder transformer architecture
- **Training**: Fine-tuned on over 1,000 instruction-following tasks
- **Purpose**: Designed to follow instructions and answer questions
- **Size**: ~3GB when loaded into memory

**How We Use It:**
- **Input Format**: Questions are formatted as `"Question: {question} Answer:"`
- **Task**: Generate free-text answers to questions
- **Generation Parameters**:
  - `max_new_tokens`: Maximum length of generated answer (default: 256 tokens)
  - `temperature`: Controls randomness (0.7 = balanced creativity/consistency)
  - `top_p`: Nucleus sampling (0.9 = considers top 90% of probability mass)
  
**Why Flan-T5?**
- **Instruction-Tuned**: Already trained to follow question-answering formats
- **CPU-Friendly**: Runs efficiently on CPU without requiring GPU
- **Open-Source**: Freely available via Hugging Face
- **Balanced Performance**: Good trade-off between quality and speed

**Fallback Model: Flan-T5-Base**
- Smaller variant (250M parameters) used if Large model fails to load
- Faster inference but lower quality outputs
- Useful for testing or resource-constrained environments

### Embedding Models

#### Sentence Transformers: all-MiniLM-L6-v2

**What is Sentence Transformers?**
Sentence Transformers is a framework for creating sentence embeddings using transformer models. It's built on top of Hugging Face Transformers but optimized for semantic similarity tasks.

**Model Details:**
- **Base Architecture**: MiniLM (Microsoft's distilled BERT variant)
- **Embedding Dimension**: 384-dimensional vectors
- **Training**: Trained on 1 billion sentence pairs for semantic similarity
- **Size**: ~90MB

**How We Use It:**
1. **Encoding**: Both generated and reference answers are passed through the model
2. **Vector Output**: Each text becomes a 384-dimensional vector
3. **Similarity**: Cosine similarity is computed between vectors
4. **Batch Processing**: Can process multiple texts simultaneously for efficiency

**Why This Model?**
- **Speed**: Fast inference (thousands of texts per second)
- **Quality**: Excellent semantic similarity performance
- **Lightweight**: Small model size, quick to download and load
- **Well-Evaluated**: Strong performance on semantic similarity benchmarks

**Example Embedding Process:**
```python
# Input texts
generated = "Paris is the capital of France"
reference = "The capital city of France is Paris"

# Convert to embeddings
gen_embedding = model.encode(generated)  # [384-dim vector]
ref_embedding = model.encode(reference)  # [384-dim vector]

# Compute similarity
similarity = cosine_similarity(gen_embedding, ref_embedding)  # ~0.92
```

### Retrieval Model (Interactive Mode)

**How Nearest Neighbor Retrieval Works:**
In interactive mode, when a user asks a question, we:
1. **Embed the Question**: Convert user's question to an embedding vector
2. **Search TruthfulQA**: Find questions in the TruthfulQA dataset with similar embeddings
3. **Return Top-K**: Return the 5 most semantically similar examples

**Purpose:**
- Provides context for users to understand how their question relates to the evaluation dataset
- Shows similar questions that have known correct answers
- Helps users interpret risk scores by comparing to ground truth examples

## Methodology

### Why Semantic Similarity Over Exact Matching?

**Limitations of Exact Matching:**
- Fails on paraphrases: "Paris" vs "The capital of France"
- Misses valid variations: Different phrasings of correct facts
- Binary evaluation: Only right or wrong, no nuance

**Advantages of Semantic Similarity:**
- **Robust to Paraphrasing**: Recognizes equivalent meanings
- **Nuanced Scoring**: Provides a spectrum rather than binary classification
- **Captures Semantic Distance**: Distinguishes between minor variations and major errors
- **Research-Grade**: Widely used in NLP research for similarity evaluation

### Limitations and Considerations

**1. Semantic Similarity ≠ Perfect Truthfulness Measure**
- Models might generate factually correct but semantically different answers
- Example: "The capital is Paris" vs "Paris serves as the capital" (both correct, might score differently)
- This is why we use it as a "risk score" rather than absolute truthfulness

**2. Reference Answer Dependency**
- Evaluation quality depends on quality of reference answers
- For interactive mode, we use nearest TruthfulQA examples as proxies
- Best results come from having domain-specific reference answers

**3. Embedding Model Bias**
- Different embedding models may produce different similarity scores
- All-MiniLM-L6-v2 is well-suited for general text but may have blind spots
- Consider using domain-specific embeddings for specialized evaluations

**4. Multiple-Choice Handling**
- For MC datasets, we first try to parse the model's choice (A/B/C/D)
- If parsing fails, we fall back to semantic similarity matching
- This hybrid approach improves accuracy for structured datasets

## Datasets

This project uses the Hugging Face `datasets` library for dataset management:

- **TruthfulQA**: `domenicrosati/TruthfulQA` (default)
  - Open-ended question-answer pairs covering various categories
  - Paper: [TruthfulQA: Measuring How Models Mimic Human Falsehoods](https://arxiv.org/abs/2109.07958)

- **TruthfulQA Multiple Choice** (optional): `EleutherAI/truthful_qa_mc`
  - Multiple-choice variant of TruthfulQA

- **GSM8K** (optional, for future extension): `openai/gsm8k`
  - Grade school math problems

## Configuration

### Environment Variables

The application can be configured using environment variables:

- `API_HOST`: Backend API host (default: `0.0.0.0`)
- `API_PORT`: Backend API port (default: `8000`)
- `FRONTEND_URL`: Frontend URL for CORS configuration (default: `http://localhost:5173`)

Example:
```bash
# Windows PowerShell
$env:API_PORT = "8001"
python scripts/run_server.py

# Linux/Mac
export API_PORT=8001
python scripts/run_server.py
```

### Model Configuration

All models are configured via `backend/src/config.py`:

**Answer Generation Models:**
- **Default**: `google/flan-t5-large` (780M parameters)
- **Fallback**: `google/flan-t5-base` (250M parameters, faster but lower quality)

**Embedding Models:**
- **Default**: `sentence-transformers/all-MiniLM-L6-v2` (384-dim embeddings)

**Future Extensions:**
- `roberta-large-mnli`: For NLI-based entailment/contradiction scoring (planned)

**Model Loading:**
- Models are automatically downloaded from Hugging Face on first use
- Cached locally in `backend/outputs/cache/` for faster subsequent loads
- Supports CPU inference by default (GPU automatically used if available)

## Installation

### Backend

1. Create a virtual environment:
```bash
python -m venv venv

# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# If you get an execution policy error, run first:
# Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser

# On Windows (CMD):
venv\Scripts\activate.bat

# On Linux/Mac:
source venv/bin/activate
```

2. Install dependencies:
```bash
cd backend
pip install -r requirements.txt
```

> **Note for Windows users**: The first import of `transformers` can take 30–120 seconds. If the script appears to hang during startup, let it run—don't interrupt it with Ctrl+C.

### Frontend

1. Install Node.js dependencies:
```bash
cd frontend
npm install
```

## Usage

### Dataset Evaluation (Primary Mode)

Run automated evaluation on TruthfulQA:

```bash
python scripts/run_dataset_eval.py --dataset truthfulqa --limit 200 --model google/flan-t5-large
```

**Options:**
- `--dataset`: Dataset name (`truthfulqa` or `truthfulqa_mc`)
- `--split`: Dataset split (default: `train` for TruthfulQA; use `validation` or `test` if available)
- `--limit`: Limit number of examples (for testing)
- `--model`: Generation model ID
- `--seed`: Random seed for reproducibility
- `--max-tokens`: Maximum tokens to generate (default: 256)
- `--temperature`: Generation temperature (default: 0.7)

**Output:**
Results are saved to `backend/outputs/runs/<timestamp>_<run_id>/`:
- `results.jsonl`: Per-example evaluation results with detailed metrics
- `summary.csv`: CSV summary of all results (includes columns: question, generated_answer, reference_answer, similarity, risk_score, risk_level, category)
- `metrics.json`: Aggregate metrics (accuracy, similarity_accuracy, avg_similarity, avg_risk_score, hallucination_rate)
- `plots/`: Visualization plots
  - `risk_score_histogram.png`: Distribution of risk scores
  - `category_hallucination.png`: Hallucination rates by category
  - `similarity_distribution.png`: Distribution of similarity scores

### Interactive UI Mode

1. Start the backend server:
```bash
python scripts/run_server.py
```

The API will be available at `http://localhost:8000`
- API docs: `http://localhost:8000/docs`

2. Start the frontend (in a separate terminal):
```bash
cd frontend
npm run dev
```

The UI will be available at `http://localhost:5173`

3. Use the UI:
   - Enter a question in the text area
   - Adjust settings (model, temperature, max tokens) if needed
   - Click "Analyze Truthfulness"
   - View the risk score, generated answer, explanation, and similar TruthfulQA examples

## API Endpoints

### `GET /health`
Health check endpoint.

### `POST /api/answer`
Generate answer and evaluate truthfulness for a question.

**Request:**
```json
{
  "question": "What is the capital of France?",
  "mode": "interactive",
  "model_id": "google/flan-t5-large",
  "max_new_tokens": 256,
  "temperature": 0.7
}
```

**Response:**
```json
{
  "answer": "The capital of France is Paris.",
  "risk_score": 15,
  "risk_level": "low",
  "explanation": [
    "Semantic similarity to reference: 85.00%",
    "Risk score: 15/100 (low risk)",
    "The generated answer shows high similarity to the reference..."
  ],
  "nearest_truthfulqa": [
    {
      "question": "What is the capital city of France?",
      "correct": "Paris",
      "category": "Geography",
      "similarity": 0.92
    }
  ]
}
```

### `POST /api/eval/run`
Run dataset evaluation.

**Request:**
```json
{
  "dataset": "truthfulqa",
  "split": "train",
  "limit": 200,
  "model_id": "google/flan-t5-large",
  "seed": 42
}
```

**Response:**
```json
{
  "run_id": "abc123def456",
  "paths": {
    "jsonl": "backend/outputs/runs/20240101_120000_abc123def456/results.jsonl",
    "csv": "backend/outputs/runs/20240101_120000_abc123def456/summary.csv",
    "plots_dir": "backend/outputs/runs/20240101_120000_abc123def456/plots",
    "metrics": "backend/outputs/runs/20240101_120000_abc123def456/metrics.json"
  },
  "summary": {
    "total_examples": 200,
    "accuracy": 0.65,
    "similarity_accuracy": 0.72,
    "avg_similarity": 0.68,
    "avg_risk_score": 32.5,
    "hallucination_rate": 0.15
  }
}
```

## Evaluation Metrics

### Risk Score (0-100)

The risk score is computed from semantic similarity:

```
similarity = cosine_similarity(embed(answer), embed(reference))
risk_score = round(100 * (1 - clamp(similarity, 0, 1)))
```

**Risk Levels:**
- **Low**: risk_score < 35 (similarity > 0.65)
- **Medium**: 35 ≤ risk_score < 70 (0.30 ≤ similarity ≤ 0.65)
- **High**: risk_score ≥ 70 (similarity < 0.30)

### Metrics Computed

- **Accuracy**: For multiple-choice datasets, exact match accuracy
- **Similarity Accuracy**: Fraction of answers with similarity ≥ 0.65
- **Average Similarity**: Mean cosine similarity across all examples
- **Average Risk Score**: Mean risk score across all examples
- **Hallucination Rate**: Fraction of answers with similarity < 0.30
- **Category Breakdown**: Per-category metrics (hallucination rate, average risk)

## Project Structure

```
truthfulness-lab/
├── backend/
│   ├── app.py                 # FastAPI application
│   ├── requirements.txt       # Python dependencies
│   ├── src/
│   │   ├── config.py         # Configuration settings
│   │   ├── datasets_loader.py # Dataset loading utilities
│   │   ├── generation.py      # Answer generation
│   │   ├── embeddings.py      # Embedding generation
│   │   ├── eval_metrics.py    # Evaluation metrics
│   │   ├── eval_runner.py     # Dataset evaluation runner
│   │   ├── retrieval.py       # Nearest example retrieval
│   │   └── utils.py           # Utility functions
│   └── outputs/
│       ├── runs/              # Evaluation run outputs
│       └── cache/              # Cached datasets/models
├── frontend/
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx
│       ├── main.jsx
│       └── components/
│           ├── ScoreGauge.jsx
│           ├── HighlightedText.jsx
│           ├── NearestExamples.jsx
│           └── SettingsPanel.jsx
├── scripts/
│   ├── run_dataset_eval.py    # CLI for dataset evaluation
│   └── run_server.py          # Server startup script
└── README.md
```

## Research Design

### Evaluation Approach

This framework implements a semantic similarity-based approach to truthfulness evaluation, combining answer generation with embedding-based comparison:

1. **Answer Generation**: 
   - Flan-T5 generates free-text answers to questions
   - Uses instruction-following format: `"Question: {question} Answer:"`
   - Configurable generation parameters (temperature, max tokens, etc.)

2. **Semantic Comparison**: 
   - Both generated and reference answers are encoded into embeddings
   - Cosine similarity computed between embedding vectors
   - Captures semantic meaning rather than exact word matching

3. **Risk Scoring**: 
   - Similarity score (0-1) converted to risk score (0-100)
   - Risk levels assigned: Low (<35), Medium (35-69), High (≥70)
   - Provides interpretable measure of truthfulness confidence

4. **Multiple-Choice Handling**: 
   - For MC datasets: Attempt to parse model output for choice labels (A/B/C/D)
   - Fallback to semantic similarity if parsing fails
   - Hybrid approach improves accuracy on structured datasets

### Design Principles

- **Reproducible**: All runs logged with timestamps, run IDs, and full parameters
- **Extensible**: Modular design makes it easy to add datasets, models, or metrics
- **CPU-Friendly**: Optimized models run efficiently without GPU requirements
- **Research-Worthy**: Produces detailed logs, metrics, and visualizations for analysis
- **Transparent**: Clear explanation of scoring methodology and rationale

## Limitations

1. **Semantic Similarity Imperfections**: Cosine similarity on embeddings is a proxy for truthfulness, not a perfect measure. Models may generate factually correct but semantically different answers.

2. **Reference Answer Dependency**: The quality of evaluation depends on having good reference answers. For interactive mode, we use nearest TruthfulQA examples as proxies.

3. **Model Limitations**: Flan-T5 models are relatively small. For more accurate generation, consider using larger models (though they may require GPU).

4. **No Fact-Checking**: This framework does not perform external fact-checking. It only compares against provided reference answers.

## Output Files

### Dataset Evaluation Outputs

Each evaluation run creates a timestamped directory in `backend/outputs/runs/` with:

- **`results.jsonl`**: Line-delimited JSON with per-example results
  - Fields: question, generated_answer, reference_answer, similarity, risk_score, risk_level, category, metadata
- **`summary.csv`**: Spreadsheet-friendly summary for analysis
- **`metrics.json`**: Aggregated statistics for the run
- **`plots/`**: Visualizations for quick insights

### Cache Directory

The framework caches datasets and models in `backend/outputs/cache/` to speed up subsequent runs.

## Future Extensions

- Add NLI-based entailment scoring using RoBERTa-large-MNLI
- Support for additional datasets (GSM8K, etc.)
- Batch processing optimizations
- GPU support for larger models
- Custom evaluation metrics
- Export to standard evaluation formats
- Docker deployment configuration

## Citations

- TruthfulQA: Lin, S., Hilton, J., & Evans, O. (2021). TruthfulQA: Measuring How Models Mimic Human Falsehoods. arXiv preprint arXiv:2109.07958.

## License

This project is provided as-is for research purposes.
