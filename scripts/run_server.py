"""Script to start the FastAPI server."""
import sys
from pathlib import Path

# Add backend to path
backend_path = Path(__file__).parent.parent / "backend"
sys.path.insert(0, str(backend_path))

import uvicorn
from src.config import API_HOST, API_PORT

if __name__ == "__main__":
    print("=" * 60)
    print("Truthfulness Lab - API Server")
    print("=" * 60)
    print(f"Starting server on {API_HOST}:{API_PORT}")
    print(f"API docs: http://{API_HOST}:{API_PORT}/docs")
    print("=" * 60)
    print()
    
    uvicorn.run(
        "app:app",
        host=API_HOST,
        port=API_PORT,
        reload=True,
        app_dir=str(backend_path),
    )
