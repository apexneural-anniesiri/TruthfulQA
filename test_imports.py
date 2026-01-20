"""Quick test to verify all imports work."""
import sys
print("Testing imports...")
print("Python version:", sys.version)

print("\n1. Testing transformers...")
try:
    import transformers
    print(f"   [OK] Transformers {transformers.__version__} imported")
except Exception as e:
    print(f"   [ERROR] {e}")
    sys.exit(1)

print("\n2. Testing T5 imports...")
try:
    from transformers import T5ForConditionalGeneration, T5Tokenizer
    print("   [OK] T5 classes imported")
except Exception as e:
    print(f"   [ERROR] {e}")
    sys.exit(1)

print("\n3. Testing sentence-transformers...")
try:
    import sentence_transformers
    print(f"   [OK] Sentence-transformers imported")
except Exception as e:
    print(f"   [ERROR] {e}")
    sys.exit(1)

print("\n4. Testing datasets...")
try:
    import datasets
    print(f"   [OK] Datasets imported")
except Exception as e:
    print(f"   [ERROR] {e}")
    sys.exit(1)

print("\n5. Testing torch...")
try:
    import torch
    print(f"   [OK] PyTorch {torch.__version__} imported")
except Exception as e:
    print(f"   [ERROR] {e}")
    sys.exit(1)

print("\n6. Testing project modules...")
try:
    import sys
    from pathlib import Path
    backend_path = Path(__file__).parent / "backend"
    sys.path.insert(0, str(backend_path))
    from src.config import DEFAULT_GENERATION_MODEL
    print(f"   [OK] Project modules imported (default model: {DEFAULT_GENERATION_MODEL})")
except Exception as e:
    print(f"   [ERROR] {e}")
    sys.exit(1)

print("\n[SUCCESS] All imports successful! The evaluation script should work.")
print("\nNote: The first import of transformers can take 30-60 seconds on Windows.")
print("      This is normal - just wait for it to complete.")
