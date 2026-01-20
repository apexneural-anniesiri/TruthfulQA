# Quick Start Guide - Windows PowerShell

## Step 1: Create Virtual Environment (if not already created)
```powershell
python -m venv venv
```

## Step 2: Activate Virtual Environment

**Option A: PowerShell (Recommended)**
```powershell
.\venv\Scripts\Activate.ps1
```

If you get an execution policy error, run this first:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

**Option B: Command Prompt (CMD)**
```cmd
venv\Scripts\activate.bat
```

**Option C: Direct activation**
```powershell
& .\venv\Scripts\Activate.ps1
```

## Step 3: Install Backend Dependencies
```powershell
cd backend
pip install -r requirements.txt
```

## Step 4: Test Installation
```powershell
# Make sure you're in the project root (C:\Apex\truthfullness_research)
cd C:\Apex\truthfullness_research
python scripts/run_dataset_eval.py --dataset truthfulqa --limit 5
```

Note: on Windows, the first import of `transformers` can take 30–120 seconds. If you see it
“hang” during startup, let it run—don’t Ctrl+C.

## Step 5: Run Server (Terminal 1)
```powershell
# From project root
python scripts/run_server.py
```

## Step 6: Run Frontend (Terminal 2)
```powershell
cd frontend
npm install
npm run dev
```

Then open `http://localhost:5173` in your browser.
