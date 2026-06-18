# Hybrid GNN + LLM Fraud Detection

Real-time fraud detection pipeline combining **Graph Neural Networks (GraphSAGE)** with **LLM contextual analysis** (Groq or mock heuristics).

## Architecture

- **Backend** — FastAPI + PyTorch GNN + transaction simulator + LLM evaluator
- **Dashboard** — Streamlit UI polling FastAPI REST endpoints

## Quick Start

### 1. Backend (port 8000)

```bash
cd backend
python app.py
```

### 2. Dashboard (port 8501)

```bash
cd dashboard
pip install -r requirements.txt
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

Optional: set `FASTAPI_URL` if the backend is not on `http://127.0.0.1:8000`.

### 3. Groq API (optional)

Paste a Groq API key in the dashboard sidebar, or set `GROQ_API_KEY` in the environment before starting the backend.

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/api/status` | Health and config |
| GET | `/api/pipeline-results` | Recent pipeline results (supports `?since=` timestamp) |
| GET | `/api/transactions` | Raw simulated transactions |
| POST | `/api/settings` | Update threshold, stream speed, Groq key |
| POST | `/api/evaluate` | Sandbox custom transaction evaluation |


## Project Layout

```
backend/          FastAPI server, GNN model, simulator, LLM evaluator
dashboard/        Streamlit dashboard (api_client, graph/pipeline components)
```
