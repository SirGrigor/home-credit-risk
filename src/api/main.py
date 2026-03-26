"""FastAPI application for Home Credit Risk prediction."""
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pathlib import Path

from .schemas import (
    ApplicationInput, BatchInput, PredictionResult, BatchResult, HealthResponse
)
from .predict import predictor
from .sample_data import get_all_samples, get_sample_by_id, get_samples_by_category

STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup."""
    predictor.load()
    print(f"Models loaded: {predictor.metadata['model']}, AUC: {predictor.metadata['cv_auc_roc']}")
    yield


app = FastAPI(
    title="Home Credit Risk API",
    description="Loan default prediction with explainable ML",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check."""
    return HealthResponse(
        status="ok",
        model=predictor.metadata["model"],
        n_features=predictor.metadata["n_features"],
        auc_roc=predictor.metadata["cv_auc_roc"],
    )


@app.post("/predict", response_model=PredictionResult)
async def predict(application: ApplicationInput):
    """Predict default probability for a single application."""
    try:
        return predictor.predict(application)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchResult)
async def predict_batch(batch: BatchInput):
    """Predict default probability for multiple applications (max 100)."""
    try:
        predictions = [predictor.predict(app) for app in batch.applications]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

    summary = {
        "total": len(predictions),
        "auto_approve": sum(1 for p in predictions if p.decision == "AUTO-APPROVE"),
        "manual_review": sum(1 for p in predictions if p.decision == "MANUAL REVIEW"),
        "auto_reject": sum(1 for p in predictions if p.decision == "AUTO-REJECT"),
        "avg_probability": round(
            sum(p.probability for p in predictions) / len(predictions), 4
        ),
    }

    return BatchResult(predictions=predictions, summary=summary)


@app.get("/sample-data")
async def sample_data():
    """Get all sample applications for testing."""
    return get_all_samples()


@app.get("/sample-data/category/{category}")
async def sample_data_by_category(category: str):
    """Get sample applications by category: low, high, mid, edge."""
    samples = get_samples_by_category(category)
    if not samples:
        raise HTTPException(status_code=404, detail=f"Category '{category}' not found. Use: low, high, mid, edge")
    return samples


@app.get("/sample-data/{sample_id}")
async def sample_data_by_id(sample_id: str):
    """Get a specific sample application by ID."""
    sample = get_sample_by_id(sample_id)
    if not sample:
        raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found")
    return sample


@app.get("/", response_class=HTMLResponse)
async def frontend():
    """Serve the frontend."""
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        return HTMLResponse("<h1>Home Credit Risk API</h1><p>Frontend not found. Use /docs for API docs.</p>")
    return HTMLResponse(html_path.read_text())
