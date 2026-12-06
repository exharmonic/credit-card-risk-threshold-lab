from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
from app.metrics import (
    build_threshold_curve,
    evaluate_threshold,
    find_optimal_threshold_for_capacity,
)
from app.model import train_and_score_holdout
from app.schemas import CompareRequest

MODEL_STATE: dict = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    MODEL_STATE.update(train_and_score_holdout())
    yield


app = FastAPI(title="Credit Card Risk Threshold Lab API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health():
    return {"status": "ok", "holdout_size": MODEL_STATE.get("holdout_size", 0)}


@app.get("/api/overview")
def overview(capacity_rate: float = Query(0.15, gt=0.0, le=1.0)):
    y_true = MODEL_STATE["y_holdout"]
    y_prob = MODEL_STATE["y_holdout_prob"]
    return {
        "model_name": "StandardScaler + LogisticRegression (L2)",
        "train_size": MODEL_STATE["train_size"],
        "holdout_size": MODEL_STATE["holdout_size"],
        "holdout_default_rate": MODEL_STATE["holdout_default_rate"],
        "roc_auc": MODEL_STATE["roc_auc"],
        "pr_auc": MODEL_STATE["pr_auc"],
        "features_used": MODEL_STATE["features_used"],
        "excluded_columns": MODEL_STATE["excluded_columns"],
        "feature_importance": MODEL_STATE["feature_importance"],
        "recommended": find_optimal_threshold_for_capacity(
            y_true, y_prob, capacity_rate
        ),
        "curve": build_threshold_curve(y_true, y_prob, capacity_rate),
    }


@app.get("/api/evaluate")
def evaluate(
    threshold: float = Query(0.50, ge=0.0, le=1.0),
    capacity_rate: float = Query(0.15, gt=0.0, le=1.0),
):
    try:
        y_true = MODEL_STATE["y_holdout"]
        y_prob = MODEL_STATE["y_holdout_prob"]
        return {
            "current": evaluate_threshold(y_true, y_prob, threshold, capacity_rate),
            "recommended": find_optimal_threshold_for_capacity(
                y_true, y_prob, capacity_rate
            ),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/compare")
def compare(req: CompareRequest):
    y_true = MODEL_STATE["y_holdout"]
    y_prob = MODEL_STATE["y_holdout_prob"]
    results = [
        evaluate_threshold(y_true, y_prob, t, req.capacity_rate) for t in req.thresholds
    ]
    recommended = find_optimal_threshold_for_capacity(y_true, y_prob, req.capacity_rate)
    return {
        "capacity_rate": req.capacity_rate,
        "comparisons": results,
        "recommended": recommended,
    }
