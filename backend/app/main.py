import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from app.metrics import (
    build_justification,
    build_threshold_curve,
    evaluate_threshold,
    find_optimal_threshold_for_capacity,
)
from app.model import train_and_score_holdout
from app.schemas import CompareRequest

MODEL_STATE: dict = {}

ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]


@asynccontextmanager
async def lifespan(_: FastAPI):
    MODEL_STATE.update(train_and_score_holdout())
    yield


app = FastAPI(title="Credit Card Risk Threshold Lab API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _recommended(capacity_rate: float) -> dict:
    """Choose the cutoff on the VALIDATION split, report it on the HOLDOUT.

    The holdout labels never influence the choice, so the reported numbers
    are an unbiased estimate. The validation-side result is attached so the
    analyst can see how far holdout volume drifts from the cap.
    """
    try:
        selected = find_optimal_threshold_for_capacity(
            MODEL_STATE["y_val"], MODEL_STATE["y_val_prob"], capacity_rate
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    holdout = evaluate_threshold(
        MODEL_STATE["y_holdout"],
        MODEL_STATE["y_holdout_prob"],
        selected["threshold"],
        capacity_rate,
    )
    return {**holdout, "selected_on_validation": selected}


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
        "val_size": MODEL_STATE["val_size"],
        "holdout_size": MODEL_STATE["holdout_size"],
        "val_default_rate": MODEL_STATE["val_default_rate"],
        "holdout_default_rate": MODEL_STATE["holdout_default_rate"],
        "roc_auc": MODEL_STATE["roc_auc"],
        "pr_auc": MODEL_STATE["pr_auc"],
        "features_used": MODEL_STATE["features_used"],
        "excluded_columns": MODEL_STATE["excluded_columns"],
        "feature_importance": MODEL_STATE["feature_importance"],
        "recommended": _recommended(capacity_rate),
        "curve": build_threshold_curve(y_true, y_prob, capacity_rate),
    }


@app.get("/api/evaluate")
def evaluate(
    threshold: float = Query(0.50, ge=0.0, le=1.0),
    capacity_rate: float = Query(0.15, gt=0.0, le=1.0),
):
    return {
        "current": evaluate_threshold(
            MODEL_STATE["y_holdout"],
            MODEL_STATE["y_holdout_prob"],
            threshold,
            capacity_rate,
        ),
        "recommended": _recommended(capacity_rate),
    }


@app.post("/api/compare")
def compare(req: CompareRequest):
    y_true = MODEL_STATE["y_holdout"]
    y_prob = MODEL_STATE["y_holdout_prob"]
    results = [
        evaluate_threshold(y_true, y_prob, t, req.capacity_rate) for t in req.thresholds
    ]
    return {
        "capacity_rate": req.capacity_rate,
        "comparisons": results,
        "justification": build_justification(results[0], results[1]),
        "recommended": _recommended(req.capacity_rate),
    }
