import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.metrics import (
    _fmt_threshold,
    build_justification,
    evaluate_threshold,
    find_optimal_threshold_for_capacity,
)
from app.model import TARGET_COL, train_and_score_holdout


@pytest.fixture(scope="module")
def synthetic_df() -> pd.DataFrame:
    """Small UCI-shaped dataset so tests never touch the network."""
    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame({f"X{i}": rng.normal(size=n) for i in range(1, 24)})
    logit = 1.2 * df["X6"] + 0.5 * df["X12"] - 1.4
    df[TARGET_COL] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df["ID"] = np.arange(n)
    return df


def test_confusion_matrix_identities():
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_prob = np.array([0.8, 0.4, 0.7, 0.2, 0.5, 0.1])
    res = evaluate_threshold(y_true, y_prob, threshold=0.5, capacity_rate=0.5)

    assert res["review_count"] == 3
    assert res["correct_flags"] == 2
    assert res["false_flags"] == 1
    assert res["missed_defaults"] == 1
    assert res["true_negatives"] == 2
    assert res["within_capacity"] is True


def test_zero_review_count_no_zero_division():
    y_true = np.array([1, 0, 1])
    y_prob = np.array([0.5, 0.2, 0.4])
    res = evaluate_threshold(y_true, y_prob, threshold=1.0, capacity_rate=0.5)
    assert res["review_count"] == 0
    assert res["precision"] == 0.0
    assert res["recall"] == 0.0
    assert res["lift"] == 0.0


def test_optimal_threshold_fills_but_never_exceeds_capacity():
    rng = np.random.default_rng(1)
    y_prob = rng.random(1000)
    y_true = (rng.random(1000) < y_prob).astype(int)
    res = find_optimal_threshold_for_capacity(y_true, y_prob, capacity_rate=0.15)
    assert res["within_capacity"] is True
    assert 148 <= res["review_count"] <= 150


def test_optimal_threshold_handles_ties_without_exceeding_cap():
    y_prob = np.array([0.9, 0.9, 0.9, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.01])
    y_true = np.array([1, 1, 0, 1, 0, 0, 0, 0, 0, 0])
    res = find_optimal_threshold_for_capacity(y_true, y_prob, capacity_rate=0.2)
    assert res["within_capacity"] is True


def test_optimal_threshold_raises_when_capacity_allows_no_reviews():
    y_prob = np.linspace(0, 1, 1000)
    with pytest.raises(ValueError):
        find_optimal_threshold_for_capacity(
            np.zeros(1000, dtype=int), y_prob, capacity_rate=0.0005
        )


def test_justification_prefers_feasible_threshold_with_more_catches():
    y_true = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0])
    y_prob = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    a = evaluate_threshold(y_true, y_prob, 0.75, capacity_rate=0.3)  # 2 reviews
    b = evaluate_threshold(y_true, y_prob, 0.35, capacity_rate=0.3)  # 6 reviews
    out = build_justification(a, b)
    assert out["preferred_threshold"] == 0.75
    assert "over the cap" in out["text"]


def test_justification_same_threshold():
    y_true = np.array([1, 0, 1, 0])
    y_prob = np.array([0.9, 0.6, 0.4, 0.1])
    a = evaluate_threshold(y_true, y_prob, 0.5, capacity_rate=0.5)
    b = evaluate_threshold(y_true, y_prob, 0.5, capacity_rate=0.5)
    assert "same threshold" in build_justification(a, b)["text"]


def test_fmt_threshold():
    assert _fmt_threshold(0.5) == "0.50"
    assert _fmt_threshold(0.2813) == "0.2813"
    assert _fmt_threshold(1.0) == "1.00"
    assert _fmt_threshold(0.0) == "0.00"


def test_model_split_and_feature_exclusions(synthetic_df):
    state = train_and_score_holdout(synthetic_df)
    n = len(synthetic_df)
    assert state["train_size"] + state["val_size"] + state["holdout_size"] == n
    assert state["holdout_size"] == int(0.2 * n)
    assert state["val_size"] == int(0.2 * n)
    for banned in ("ID", "SEX", "EDUCATION", "MARRIAGE", "AGE", TARGET_COL):
        assert banned not in state["features_used"]
    assert 0.5 < state["roc_auc"] < 1.0


def test_api_endpoints(monkeypatch, synthetic_df):
    monkeypatch.setattr(
        main_module,
        "train_and_score_holdout",
        lambda: train_and_score_holdout(synthetic_df),
    )
    with TestClient(main_module.app) as client:
        r_overview = client.get("/api/overview?capacity_rate=0.15")
        assert r_overview.status_code == 200
        overview = r_overview.json()
        assert overview["holdout_size"] == 600
        assert len(overview["curve"]) > 0
        rec = overview["recommended"]
        # Chosen on validation, so it fits the cap there...
        assert rec["selected_on_validation"]["within_capacity"] is True
        # ...and the holdout volume should land close to the cap.
        assert abs(rec["review_rate"] - 0.15) < 0.05

        r_eval = client.get("/api/evaluate?threshold=0.5&capacity_rate=0.15")
        assert r_eval.status_code == 200
        data = r_eval.json()["current"]
        assert (
            data["correct_flags"] + data["missed_defaults"] == data["observed_defaults"]
        )
        assert data["correct_flags"] + data["false_flags"] == data["review_count"]

        r_cmp = client.post(
            "/api/compare", json={"thresholds": [0.37, 0.50], "capacity_rate": 0.15}
        )
        assert r_cmp.status_code == 200
        body = r_cmp.json()
        assert len(body["comparisons"]) == 2
        assert body["justification"]["text"]

        r_bad = client.post(
            "/api/compare", json={"thresholds": [-0.2, 1.5], "capacity_rate": 0.15}
        )
        assert r_bad.status_code == 422

        r_three = client.post(
            "/api/compare",
            json={"thresholds": [0.1, 0.2, 0.3], "capacity_rate": 0.15},
        )
        assert r_three.status_code == 422

        r_tiny = client.get("/api/evaluate?threshold=0.5&capacity_rate=0.0001")
        assert r_tiny.status_code == 400
