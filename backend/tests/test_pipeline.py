import numpy as np

from fastapi.testclient import TestClient
from app.main import app
from app.metrics import evaluate_threshold
from app.model import train_and_score_holdout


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


def test_model_excludes_ids_and_demographics():
    state = train_and_score_holdout()
    assert "ID" not in state["features_used"]
    assert "SEX" not in state["features_used"]
    assert state["holdout_size"] == 6000
    assert 0.5 < state["roc_auc"] < 1.0


def test_api_endpoints():
    with TestClient(app) as client:
        r_overview = client.get("/api/overview?capacity_rate=0.15")
        assert r_overview.status_code == 200
        overview = r_overview.json()
        assert overview["holdout_size"] == 6000
        assert len(overview["curve"]) > 0
        assert overview["recommended"]["within_capacity"] is True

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
        assert len(r_cmp.json()["comparisons"]) == 2

        r_bad = client.post(
            "/api/compare", json={"thresholds": [-0.2, 1.5], "capacity_rate": 0.15}
        )
        assert r_bad.status_code == 422
