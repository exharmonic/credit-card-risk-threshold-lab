import math

import numpy as np


def evaluate_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    capacity_rate: float = 0.15,  # Setting 15% as the default capacity_rate
) -> dict:

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be within the range [0, 1]")
    if not 0.0 < capacity_rate <= 1.0:
        raise ValueError("Capacity rate must be within the range (0, 1]")

    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    total = len(y_true)
    positives = int(np.sum(y_true == 1))
    negatives = total - positives

    flagged = y_prob >= threshold
    tp = int(np.sum(flagged & (y_true == 1)))
    fp = int(np.sum(flagged & (y_true == 0)))
    tn = int(np.sum(~flagged & (y_true == 0)))
    fn = int(np.sum(~flagged & (y_true == 1)))

    review_count = tp + fp
    review_rate = review_count / total if total > 0 else 0.0
    max_reviews = math.floor(capacity_rate * total)

    precision = tp / (review_count) if review_count > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0
    recall = tp / positives if positives > 0 else 0.0
    fpr = fp / negatives if negatives > 0 else 0.0

    return {
        "threshold": round(float(threshold), 4),
        "total_accounts": total,
        "observed_defaults": positives,
        "review_count": review_count,
        "review_rate": round(review_rate, 4),
        "correct_flags": tp,
        "false_flags": fp,
        "missed_defaults": fn,
        "true_negatives": tn,
        "precision": round(precision, 4),
        "accuracy": round(accuracy, 4),
        "recall": round(recall, 4),
        "false_positive_rate": round(fpr, 4),
        "capacity_rate": round(float(capacity_rate), 4),
        "max_review_capacity": max_reviews,
        "within_capacity": review_count <= max_reviews,
        "capacity_utilization": round(review_count / max_reviews, 4)
        if max_reviews > 0
        else 0.0,
    }


def find_optimal_threshold_for_capacity(
    y_true: np.ndarray, y_prob: np.ndarray, capacity_rate: float = 0.15
) -> dict:
    candidates = [
        evaluate_threshold(y_true, y_prob, t / 100.0, capacity_rate)
        for t in range(1, 100)
    ]
    feasible = [c for c in candidates if c["within_capacity"]]
    if not feasible:
        return candidates[-1]
    return max(feasible, key=lambda c: (c["correct_flags"], -c["threshold"]))


def build_threshold_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    capacity_rate: float = 0.15,
) -> list[dict]:
    return [
        evaluate_threshold(y_true, y_prob, t / 100.0, capacity_rate)
        for t in range(5, 96, 5)
    ]
