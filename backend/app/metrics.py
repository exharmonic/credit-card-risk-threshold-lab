import math

import numpy as np


def _fmt_threshold(value: float) -> str:
    """Format to 4 decimals, stripping trailing zeros down to at least 2 decimals."""
    s = f"{value:.4f}".rstrip("0")
    if s.endswith("."):
        return s + "00"
    decimals = len(s.split(".")[1])
    return s + ("0" * max(0, 2 - decimals))


def evaluate_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    capacity_rate: float = 0.15,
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

    precision = tp / review_count if review_count > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0
    recall = tp / positives if positives > 0 else 0.0
    fpr = fp / negatives if negatives > 0 else 0.0
    base_rate = positives / total if total > 0 else 0.0
    # Lift: how many times better than reviewing accounts at random.
    lift = precision / base_rate if base_rate > 0 else 0.0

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
        "base_rate": round(base_rate, 4),
        "lift": round(lift, 4),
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
    """Rank-based cutoff: review the top floor(capacity * N) scores.

    Lowering the threshold never reduces caught defaults, so under a hard
    review cap the best cutoff is the lowest one that still fits the cap,
    i.e. the score of the k-th highest account. Ties at the cutoff are
    resolved by moving the cutoff up so the cap is never exceeded.

    Raises ValueError if the cap allows fewer than one review.
    """
    if not 0.0 < capacity_rate <= 1.0:
        raise ValueError("Capacity rate must be within the range (0, 1]")

    y_prob = np.asarray(y_prob, dtype=float)
    k = math.floor(capacity_rate * len(y_prob))
    if k < 1:
        raise ValueError(
            "Review capacity is too small: it allows fewer than one account."
        )

    cutoff = float(np.sort(y_prob)[::-1][k - 1])
    if np.sum(y_prob >= cutoff) > k:  # ties push us over the cap
        higher = y_prob[y_prob > cutoff]
        cutoff = float(higher.min()) if higher.size else 1.0

    threshold = min(1.0, math.ceil(round(cutoff * 1e4, 6)) / 1e4)
    return evaluate_threshold(y_true, y_prob, threshold, capacity_rate)


def build_threshold_curve(
    y_true: np.ndarray, y_prob: np.ndarray, capacity_rate: float = 0.15
) -> list[dict]:
    return [
        evaluate_threshold(y_true, y_prob, t / 100.0, capacity_rate)
        for t in range(1, 100)
    ]


def compare_thresholds(a: dict, b: dict) -> dict:
    """Prefer the option that fits the cap and catches the most defaults.

    If neither fits, prefer the smaller overshoot.
    """
    feasible = [r for r in (a, b) if r["within_capacity"]]
    if feasible:
        return max(feasible, key=lambda r: (r["correct_flags"], -r["review_count"]))
    return min((a, b), key=lambda r: r["review_count"])


def build_justification(a: dict, b: dict) -> dict:
    chosen = compare_thresholds(a, b)
    other = b if chosen is a else a
    cap = chosen["max_review_capacity"]
    cap_rate = chosen["capacity_rate"]
    t, o = chosen["threshold"], other["threshold"]
    t_str, o_str = _fmt_threshold(t), _fmt_threshold(o)

    if chosen["within_capacity"]:
        first = (
            f"Under a {cap_rate:.0%} review cap ({cap:,} accounts), "
            f"τ = {t_str} is preferred: it reviews {chosen['review_count']:,} "
            f"accounts and catches {chosen['correct_flags']:,} of "
            f"{chosen['observed_defaults']:,} observed defaults "
            f"({chosen['recall']:.1%} recall) at {chosen['precision']:.1%} "
            f"precision, {chosen['lift']:.2f}x better than reviewing at random "
            f"(base rate {chosen['base_rate']:.1%})."
        )
    else:
        first = (
            f"Neither threshold fits the {cap_rate:.0%} review cap ({cap:,} "
            f"accounts). τ = {t_str} is the smaller overshoot at "
            f"{chosen['review_count']:,} reviews."
        )

    if t == o:
        return {
            "preferred_threshold": t,
            "text": first + " Both inputs use the same threshold.",
        }

    diff = other["correct_flags"] - chosen["correct_flags"]
    if other["within_capacity"] and chosen["within_capacity"]:
        if diff < 0:
            second = (
                f" τ = {o_str} also fits the cap but catches {-diff:,} fewer defaults."
            )
        else:
            second = (
                f" τ = {o_str} fits the cap too and catches the same number of "
                f"defaults with {other['review_count'] - chosen['review_count']:,} "
                f"more reviews."
            )
    elif not other["within_capacity"] and chosen["within_capacity"]:
        over = other["review_count"] - cap
        second = (
            f" τ = {o_str} would review {other['review_count']:,} accounts, "
            f"{over:,} over the cap"
            + (
                f", catching {diff:,} more defaults only by overflowing the queue."
                if diff > 0
                else "."
            )
        )
    else:
        second = (
            f" τ = {o_str} reviews {other['review_count']:,} accounts, "
            f"{other['review_count'] - chosen['review_count']:,} more."
        )

    return {"preferred_threshold": t, "text": first + second}
