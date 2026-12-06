from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from ucimlrepo import fetch_ucirepo

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "uci_credit_card.csv"

FINANCIAL_FEATURE_MAP = {
    "X1": "LIMIT_BAL",
    "X6": "PAY_0",
    "X7": "PAY_2",
    "X8": "PAY_3",
    "X9": "PAY_4",
    "X10": "PAY_5",
    "X11": "PAY_6",
    "X12": "BILL_AMT1",
    "X13": "BILL_AMT2",
    "X14": "BILL_AMT3",
    "X15": "BILL_AMT4",
    "X16": "BILL_AMT5",
    "X17": "BILL_AMT6",
    "X18": "PAY_AMT1",
    "X19": "PAY_AMT2",
    "X20": "PAY_AMT3",
    "X21": "PAY_AMT4",
    "X22": "PAY_AMT5",
    "X23": "PAY_AMT6",
}
TARGET_COL = "default_next_month"


def load_dataset(cache_path: Path = DATA_PATH) -> pd.DataFrame:
    if cache_path.exists():
        return pd.read_csv(cache_path)

    ds = fetch_ucirepo(id=350)
    df = ds.data.features.copy()

    df[TARGET_COL] = ds.data.targets.iloc[:, 0]
    if ds.data.ids is not None:
        df["ID"] = ds.data.ids.iloc[:, 0]

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache_path, index=False)
    return df


def train_and_score_holdout(
    df: pd.DataFrame | None = None,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
) -> dict:

    # Split (of the full data): 60% train / 20% validation / 20% holdout.
    if df is None:
        df = load_dataset()

    feature_codes = list(FINANCIAL_FEATURE_MAP.keys())
    X = pd.DataFrame(df[feature_codes]).rename(columns=FINANCIAL_FEATURE_MAP)
    y = df[TARGET_COL].astype(int)

    assert "ID" not in X.columns and TARGET_COL not in X.columns

    X_dev, X_holdout, y_dev, y_holdout = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=val_size / (1.0 - test_size),
        stratify=y_dev,
        random_state=random_state,
    )
    y_val_arr = np.asarray(y_val, dtype=int)
    y_holdout_arr = np.asarray(y_holdout, dtype=int)

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_val_prob = np.asarray(pipeline.predict_proba(X_val)[:, 1], dtype=float)
    y_holdout_prob = np.asarray(pipeline.predict_proba(X_holdout)[:, 1], dtype=float)

    coefs = pipeline.named_steps["clf"].coef_[0]
    feature_importance = sorted(
        [
            {
                "feature": name,
                "coefficient": round(float(coef), 4),
                "abs_coefficient": round(abs(float(coef)), 4),
                "direction": "increases_risk" if coef >= 0 else "decreases_risk",
            }
            for name, coef in zip(X.columns, coefs)
        ],
        key=lambda item: item["abs_coefficient"],
        reverse=True,
    )

    return {
        "train_size": len(X_train),
        "val_size": len(X_val),
        "holdout_size": len(X_holdout),
        "val_default_rate": round(float(y_val_arr.mean()), 4),
        "holdout_default_rate": round(float(y_holdout_arr.mean()), 4),
        "roc_auc": round(float(roc_auc_score(y_holdout_arr, y_holdout_prob)), 4),
        "pr_auc": round(
            float(average_precision_score(y_holdout_arr, y_holdout_prob)), 4
        ),
        "features_used": list(X.columns),
        "excluded_columns": ["ID", "SEX", "EDUCATION", "MARRIAGE", "AGE", TARGET_COL],
        "feature_importance": feature_importance,
        "y_val": y_val_arr,
        "y_val_prob": y_val_prob,
        "y_holdout": y_holdout_arr,
        "y_holdout_prob": y_holdout_prob,
    }
