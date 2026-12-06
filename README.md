# Credit Card Risk Threshold Lab

An interactive model-validation workbench for backtesting manual-review queue thresholds on a fixed set of historical credit card accounts, under a stated review capacity.

![Dashboard screenshot](docs/image.png)

## Problem & Validation Design

A credit risk classifier outputs default probabilities, not decisions. Choosing a decision threshold **τ** trades off observed defaults caught against manual review volume and accounts flagged without an observed default.

- **Dataset:** [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients) (`id=350`, 30,000 accounts, 22.1% default rate), cached in `backend/data/uci_credit_card.csv` so the app runs offline.
- **Leakage guards & demographic exclusions:** The identifier (`ID`), the outcome (`default_next_month`) and the demographic fields (`SEX`, `EDUCATION`, `MARRIAGE`, `AGE`) are excluded from model inputs. The 19 remaining inputs are `LIMIT_BAL`, `PAY_0`, `PAY_2`–`PAY_6`, `BILL_AMT1`–`BILL_AMT6` and `PAY_AMT1`–`PAY_AMT6`. Excluding demographics removes their direct use only; no fairness audit was performed, and other features may act as proxies.
- **60 / 20 / 20 stratified split (`random_state=42`):**
  - **Train (18,000 accounts):** fits a `StandardScaler` + L2 `LogisticRegression` inside one scikit-learn `Pipeline`, so scaling never sees validation or holdout data.
  - **Validation (6,000 accounts):** used only to choose the operating cutoff. For a cap of k = floor(capacity × N) reviews, the cutoff is the k-th highest score, with ties handled and the value rounded up to 4 decimals so validation volume never exceeds the cap.
  - **Holdout (6,000 accounts, 1,327 observed defaults):** never used for any choice. Every dashboard metric is computed on it (ROC-AUC **0.708**, PR-AUC **0.4934**). Any validation-to-holdout volume drift is shown, not hidden.
- **Definitions** (an account is flagged when score ≥ τ): review volume = TP + FP; correct flags = TP; false flags = FP; missed defaults = FN; lift = precision ÷ base default rate.

## Threshold Comparison (15% Review Capacity)

The cap is 900 of 6,000 holdout accounts. Two thresholds were compared on the same holdout:

| τ | Reviews | Caught (TP) | False flags (FP) | Missed (FN) | Precision | Recall | Lift |
|---|---------|-------------|------------------|-------------|-----------|--------|------|
| 0.3548 (validation cutoff) | 916 (15.3%) | 548 | 368 | 779 | 59.8% | 41.3% | 2.71x |
| 0.50 (standard) | 480 (8.0%) | 335 | 145 | 992 | 69.8% | 25.2% | 3.16x |

**Choice: τ = 0.3548.**

- It catches **213 more defaults** (548 vs 335) than τ = 0.50, raising recall from 25.2% to 41.3%.
- The cost is 223 more false flags (368 vs 145) and lower precision (59.8% vs 69.8%). It is still 2.71x better than reviewing at random (base rate 22.1%).
- τ = 0.50 is conservative: it leaves 420 of the 900 review slots unused (53.3% utilization) and misses 213 more defaults.
- **The cap is exceeded by 16 accounts (1.8%) on holdout.** The cutoff was set on validation to fit the cap there, and was deliberately **not** adjusted on the holdout. For a cutoff flagging about 15% of accounts, the count on a 6,000-account sample varies by roughly ±28 (one standard deviation), so a 16-account overshoot is normal sampling variation. It does not change the conclusion: removing the 16 lowest-scored flagged accounts to hit exactly 900 would cost at most 16 caught defaults, leaving at least 532, against 335 for τ = 0.50.
- **Dashboard note vs. this recommendation:** the dashboard's automated Validation Note applies a strict rule (only thresholds within the cap are eligible), so for this pair it prefers τ = 0.50. This README recommends τ = 0.3548 because the overshoot is small and within sampling noise. If the cap were a hard physical limit, the review queue would be filled in score order up to 900 accounts instead of by a fixed cutoff.

## Using the Dashboard

- **Decision threshold (τ)** slider/box: updates review volume, caught defaults, false flags, missed defaults, precision, recall, FPR and lift on the holdout. The tag shows whether volume is within the capacity cap.
- **Manual review capacity** slider/box (5–40% of holdout): changes the cap and the validation-selected cutoff.
- **Side-by-side comparison:** two thresholds (A and B) on the same holdout, plus automated justification text. A is set to the validation cutoff on first load and is not overwritten by later capacity changes.
- **Curve chart:** review volume, caught defaults and false flags across τ, with the capacity line and a marker at the current τ.
- **Coefficient chart:** top 10 standardized logistic regression coefficients.

## Project Structure

```text
credit-card-risk-threshold-lab/
├── .gitignore
├── README.md
├── backend/
│   ├── dataset.ipynb        # Exploratory data profiling; not used by the app
│   ├── app/
│   │   ├── main.py          # FastAPI app, lifespan startup, CORS, REST endpoints
│   │   ├── model.py         # Dataset loader, 60/20/20 split, leak-free sklearn Pipeline
│   │   ├── metrics.py       # Threshold evaluation, rank-based cutoff, lift, justification
│   │   └── schemas.py       # Pydantic request validation
│   ├── data/
│   │   └── uci_credit_card.csv
│   ├── tests/
│   │   └── test_pipeline.py # 10 offline unit and API tests (synthetic data)
│   ├── pytest.ini
│   └── requirements.txt
└── frontend/
    ├── .env.example
    ├── eslint.config.js
    ├── index.html
    ├── package.json
    ├── vite.config.js
    └── src/
        ├── App.jsx          # React + Recharts dashboard
        ├── App.css
        ├── index.css
        └── main.jsx
```

## Quick Start

```bash
git clone <repo_url>
cd credit-card-risk-threshold-lab
```

### 1. Backend and tests

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -v                        # 10 offline tests
uvicorn app.main:app --reload --port 8000
```

### 2. Frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. To use a different backend address, copy `frontend/.env.example` to `frontend/.env` and set `VITE_API_BASE`; set `ALLOWED_ORIGINS` (comma-separated) on the backend if the frontend runs on a different origin.

## API Endpoints

- `GET /api/health`: service status and holdout size.
- `GET /api/overview?capacity_rate=0.15`: split sizes, ROC-AUC, PR-AUC, standardized coefficients, 99-point threshold curve, and the validation-selected cutoff evaluated on holdout.
- `GET /api/evaluate?threshold=0.50&capacity_rate=0.15`: holdout review volume, caught defaults, false flags, missed defaults, precision, recall, FPR, lift and capacity utilization.
- `POST /api/compare`: compares exactly two thresholds under a stated capacity and returns justification text, e.g. `{"thresholds": [0.3548, 0.50], "capacity_rate": 0.15}`.

## Limitations

- Logistic regression is a simple baseline: untuned and uncalibrated.
- The six `BILL_AMT` features are strongly collinear, so their individual coefficients are unstable and should be read as a group.
- `PAY_0`, `PAY_2`–`PAY_6` are ordinal repayment-status codes treated as numeric.
- One fixed split and seed (42); results will vary somewhat with other splits.
- The cutoff is chosen on a finite validation set, so holdout volume can land above or below the cap (here, 916 vs 900).
- Observed defaults are historical labels. The tool does not weigh the cost of a missed default against the cost of a wasted review.
- No fairness audit was performed; excluding demographic columns does not rule out proxy effects.

## Open-Source Libraries, Data & AI Disclosure

- **Libraries and data:** FastAPI, Uvicorn, Pydantic, scikit-learn, pandas, NumPy, pytest, httpx, ucimlrepo, React, Vite, Recharts; UCI Machine Learning Repository dataset `id=350`.
- **AI usage:** Gemini was used for initial architecture planning and first-pass scaffolding. Claude was used to review the code and to help implement the validation/holdout split, the rank-based threshold search, frontend fixes and the test suite. All reported figures come from running the application.
