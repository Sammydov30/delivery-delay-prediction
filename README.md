# Delivery Delay Prediction

> Predicts late deliveries **at order time** so support can warn customers with
> a proactive SMS before they complain.
> **Result (simulated):** flags **30% of orders** as high-risk and catches
> **66% of the orders that end up late**, for an estimated **₦67,000/month**
> saved after messaging costs.

![savings vs threshold](images/threshold_cost.png)

> ⚠️ **Synthetic data.** There is no real company, customers, or outcomes here.
> The dataset is **simulated** ([`src/datagen.py`](src/datagen.py)) and every
> figure below is an **estimate on simulated data**, not a measured business
> result. The project exists to demonstrate a production ML workflow end to end.

---

## Executive summary

**Proactive SMS on high-risk orders could cut late-delivery complaints by about a third.**

- **Problem:** ~10% of orders arrive late, each generating a complaint that costs
  ~₦2,000 to handle reactively.
- **Finding:** the model flags **30%** of orders as high-risk and catches **66%**
  of the eventual late ones (test ROC-AUC 0.77; average precision 0.29 vs a 0.095
  no-skill baseline — ~3×).
- **Impact:** an estimated **₦67,000/month** saved after SMS and over-messaging
  costs (on the simulated test volume, ~1,600 orders/month).
- **Action:** pilot on Lagos orders for **4 weeks as an A/B test** — proof, not
  assumption.
- **Risk:** performance may drop during promo/peak spikes, so we watch feature
  **drift (PSI)** weekly.

*The recommended next step is an A/B test on purpose: a model's projection is
not proof.*

## Problem
Support only learns an order is late **after** the customer complains. If we can
predict delay risk when the order is placed, we can send a proactive heads-up
SMS and cut complaints — but only if we don't over-message everyone.

## Data
Synthetic orders (~20,000) with a one-year time axis. Features known **at order
time**: distance, promised days, weight, price, category, carrier, a peak-spike
flag, and **leakage-safe seller history** (`seller_prior_orders`,
`seller_prior_late_rate`, computed from each seller's *earlier* orders only).
Target: `late`. See [data/README.md](data/README.md).

## Approach
1. **Leakage-safe features.** Seller history uses only orders placed *before* the
   current one (an expanding mean shifted by one). The target and `order_date`
   are never inputs (enforced by a test).
2. **Time-based split.** Train on the earliest 80% of orders, test on the latest
   20% — the honest setup for a model that will score *future* orders.
3. **One pipeline.** `ColumnTransformer` (median-impute + `add_indicator` + scale
   for numerics; most-frequent impute + `OneHotEncoder(handle_unknown="ignore")`
   for categoricals) → model. No leakage, no train/serve skew.
4. **Model selection.** `RandomizedSearchCV` over **Logistic Regression** and
   **LightGBM**, scored on **average precision** (the right metric for a rare
   positive class). Logistic regression (class-weighted) won on this data.
5. **Cost-based threshold.** The decision threshold is chosen to **minimize naira
   cost**, not to maximize accuracy (see the chart above).

## Results

| Model | Test ROC-AUC | Test avg-precision |
|---|---:|---:|
| No-skill baseline | 0.50 | 0.095 (prevalence) |
| **Logistic Regression (tuned, winner)** | **0.767** | **0.290** |

At the cost-optimal threshold (0.50): **flags 30.1%** of orders, **catches 66.1%**
of late ones, **₦167k saved over the test period (~₦67k/month)**.

## Key decisions
- **Time-based split**, because the model scores future orders — a random split
  would leak future information and overstate performance.
- **Leakage avoided**: seller stats come from prior orders only; target and date
  are excluded from inputs (there is a test that fails if that changes).
- **Average precision, not accuracy**: at ~10% positives, accuracy is uninformative.
- **Cost-based threshold**: a tiny SMS cost vs a ₦2,000 complaint — but an
  **over-messaging cost** on on-time customers stops "text everyone" and creates a
  real optimum. See [src/costs.py](src/costs.py).

## Run it

```bash
pip install -r requirements.txt       # LightGBM needs OpenMP (libgomp1 / brew install libomp)

python -m src.datagen                 # generate synthetic data/orders.csv
python -m src.train                   # time-split, tune, threshold, package + chart
uvicorn src.app:app --reload          # serve; Swagger UI at http://localhost:8000/docs
```

```bash
docker build -t delay-api .
docker run -p 8000:8000 delay-api

curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "distance_km": 420, "promised_days": 2, "weight_kg": 3.1, "price": 22000,
  "is_peak": 1, "seller_prior_orders": 12, "seller_prior_late_rate": 0.33,
  "category": "home", "carrier": "Kwik"}'
# -> {"late_risk": 0.6x, "high_risk": true, "send_sms": true}
```

## Repo structure
```
├── src/
│   ├── datagen.py   # synthetic orders (deterministic, leakage-safe history)
│   ├── features.py  # ColumnTransformer pipeline
│   ├── costs.py     # naira cost model for the SMS decision
│   ├── train.py     # time-split, RandomizedSearchCV, cost threshold, bundle
│   └── app.py       # FastAPI + Pydantic
├── tests/           # schema + leakage checks + quality gate (AUC >= 0.70)
├── data/            # synthetic-data generator + note (orders.csv git-ignored)
├── images/threshold_cost.png
├── Dockerfile
└── .github/workflows/ci.yml
```

## How I'd present it (STAR)
- **S:** Late deliveries caused complaints, and support only found out after the
  customer complained.
- **T:** Predict late orders when the order is placed.
- **A:** Built a feature pipeline where seller history is computed from past
  orders only (no leakage); compared Logistic Regression with LightGBM on a
  **time-based** split; set the decision threshold with a **cost model**.
- **R:** Catches **66%** of late orders at a 30% flag rate, ~**₦67k/month**
  estimated saving on simulated data; deployed as a Dockerized API with CI
  quality gates.

**Follow-ups I can answer:**
- *Why average precision?* Positives are ~10% — accuracy and even ROC-AUC flatter
  a model on imbalanced data; AP focuses on the positive class.
- *Baseline?* No-skill AP = prevalence (0.095); the model triples it.
- *What didn't work?* A **random** split first looked great, then I realized it
  leaked future orders into training; the time-based split dropped the score (and
  is the honest one). A pure cost model with no over-messaging term told me to
  "SMS everyone" — unrealistic — so I added a trust/opt-out cost.
- *How did I avoid leakage?* Seller stats from prior orders only; target and date
  excluded; a test asserts it.
- *What would I do differently?* Calibrate probabilities; add real seasonality and
  monitor concept drift by joining predictions to outcomes.
- *How would I monitor it?* PSI on inputs weekly; log every prediction and join to
  the actual delivery outcome to track precision/recall and concept drift.

## Limitations & next steps
- **Synthetic data** — results demonstrate the *method*, not a real business case.
- **Uncalibrated probabilities** — add `CalibratedClassifierCV` before trusting the
  threshold in production.
- **Feature-drift only** — PSI watches inputs; add concept-drift tracking by
  joining predictions to outcomes, and a retrain-and-promote gate.
- **A/B test before rollout** — the ₦ figure is a projection; the pilot proves it.
