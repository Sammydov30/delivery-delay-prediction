"""
Train, tune, threshold, and package the delivery-delay model.

  1. TIME-BASED split (train on earlier orders, test on later) — no peeking ahead
  2. RandomizedSearchCV over LogisticRegression and LightGBM (average_precision)
  3. score the test set ONCE (AP + ROC-AUC)
  4. pick the cost-optimal threshold, save images/threshold_cost.png
  5. joblib.dump a bundle (model + threshold + versions + metrics)

Run:  python -m src.train
"""
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV

from src.costs import (COMPLAINT_COST, OVER_MESSAGE_COST, SMS_AVERTS, SMS_COST,
                       savings)
from src.datagen import load_orders
from src.features import RAW_COLUMNS, TARGET, build_pipeline

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "model.joblib"
IMG_PATH = ROOT / "images" / "threshold_cost.png"


def time_split(df, frac=0.8):
    df = df.sort_values("order_date").reset_index(drop=True)
    cut = int(len(df) * frac)
    return df.iloc[:cut], df.iloc[cut:]


def main():
    df = load_orders()
    train_df, test_df = time_split(df)
    print(f"time split: train {len(train_df)} (<= {train_df['order_date'].max().date()}), "
          f"test {len(test_df)} (>= {test_df['order_date'].min().date()})")
    Xtr, ytr = train_df[RAW_COLUMNS], train_df[TARGET]
    Xte, yte = test_df[RAW_COLUMNS], test_df[TARGET]
    print(f"late rate: train {ytr.mean():.3%}, test {yte.mean():.3%}")

    # --- tune two model families on average_precision ----------------------
    search = RandomizedSearchCV(
        build_pipeline(LogisticRegression(max_iter=1000)),
        param_distributions=[
            {"model": [LogisticRegression(max_iter=1000, class_weight="balanced")],
             "model__C": loguniform(1e-2, 1e2)},
            {"model": [LGBMClassifier(random_state=42, verbose=-1)],
             "model__n_estimators": randint(200, 600),
             "model__num_leaves": [15, 31, 63],
             "model__learning_rate": [0.03, 0.05, 0.1]},
        ],
        n_iter=15, scoring="average_precision", cv=4, random_state=42, n_jobs=-1)
    search.fit(Xtr, ytr)
    best = search.best_estimator_
    print(f"\nbest model: {best['model'].__class__.__name__}")
    print(f"CV average-precision: {search.best_score_:.4f}")

    # --- score test ONCE ---------------------------------------------------
    proba = best.predict_proba(Xte)[:, 1]
    ap = average_precision_score(yte, proba)
    auc = roc_auc_score(yte, proba)
    print(f"\nTEST  average-precision = {ap:.4f}  ROC-AUC = {auc:.4f}  "
          f"(AP baseline = {yte.mean():.3f})")

    # --- cost-optimal threshold -------------------------------------------
    thresholds = np.linspace(0.05, 0.9, 86)
    save_vals, flag_rates, catch_rates = [], [], []
    for thr in thresholds:
        flagged = proba >= thr
        save_vals.append(savings(yte, flagged))
        flag_rates.append(flagged.mean())
        catch_rates.append(recall_score(yte, flagged.astype(int), zero_division=0))
    best_i = int(np.argmax(save_vals))
    best_thr = float(thresholds[best_i])
    months = (test_df["order_date"].max() - test_df["order_date"].min()).days / 30.0
    monthly = save_vals[best_i] / max(months, 1e-9)
    print(f"\ncost-optimal threshold = {best_thr:.2f}")
    print(f"  flags {flag_rates[best_i]:.1%} of orders, catches "
          f"{catch_rates[best_i]:.1%} of late ones")
    print(f"  savings over test period = ₦{save_vals[best_i]:,.0f} "
          f"(~₦{monthly:,.0f}/month over ~{months:.1f} months)")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, save_vals, lw=2)
    ax.axvline(best_thr, color="red", ls="--",
               label=f"optimal thr={best_thr:.2f}")
    ax.set(xlabel="probability threshold", ylabel="savings over test period (₦)",
           title="Savings vs threshold (cost-based)")
    ax.legend()
    IMG_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(IMG_PATH, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved -> {IMG_PATH}")

    # --- package -----------------------------------------------------------
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({
        "model": best,
        "threshold": best_thr,
        "raw_columns": RAW_COLUMNS,
        "metrics": {"cv_ap": float(search.best_score_), "test_ap": float(ap),
                    "test_auc": float(auc),
                    "flag_rate": float(flag_rates[best_i]),
                    "catch_rate": float(catch_rates[best_i]),
                    "savings_test": float(save_vals[best_i]),
                    "savings_monthly": float(monthly)},
        "cost_assumptions": {"complaint_naira": COMPLAINT_COST,
                             "sms_naira": SMS_COST, "sms_averts": SMS_AVERTS,
                             "over_message_naira": OVER_MESSAGE_COST},
        "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__},
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }, MODEL_PATH)
    print(f"\nsaved bundle -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
