"""
Generate a SYNTHETIC e-commerce orders dataset for delivery-delay prediction.

This is simulated data — no real customers, sellers or outcomes. It exists so
the pipeline, API and cost analysis can be demonstrated end to end. Everything
is deterministic (seed=42), so `load_orders()` regenerates the exact same file.

Lateness is driven by real signals (distance, carrier, seller quality, peak
season, tight promise) plus noise, with a base late-rate near 8%.

Run:  python -m src.datagen
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "orders.csv"

CATEGORIES = ["electronics", "fashion", "home", "beauty", "groceries", "books"]
CARRIERS = ["GIG", "DHL", "Kwik", "RedStar"]
# latent slowness per carrier / category (higher = more late)
CARRIER_SLOW = {"GIG": 0.0, "DHL": -0.4, "Kwik": 0.6, "RedStar": 0.3}
CATEGORY_SLOW = {"electronics": 0.0, "fashion": 0.1, "home": 0.5,
                 "beauty": -0.1, "groceries": 0.7, "books": -0.3}


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def generate_orders(n: int = 20000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # order dates across one year (gives us a real time axis for the split)
    start = np.datetime64("2024-01-01")
    order_date = start + rng.integers(0, 365, n).astype("timedelta64[D]")

    # ~300 sellers, each with a latent quality (negative = reliable)
    n_sellers = 300
    seller_quality = rng.normal(0, 1, n_sellers)
    seller_id = rng.integers(0, n_sellers, n)

    distance_km = rng.gamma(2.0, 120, n).round(1)
    promised_days = rng.integers(2, 8, n)
    weight_kg = rng.gamma(2.0, 1.5, n).round(2)
    price = (rng.gamma(2.0, 8000, n)).round(0)
    category = rng.choice(CATEGORIES, n)
    carrier = rng.choice(CARRIERS, n, p=[0.4, 0.2, 0.25, 0.15])
    # promotional / peak spikes spread across the year (not calendar-bound),
    # so a time-based split is not confounded by seasonality.
    is_peak = rng.binomial(1, 0.15, n)

    # latent lateness logit
    z = (
        -3.1
        + 0.0022 * (distance_km - 240)
        + np.array([CARRIER_SLOW[c] for c in carrier])
        + np.array([CATEGORY_SLOW[c] for c in category])
        + 0.9 * is_peak
        - 0.28 * (promised_days - 4)          # tighter promise -> more late
        + 1.1 * seller_quality[seller_id]
        + 0.00004 * (weight_kg * 10)
        + rng.normal(0, 0.5, n)
    )
    late = rng.binomial(1, _sigmoid(z))

    df = pd.DataFrame({
        "order_date": pd.to_datetime(order_date),
        "seller_id": seller_id,
        "distance_km": distance_km,
        "promised_days": promised_days,
        "weight_kg": weight_kg,
        "price": price,
        "category": category,
        "carrier": carrier,
        "is_peak": is_peak,
        "late": late,
    }).sort_values("order_date").reset_index(drop=True)

    # ---- leakage-safe seller history: each row sees only PRIOR orders -------
    df["seller_prior_orders"] = (
        df.groupby("seller_id").cumcount())
    prior_late_sum = (
        df.groupby("seller_id")["late"].cumsum() - df["late"])
    global_rate = df["late"].mean()
    df["seller_prior_late_rate"] = np.where(
        df["seller_prior_orders"] > 0,
        prior_late_sum / df["seller_prior_orders"].replace(0, np.nan),
        global_rate,
    ).astype(float)
    df["seller_prior_late_rate"] = df["seller_prior_late_rate"].fillna(global_rate)
    return df


def load_orders(path: Path | str | None = None) -> pd.DataFrame:
    path = Path(path or DATA_PATH)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        generate_orders().to_csv(path, index=False)
    return pd.read_csv(path, parse_dates=["order_date"])


if __name__ == "__main__":
    df = generate_orders()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    print(f"wrote {len(df)} orders -> {DATA_PATH}")
    print(f"late rate = {df['late'].mean():.3%}")
