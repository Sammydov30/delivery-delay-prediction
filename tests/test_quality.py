"""Quality gate + schema test on a time-based split."""
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from src.datagen import load_orders
from src.features import RAW_COLUMNS, TARGET, build_pipeline
from src.train import time_split

AUC_GATE = 0.70


def test_auc_above_gate():
    train_df, test_df = time_split(load_orders())
    model = build_pipeline(LGBMClassifier(n_estimators=300, random_state=42,
                                          verbose=-1))
    model.fit(train_df[RAW_COLUMNS], train_df[TARGET])
    proba = model.predict_proba(test_df[RAW_COLUMNS])[:, 1]
    auc = roc_auc_score(test_df[TARGET], proba)
    ap = average_precision_score(test_df[TARGET], proba)
    assert auc >= AUC_GATE, f"test ROC-AUC {auc:.3f} below gate {AUC_GATE}"
    # AP must beat the no-skill baseline (positive prevalence) by a clear margin
    assert ap > 2 * test_df[TARGET].mean()


def test_no_leakage_columns():
    """Schema test: the target and future-looking columns are not model inputs."""
    assert TARGET not in RAW_COLUMNS
    assert "order_date" not in RAW_COLUMNS
