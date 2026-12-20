import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scorecard_audit.part2_stage3 import (
    CATEGORICAL_FEATURES,
    MODEL_COLUMNS,
    NUMERIC_FEATURES,
    _bootstrap_intervals,
    _logistic_pipeline,
    _metric_values,
    select_matched_thresholds,
)


def _small_oof() -> pd.DataFrame:
    rows = []
    unitid = 1
    for sector, counts in (
        ("core four-year", (4, 4)),
        ("public associate-predominant", (4, 4)),
        ("private associate-predominant", (4, 4)),
    ):
        for label, count in enumerate(counts):
            for _ in range(count):
                rows.append(
                    {
                        "UNITID": unitid,
                        "sector": sector,
                        "y_true": label,
                        "p_naive": 0.6 if unitid % 2 else 0.4,
                        "p_domain": 0.6 if unitid % 3 else 0.4,
                        "p_logreg": 0.7 if unitid % 2 else 0.3,
                    }
                )
                unitid += 1
    return pd.DataFrame(rows)


def test_matched_threshold_includes_all_boundary_ties() -> None:
    oof = pd.DataFrame(
        {
            "p_naive": [0.8, 0.7, 0.4, 0.2],
            "p_domain": [0.9, 0.6, 0.6, 0.1],
            "p_logreg": [0.9, 0.8, 0.4, 0.1],
        }
    )

    thresholds, table = select_matched_thresholds(oof)

    domain = table.loc[table["model_key"].eq("p_domain")].iloc[0]
    logreg = table.loc[table["model_key"].eq("p_logreg")].iloc[0]
    assert thresholds["p_domain"] == 0.6
    assert domain["naive_target_flag_count_k"] == 2
    assert domain["realized_flag_count"] == 3
    assert domain["deviation_from_k"] == 1
    assert domain["boundary_tie_count"] == 2
    assert logreg["realized_flag_count"] == 2
    assert logreg["deviation_from_k"] == 0


def test_metric_summary_retains_raw_fpr_and_fnr_counts() -> None:
    metrics = _metric_values(
        np.array([1, 1, 0, 0]),
        np.array([0.9, 0.2, 0.8, 0.1]),
        0.5,
    )

    assert metrics["FNR"] == (0.5, 1, 2)
    assert metrics["FPR"] == (0.5, 1, 2)
    assert metrics["flag_rate"] == (0.5, 2, 4)


def test_logistic_pipeline_matches_locked_fold_local_preprocessing() -> None:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    pipeline = _logistic_pipeline()
    preprocessing = pipeline.named_steps["preprocessing"]
    numeric = preprocessing.transformers[0]
    categorical = preprocessing.transformers[1]
    estimator = pipeline.named_steps["estimator"]

    assert isinstance(pipeline, Pipeline)
    assert numeric[2] == list(NUMERIC_FEATURES)
    assert categorical[2] == list(CATEGORICAL_FEATURES)
    assert numeric[1].named_steps["imputer"].strategy == "median"
    assert isinstance(numeric[1].named_steps["scaler"], StandardScaler)
    assert categorical[1].named_steps["imputer"].strategy == "most_frequent"
    assert isinstance(categorical[1].named_steps["imputer"], SimpleImputer)
    assert categorical[1].named_steps["onehot"].handle_unknown == "ignore"
    assert isinstance(categorical[1].named_steps["onehot"], OneHotEncoder)
    assert isinstance(estimator, LogisticRegression)
    assert estimator.C == 1.0
    assert estimator.max_iter == 1000
    assert estimator.penalty == "l2"
    assert estimator.random_state == 42
    assert estimator.solver == "lbfgs"


def test_bootstrap_is_stratified_and_returns_paired_intervals() -> None:
    oof = _small_oof()
    thresholds = {column: 0.5 for column in MODEL_COLUMNS}

    intervals, differences = _bootstrap_intervals(
        oof, thresholds, seed=42, replicates=20
    )

    assert intervals["bootstrap_replicates"].eq(20).all()
    assert intervals["stratification"].eq("(sector, y_true)").all()
    assert intervals["thresholds_fixed_from_oof"].all()
    assert set(differences["model_key"]) == {"p_domain", "p_logreg"}
    assert differences["same_sampled_unitids_across_models"].all()
    assert np.isfinite(intervals[["ci_lower", "ci_upper"]]).all().all()
