import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scorecard_audit.part2_stage3 import (
    CATEGORICAL_FEATURES,
    MODEL_COLUMNS,
    NUMERIC_FEATURES,
    _bootstrap_intervals,
    _decile_lift,
    _logistic_pipeline,
    _metric_values,
    select_matched_thresholds,
)
import scorecard_audit.part2_stage3 as stage3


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


def test_decile_lift_handles_non_multiple_of_ten_cohorts() -> None:
    positive_indices = {0, 1, 2, 4, 6, 9, 12, 15, 18, 21}
    oof = pd.DataFrame(
        {
            "UNITID": np.arange(1, 24),
            "sector": [
                (
                    "core four-year"
                    if index < 17
                    else "public associate-predominant"
                    if index < 20
                    else "private associate-predominant"
                )
                for index in range(23)
            ],
            "y_true": [int(index in positive_indices) for index in range(23)],
            "p_naive": np.linspace(0.99, 0.01, 23),
            "p_domain": np.linspace(0.99, 0.01, 23),
            "p_logreg": np.linspace(0.99, 0.01, 23),
        }
    )

    lift = _decile_lift(oof)
    overall_naive = lift.loc[
        lift["scope"].eq("overall") & lift["model_key"].eq("p_naive")
    ]
    top_decile = overall_naive.loc[overall_naive["risk_decile"].eq(1)].iloc[0]

    assert overall_naive["risk_decile"].tolist() == list(range(1, 11))
    assert overall_naive["n"].sum() == 23
    assert set(overall_naive["n"]) == {2, 3}
    assert top_decile["n"] == 3
    assert top_decile["positive_n"] == 3
    assert top_decile["positive_rate"] == 1.0
    assert top_decile["cohort_positive_rate"] == 10 / 23
    assert top_decile["lift"] == pytest.approx(23 / 10)


def test_eval_only_cli_uses_frozen_oof_without_training(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output_dir = Path("existing-output")
    frozen_oof = pd.DataFrame({"UNITID": [1]})
    received: dict[str, object] = {}

    def fail_if_training(*args: object, **kwargs: object) -> None:
        raise AssertionError("eval-only must not train models")

    def evaluate(
        oof: pd.DataFrame,
        directory: Path,
        runtime_records: list[dict[str, object]],
    ) -> dict[str, pd.DataFrame]:
        received.update(
            oof=oof,
            directory=directory,
            runtime_records=runtime_records,
        )
        return {
            "stage3_metric_summary.csv": pd.DataFrame(
                {
                    "scope": ["overall"],
                    "operating_point": ["primary_0.50"],
                }
            ),
            "stage3_matched_thresholds.csv": pd.DataFrame(),
            "stage3_fold_runtime.csv": pd.DataFrame(),
        }

    monkeypatch.setattr(
        "sys.argv",
        ["scorecard-stage3", "--eval-only", "--output-dir", str(output_dir)],
    )
    monkeypatch.setattr(stage3.pd, "read_parquet", lambda path: frozen_oof)
    monkeypatch.setattr(stage3, "run_oof_predictions", fail_if_training)
    monkeypatch.setattr(stage3, "evaluate_oof", evaluate)
    monkeypatch.setattr(stage3, "_sha256", lambda path: "frozen-hash")

    stage3.main()

    assert received == {
        "oof": frozen_oof,
        "directory": output_dir,
        "runtime_records": [],
    }
    assert "Unavailable: fold runtimes were not persisted" in capsys.readouterr().out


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
