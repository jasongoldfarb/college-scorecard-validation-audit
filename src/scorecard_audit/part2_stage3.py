"""Run the frozen Part 2 cross-validation and Gate 3 evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scorecard_audit.part2_gate2 import (
    DOMAIN_CATEGORICAL_PREDICTORS,
    SECTOR_LABELS,
    build_domain_aware_features,
    build_naive_features,
)

SEED = 42
BOOTSTRAP_REPLICATES = 5000
TIME_LIMIT_SECONDS = 180
AUTOGLUON_PRESETS = "medium_quality"
AUTOGLUON_METRIC = "log_loss"
INCLUDED_MODEL_TYPES = ("GBM", "XGB", "CAT", "RF", "XT")
MODEL_COLUMNS = ("p_naive", "p_domain", "p_logreg")
RUNTIME_COLUMNS = (
    "pipeline",
    "fold",
    "elapsed_seconds",
    "time_limit_seconds",
    "time_limit_reached",
    "trained_model_names",
    "best_model",
)
MODEL_LABELS = {
    "p_naive": "Naive AutoGluon",
    "p_domain": "Domain-Aware AutoGluon",
    "p_logreg": "L2 LogisticRegression",
}
PRIMARY_THRESHOLD = 0.5
NUMERIC_FEATURES = (
    "ADM_RATE",
    "SAT_AVG",
    "ACTCMMID",
    "UGDS",
    "UGNONDS",
    "PPTUG_EF",
    "UG25ABV",
    "PCTPELL",
    "PCTFLOAN",
    "COSTT4_A",
    "TUITIONFEE_IN",
    "TUITIONFEE_OUT",
    "reports_test_scores",
)
CATEGORICAL_FEATURES = DOMAIN_CATEGORICAL_PREDICTORS
METRICS = (
    "FNR",
    "FPR",
    "flag_rate",
    "precision",
    "recall",
    "ROC-AUC",
    "PR-AUC",
    "log_loss",
    "Brier",
)
SCOPE_LABELS = ("overall", *SECTOR_LABELS)


def _package_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError as exc:
        raise RuntimeError(f"Required package is not installed: {package}") from exc


def _positive_probability(predictor: Any, features: pd.DataFrame) -> np.ndarray:
    probabilities = predictor.predict_proba(features, as_multiclass=True)
    if 1 not in probabilities.columns:
        raise ValueError("AutoGluon prediction output does not contain positive class 1")
    return probabilities[1].to_numpy(dtype="float64")


def _logistic_pipeline() -> Any:
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessing = ColumnTransformer(
        [
            ("numeric", numeric, list(NUMERIC_FEATURES)),
            ("categorical", categorical, list(CATEGORICAL_FEATURES)),
        ]
    )
    estimator = LogisticRegression(
        penalty="l2",
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        random_state=SEED,
    )
    return Pipeline([("preprocessing", preprocessing), ("estimator", estimator)])


def _autogluon_hyperparameters() -> dict[str, dict[str, int]]:
    return {
        "GBM": {"seed": SEED},
        "XGB": {"seed": SEED},
        "CAT": {"random_seed": SEED},
        "RF": {"random_state": SEED},
        "XT": {"random_state": SEED},
    }


def _validate_inputs(modeling_table: pd.DataFrame, folds: pd.DataFrame) -> None:
    required_table = {
        "UNITID",
        "C150_4",
        "y_true",
        "sector",
        "PCTPELL",
    }
    if not required_table.issubset(modeling_table.columns):
        raise ValueError(
            f"Modeling table is missing columns: {sorted(required_table - set(modeling_table.columns))}"
        )
    if folds.columns.tolist() != ["UNITID", "fold"]:
        raise ValueError("folds.csv must contain exactly UNITID and fold columns")
    if len(modeling_table) != 1856 or modeling_table["UNITID"].nunique() != 1856:
        raise ValueError("Stage 3 requires the frozen 1,856-row unique-UNITID cohort")
    if modeling_table["UNITID"].duplicated().any() or folds["UNITID"].duplicated().any():
        raise ValueError("UNITID values must be unique in the modeling table and folds")
    if set(modeling_table["UNITID"]) != set(folds["UNITID"]):
        raise ValueError("folds.csv UNITIDs must exactly match the modeling table")
    if set(folds["fold"].unique()) != {1, 2, 3, 4, 5}:
        raise ValueError("folds.csv must contain assignments for folds 1 through 5")


def run_oof_predictions(
    modeling_table: pd.DataFrame,
    folds: pd.DataFrame,
    output_dir: Path,
    model_dir: Path,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Train each pipeline on its four training folds and save nameless OOF scores."""
    from autogluon.tabular import TabularPredictor
    from sklearn.pipeline import Pipeline

    _validate_inputs(modeling_table, folds)
    random.seed(SEED)
    np.random.seed(SEED)

    fold_by_unitid = folds.set_index("UNITID")["fold"]
    assigned_folds = modeling_table["UNITID"].map(fold_by_unitid).to_numpy()
    naive_features = build_naive_features(modeling_table)
    domain_features = build_domain_aware_features(modeling_table)
    oof = modeling_table.loc[
        :, ["UNITID", "y_true", "C150_4", "sector", "PCTPELL"]
    ].copy()
    oof["fold"] = assigned_folds.astype("int8")
    for column in MODEL_COLUMNS:
        oof[column] = np.nan

    runtime_records: list[dict[str, Any]] = []
    for fold_number in range(1, 6):
        validation_mask = assigned_folds == fold_number
        training_mask = ~validation_mask
        y_train = modeling_table.loc[training_mask, "y_true"].astype("int8")
        y_validation = modeling_table.loc[validation_mask, "y_true"].astype("int8")
        if y_train.nunique() != 2 or y_validation.nunique() != 2:
            raise ValueError(f"Fold {fold_number} does not contain both outcome classes")

        for model_key, feature_view in (
            ("naive", naive_features),
            ("domain", domain_features),
        ):
            train_data = feature_view.loc[training_mask].copy()
            train_data["y_true"] = y_train.to_numpy()
            validation_features = feature_view.loc[validation_mask]
            predictor_path = model_dir / model_key / f"fold_{fold_number}"
            if predictor_path.exists() and any(predictor_path.iterdir()):
                raise FileExistsError(
                    f"AutoGluon output already exists: {predictor_path}; "
                    "select a fresh --model-dir for a new run"
                )
            predictor = TabularPredictor(
                label="y_true",
                problem_type="binary",
                eval_metric=AUTOGLUON_METRIC,
                path=str(predictor_path),
                positive_class=1,
                verbosity=2,
            )
            started = time.monotonic()
            predictor.fit(
                train_data=train_data,
                presets=AUTOGLUON_PRESETS,
                time_limit=TIME_LIMIT_SECONDS,
                num_gpus=0,
                included_model_types=list(INCLUDED_MODEL_TYPES),
                hyperparameters=_autogluon_hyperparameters(),
            )
            elapsed = time.monotonic() - started
            trained_model_names = predictor.model_names()
            missing_families = [
                family
                for family in INCLUDED_MODEL_TYPES
                if not any(
                    family_name.lower() in trained_name.lower()
                    for trained_name in trained_model_names
                    for family_name in {
                        "GBM": ("lightgbm", "gbm"),
                        "XGB": ("xgboost", "xgb"),
                        "CAT": ("catboost", "cat"),
                        "RF": ("randomforest", "rf"),
                        "XT": ("extratrees", "xt"),
                    }[family]
                )
            ]
            if missing_families:
                raise RuntimeError(
                    f"{model_key} fold {fold_number} did not train requested "
                    f"model families: {missing_families}"
                )
            probabilities = _positive_probability(predictor, validation_features)
            oof.loc[validation_mask, f"p_{model_key}"] = probabilities
            runtime_records.append(
                {
                    "pipeline": model_key,
                    "fold": fold_number,
                    "elapsed_seconds": elapsed,
                    "time_limit_seconds": TIME_LIMIT_SECONDS,
                    "time_limit_reached": elapsed >= TIME_LIMIT_SECONDS,
                    "trained_model_names": trained_model_names,
                    "best_model": predictor.model_best,
                }
            )

        logistic_features = domain_features
        logistic = _logistic_pipeline()
        if not isinstance(logistic, Pipeline):
            raise TypeError("The LogisticRegression preprocessing must be a Pipeline")
        logistic.fit(
            logistic_features.loc[training_mask],
            y_train,
        )
        logistic_probabilities = logistic.predict_proba(
            logistic_features.loc[validation_mask]
        )[:, 1]
        oof.loc[validation_mask, "p_logreg"] = logistic_probabilities
        runtime_records.append(
            {
                "pipeline": "logreg",
                "fold": fold_number,
                "elapsed_seconds": None,
                "time_limit_seconds": None,
                "time_limit_reached": False,
                "trained_model_names": ["L2 LogisticRegression"],
                "best_model": "L2 LogisticRegression",
            }
        )

    if oof.loc[:, list(MODEL_COLUMNS)].isna().any().any():
        raise ValueError("OOF predictions contain unfilled scores")
    if not np.isfinite(oof.loc[:, list(MODEL_COLUMNS)].to_numpy()).all():
        raise ValueError("OOF predictions contain non-finite scores")
    if not oof.loc[:, list(MODEL_COLUMNS)].apply(
        lambda column: column.between(0, 1).all()
    ).all():
        raise ValueError("OOF probabilities must be between 0 and 1")
    if len(oof) != 1856 or oof["UNITID"].nunique() != 1856:
        raise ValueError("OOF output must contain exactly 1,856 unique UNITIDs")

    output_dir.mkdir(parents=True, exist_ok=True)
    oof_path = output_dir / "oof_predictions.parquet"
    oof.to_parquet(oof_path, index=False)
    return oof, runtime_records


def select_matched_thresholds(oof: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    """Select kth-largest comparison thresholds, including all boundary ties."""
    for model_key in MODEL_COLUMNS:
        scores = oof[model_key].to_numpy(dtype="float64")
        if not np.isfinite(scores).all():
            raise ValueError(f"OOF predictions contain non-finite scores in {model_key}")
    naive_scores = oof["p_naive"].to_numpy(dtype="float64")
    target_count = int((naive_scores >= PRIMARY_THRESHOLD).sum())
    if target_count < 1:
        raise ValueError("Naive AutoGluon produced no primary-threshold flags")
    thresholds = {"p_naive": PRIMARY_THRESHOLD}
    rows = []
    for model_key in MODEL_COLUMNS:
        scores = oof[model_key].to_numpy(dtype="float64")
        if model_key == "p_naive":
            threshold = PRIMARY_THRESHOLD
        else:
            threshold = float(np.partition(scores, len(scores) - target_count)[len(scores) - target_count])
        realized_count = int((scores >= threshold).sum())
        at_threshold_count = int((scores == threshold).sum())
        tie_count = at_threshold_count if at_threshold_count > 1 else 0
        thresholds[model_key] = threshold
        rows.append(
            {
                "model": MODEL_LABELS[model_key],
                "model_key": model_key,
                "naive_target_flag_count_k": target_count,
                "threshold": threshold,
                "realized_flag_count": realized_count,
                "deviation_from_k": realized_count - target_count,
                "boundary_tie_count": tie_count,
                "operating_point": "matched_flag_rate",
            }
        )
    return thresholds, pd.DataFrame(rows)


def _metric_values(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, tuple[float, int | None, int | None]]:
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

    labels = np.asarray(y_true, dtype="int8")
    scores = np.asarray(probabilities, dtype="float64")
    predicted = scores >= threshold
    positive = labels == 1
    negative = ~positive
    tp = int(np.sum(predicted & positive))
    fn = int(np.sum(~predicted & positive))
    fp = int(np.sum(predicted & negative))
    tn = int(np.sum(~predicted & negative))
    n = len(labels)
    clipped = np.clip(scores, 1e-15, 1 - 1e-15)
    return {
        "FNR": (fn / (fn + tp), fn, fn + tp),
        "FPR": (fp / (fp + tn), fp, fp + tn),
        "flag_rate": (float(predicted.mean()), int(predicted.sum()), n),
        "precision": (tp / (tp + fp) if tp + fp else 0.0, tp, tp + fp),
        "recall": (tp / (tp + fn), tp, tp + fn),
        "ROC-AUC": (float(roc_auc_score(labels, scores)), None, None),
        "PR-AUC": (float(average_precision_score(labels, scores)), None, None),
        "log_loss": (
            float(log_loss(labels, clipped, labels=[0, 1])),
            None,
            None,
        ),
        "Brier": (float(np.mean((scores - labels) ** 2)), None, None),
    }


def _scope_indices(oof: pd.DataFrame) -> dict[str, np.ndarray]:
    scopes = {"overall": np.arange(len(oof))}
    for sector in SECTOR_LABELS:
        scopes[sector] = np.flatnonzero(oof["sector"].astype("string").eq(sector).to_numpy())
    return scopes


def _thresholds_by_operating_point(
    matched_thresholds: dict[str, float],
) -> dict[str, dict[str, float]]:
    return {
        "primary_0.50": {key: PRIMARY_THRESHOLD for key in MODEL_COLUMNS},
        "matched_flag_rate": matched_thresholds,
    }


def _make_summary(oof: pd.DataFrame, thresholds: dict[str, float]) -> pd.DataFrame:
    rows = []
    scopes = _scope_indices(oof)
    for operating_point, model_thresholds in _thresholds_by_operating_point(
        thresholds
    ).items():
        for scope, indices in scopes.items():
            y_true = oof.iloc[indices]["y_true"].to_numpy(dtype="int8")
            for model_key in MODEL_COLUMNS:
                scores = oof.iloc[indices][model_key].to_numpy(dtype="float64")
                values = _metric_values(
                    y_true, scores, model_thresholds[model_key]
                )
                for metric, (value, numerator, denominator) in values.items():
                    rows.append(
                        {
                            "model": MODEL_LABELS[model_key],
                            "model_key": model_key,
                            "operating_point": operating_point,
                            "scope": scope,
                            "metric": metric,
                            "value": value,
                            "numerator": numerator,
                            "denominator": denominator,
                            "threshold": model_thresholds[model_key],
                        }
                    )
    return pd.DataFrame(rows)


def _bootstrap_intervals(
    oof: pd.DataFrame,
    thresholds: dict[str, float],
    seed: int = SEED,
    replicates: int = BOOTSTRAP_REPLICATES,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if replicates < 2:
        raise ValueError("At least two bootstrap replicates are required")
    rng = np.random.default_rng(seed)
    strata: dict[tuple[str, int], np.ndarray] = {}
    sector_values = oof["sector"].astype("string").to_numpy()
    labels = oof["y_true"].to_numpy(dtype="int8")
    for sector in SECTOR_LABELS:
        for label in (0, 1):
            indices = np.flatnonzero((sector_values == sector) & (labels == label))
            if indices.size == 0:
                raise ValueError(f"Cannot bootstrap empty stratum {(sector, label)}")
            strata[(sector, label)] = indices

    scopes = _scope_indices(oof)
    op_thresholds = _thresholds_by_operating_point(thresholds)
    draws: dict[tuple[str, str, str, str], list[float]] = {}
    paired_draws: dict[tuple[str, str, str, str], list[float]] = {}

    for _ in range(replicates):
        sampled = np.concatenate(
            [
                rng.choice(indices, size=len(indices), replace=True)
                for indices in strata.values()
            ]
        )
        sampled_scope_indices = {
            "overall": sampled,
            **{
                sector: sampled[
                    oof.iloc[sampled]["sector"].astype("string").to_numpy() == sector
                ]
                for sector in SECTOR_LABELS
            },
        }
        for operating_point, point_thresholds in op_thresholds.items():
            for scope, indices in sampled_scope_indices.items():
                y_true = oof.iloc[indices]["y_true"].to_numpy(dtype="int8")
                current: dict[str, dict[str, float]] = {}
                for model_key in MODEL_COLUMNS:
                    scores = oof.iloc[indices][model_key].to_numpy(dtype="float64")
                    values = _metric_values(
                        y_true, scores, point_thresholds[model_key]
                    )
                    current[model_key] = {
                        metric: result[0] for metric, result in values.items()
                    }
                    for metric, value in current[model_key].items():
                        draws.setdefault(
                            (model_key, operating_point, scope, metric), []
                        ).append(value)
                for comparison in ("p_domain", "p_logreg"):
                    for metric in METRICS:
                        difference = (
                            current[comparison][metric] - current["p_naive"][metric]
                        )
                        paired_draws.setdefault(
                            (comparison, operating_point, scope, metric), []
                        ).append(difference)

    interval_rows = []
    for (model_key, operating_point, scope, metric), values in draws.items():
        interval_rows.append(
            {
                "model": MODEL_LABELS[model_key],
                "model_key": model_key,
                "operating_point": operating_point,
                "scope": scope,
                "metric": metric,
                "ci_lower": float(np.quantile(values, 0.025)),
                "ci_upper": float(np.quantile(values, 0.975)),
                "bootstrap_replicates": replicates,
                "stratification": "(sector, y_true)",
                "thresholds_fixed_from_oof": True,
            }
        )
    difference_rows = []
    for (model_key, operating_point, scope, metric), values in paired_draws.items():
        difference_rows.append(
            {
                "comparison": f"{MODEL_LABELS[model_key]} minus {MODEL_LABELS['p_naive']}",
                "model_key": model_key,
                "reference_model": MODEL_LABELS["p_naive"],
                "operating_point": operating_point,
                "scope": scope,
                "metric": metric,
                "ci_lower": float(np.quantile(values, 0.025)),
                "ci_upper": float(np.quantile(values, 0.975)),
                "bootstrap_replicates": replicates,
                "stratification": "(sector, y_true)",
                "same_sampled_unitids_across_models": True,
                "thresholds_fixed_from_oof": True,
            }
        )
    return pd.DataFrame(interval_rows), pd.DataFrame(difference_rows)


def _calibration_table(oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scope, indices in _scope_indices(oof).items():
        group = oof.iloc[indices]
        for model_key in MODEL_COLUMNS:
            scores = group[model_key].to_numpy(dtype="float64")
            labels = group["y_true"].to_numpy(dtype="int8")
            bins = np.minimum((scores * 10).astype("int64"), 9)
            for bin_number in np.unique(bins):
                mask = bins == bin_number
                rows.append(
                    {
                        "scope": scope,
                        "model": MODEL_LABELS[model_key],
                        "model_key": model_key,
                        "probability_bin": int(bin_number + 1),
                        "bin_lower": float(bin_number / 10),
                        "bin_upper": float((bin_number + 1) / 10),
                        "n": int(mask.sum()),
                        "mean_predicted_probability": float(scores[mask].mean()),
                        "observed_positive_rate": float(labels[mask].mean()),
                    }
                )
    return pd.DataFrame(rows)


def _decile_lift(oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scope, indices in _scope_indices(oof).items():
        group = oof.iloc[indices].copy()
        base_rate = float(group["y_true"].mean())
        for model_key in MODEL_COLUMNS:
            ordered = group.sort_values(
                [model_key, "UNITID"],
                ascending=[False, True],
                kind="stable",
            ).reset_index(drop=True)
            ordered["risk_decile"] = (
                np.arange(len(ordered), dtype="int64") * 10 // len(ordered) + 1
            ).clip(max=10)
            for decile, decile_group in ordered.groupby("risk_decile", sort=True):
                positive_rate = float(decile_group["y_true"].mean())
                rows.append(
                    {
                        "scope": scope,
                        "model": MODEL_LABELS[model_key],
                        "model_key": model_key,
                        "risk_decile": int(decile),
                        "rank_order": "1=highest predicted low-completion risk",
                        "n": len(decile_group),
                        "positive_n": int(decile_group["y_true"].sum()),
                        "positive_rate": positive_rate,
                        "cohort_positive_rate": base_rate,
                        "lift": positive_rate / base_rate,
                    }
                )
    return pd.DataFrame(rows)


def _rank_sensitivity(oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    fractions = (("top_risk_quartile", 0.25), ("top_risk_third", 1 / 3),
                 ("bottom_risk_quartile", 0.25), ("bottom_risk_third", 1 / 3))
    for scope, indices in _scope_indices(oof).items():
        group = oof.iloc[indices].sort_values("UNITID", kind="stable").reset_index(drop=True)
        n = len(group)
        total_positives = int(group["y_true"].sum())
        for model_key in MODEL_COLUMNS:
            ordered = group.sort_values(
                [model_key, "UNITID"],
                ascending=[False, True],
                kind="stable",
            ).reset_index(drop=True)
            for label, fraction in fractions:
                count = int(np.ceil(n * fraction))
                selected = ordered.iloc[:count] if label.startswith("top") else ordered.iloc[n - count:]
                positive_n = int(selected["y_true"].sum())
                rows.append(
                    {
                        "scope": scope,
                        "model": MODEL_LABELS[model_key],
                        "model_key": model_key,
                        "rank_segment": label,
                        "target_fraction": fraction,
                        "selected_n": len(selected),
                        "positive_n": positive_n,
                        "positive_rate": float(selected["y_true"].mean()),
                        "captured_positive_fraction": (
                            positive_n / total_positives
                            if label.startswith("top") and total_positives > 0
                            else None
                        ),
                        "tie_handling": "stable UNITID ordering for rank summaries",
                    }
                )
    return pd.DataFrame(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate_oof(
    oof: pd.DataFrame,
    output_dir: Path,
    runtime_records: list[dict[str, Any]],
) -> dict[str, pd.DataFrame]:
    """Evaluate frozen OOF predictions and write aggregate Gate 3 tables."""
    required = {
        "UNITID",
        "y_true",
        "C150_4",
        "fold",
        "sector",
        "PCTPELL",
        *MODEL_COLUMNS,
    }
    if not required.issubset(oof.columns):
        raise ValueError(f"OOF table is missing columns: {sorted(required - set(oof.columns))}")
    if len(oof) != 1856 or oof["UNITID"].nunique() != 1856:
        raise ValueError("Frozen OOF table must contain exactly 1,856 unique UNITIDs")
    output_dir.mkdir(parents=True, exist_ok=True)
    oof_path = output_dir / "oof_predictions.parquet"
    if not oof_path.exists():
        raise FileNotFoundError(
            "Freeze oof_predictions.parquet before running Gate 3 evaluation"
        )
    frozen_oof = pd.read_parquet(oof_path)
    if not frozen_oof["UNITID"].equals(oof["UNITID"]):
        raise ValueError("In-memory OOF rows do not match the frozen parquet ordering")
    if not np.array_equal(
        frozen_oof.loc[:, list(MODEL_COLUMNS)].to_numpy(),
        oof.loc[:, list(MODEL_COLUMNS)].to_numpy(),
    ):
        raise ValueError("In-memory OOF probabilities differ from frozen parquet")
    oof = frozen_oof
    oof_sha256 = _sha256(oof_path)

    matched_thresholds, thresholds_table = select_matched_thresholds(oof)
    summary = _make_summary(oof, matched_thresholds)
    bootstrap_intervals, paired_differences = _bootstrap_intervals(
        oof, matched_thresholds
    )
    calibration = _calibration_table(oof)
    lift = _decile_lift(oof)
    rank_sensitivity = _rank_sensitivity(oof)

    tables = {
        "stage3_metric_summary.csv": summary,
        "stage3_matched_thresholds.csv": thresholds_table,
        "stage3_bootstrap_intervals.csv": bootstrap_intervals,
        "stage3_paired_differences.csv": paired_differences,
        "stage3_calibration.csv": calibration,
        "stage3_decile_lift.csv": lift,
        "stage3_rank_sensitivity.csv": rank_sensitivity,
        "stage3_fold_runtime.csv": pd.DataFrame(
            runtime_records,
            columns=RUNTIME_COLUMNS,
        ),
    }
    for filename, table in tables.items():
        table.to_csv(output_dir / filename, index=False)

    metadata = {
        "metadata_written_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "autogluon_tabular_version": _package_version("autogluon.tabular"),
        "scikit_learn_version": _package_version("scikit-learn"),
        "python_version": __import__("platform").python_version(),
        "row_count": len(oof),
        "unique_unitid_count": int(oof["UNITID"].nunique()),
        "oof_predictions_sha256": oof_sha256,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_stratification": ["sector", "y_true"],
        "autogluon": {
            "presets": AUTOGLUON_PRESETS,
            "eval_metric": AUTOGLUON_METRIC,
            "num_gpus": 0,
            "time_limit_seconds_per_fit": TIME_LIMIT_SECONDS,
            "included_model_types": list(INCLUDED_MODEL_TYPES),
            "excluded_model_types_argument_supplied": False,
            "family_seed_parameters": _autogluon_hyperparameters(),
        },
        "logistic_regression": {
            "numeric_features": list(NUMERIC_FEATURES),
            "categorical_features": list(CATEGORICAL_FEATURES),
            "numeric_preprocessing": "median imputation then StandardScaler",
            "categorical_preprocessing": (
                "most_frequent imputation then OneHotEncoder(handle_unknown='ignore')"
            ),
            "estimator": {
                "penalty": "l2",
                "C": 1.0,
                "solver": "lbfgs",
                "max_iter": 1000,
                "random_state": SEED,
            },
        },
        "oof_thresholds": {
            row["model_key"]: float(row["threshold"])
            for row in thresholds_table.to_dict(orient="records")
        },
        "runtime_records": runtime_records,
        "fold_runtime_note": (
            "Fold runtimes were not persisted during the original training run; "
            "stage3_fold_runtime.csv is header-only and time-limit status is unknown."
            if not runtime_records
            else None
        ),
        "time_limit_hit_any_fold": (
            any(
                row["time_limit_reached"]
                for row in runtime_records
                if row["pipeline"] in {"naive", "domain"}
            )
            if any(row["pipeline"] in {"naive", "domain"} for row in runtime_records)
            else None
        ),
    }
    (output_dir / "stage3_run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--modeling-table",
        type=Path,
        default=Path("data/processed/part2_modeling_table.parquet"),
    )
    parser.add_argument(
        "--folds",
        type=Path,
        default=Path("data/processed/folds.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("AutogluonModels/part2_stage3"),
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Evaluate existing frozen OOF predictions without fitting models.",
    )
    args = parser.parse_args()

    if args.eval_only:
        oof = pd.read_parquet(args.output_dir / "oof_predictions.parquet")
        runtimes = []
    else:
        modeling_table = pd.read_parquet(args.modeling_table)
        folds = pd.read_csv(args.folds)
        oof, runtimes = run_oof_predictions(
            modeling_table,
            folds,
            args.output_dir,
            args.model_dir,
        )
    tables = evaluate_oof(oof, args.output_dir, runtimes)

    summary = tables["stage3_metric_summary.csv"]
    print("Frozen OOF predictions: 1,856 rows; institution names are not included.")
    print(f"OOF SHA-256: {_sha256(args.output_dir / 'oof_predictions.parquet')}")
    print("\nGate 3 metrics (aggregate only):")
    print(
        summary.loc[
            summary["scope"].eq("overall")
            & summary["operating_point"].eq("primary_0.50")
        ].to_string(index=False)
    )
    print("\nMatched-rate thresholds:")
    print(tables["stage3_matched_thresholds.csv"].to_string(index=False))
    print("\nRuntime and time-cap status:")
    runtime_table = tables["stage3_fold_runtime.csv"]
    if runtime_table.empty:
        print(
            "Unavailable: fold runtimes were not persisted during the original "
            "training run."
        )
    else:
        print(runtime_table.to_string(index=False))
    print(f"\nAggregate evaluation tables written to {args.output_dir}")


if __name__ == "__main__":
    main()
