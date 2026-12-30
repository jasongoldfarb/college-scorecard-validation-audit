# College Scorecard Validation Audit

A reproducible audit of U.S. College Scorecard institution scope, Carnegie
Basic classification coverage, missing-value markers, and student-population
context. Raw source files remain local in `data/raw/` and are not committed.

## Inputs

Download the November 2, 2026 release from the U.S. Department of Education's
[College Scorecard](https://collegescorecard.ed.gov/), [Data Home](https://collegescorecard.ed.gov/data/),
and [Data Documentation](https://collegescorecard.ed.gov/data/data-documentation/).
Place these files in `data/raw/`:

- `College_Scorecard_Raw_Data_11022026.zip`
- `CollegeScorecardDataDictionary.xlsx`
- `InstitutionDataDocumentation.pdf`

The dictionary's "Most Recent Institution Cohort Map" maps fields to these
annual files in the archive:

- `MERGED2025_26_PP.csv` for operating status, predominant and highest degree,
  completion outcomes, financial-aid measures, and institution flags.
- `MERGED2024_25_PP.csv` for undergraduate enrollment, the full `UGDS_*`
  student-composition partition, part-time share, admissions rate, and related
  measures.
- `MERGED2023_24_PP.csv` for Carnegie Basic classification (`CCBASIC`) and the
  age-25-and-over share (`UG25ABV`).

The mapped measures do not all describe the same academic year. Source release
and cohort provenance are retained in the EDA outputs.

## Environment

Python 3.10 is supported. With [uv](https://docs.astral.sh/uv/), create and
install the local environment:

```bash
uv venv --python 3.10 --managed-python .venv
uv pip install --python .venv/bin/python -e '.[test,eda,model]'
source .venv/bin/activate
```

## Run

Run the test suite and the reproducible scope audit from the repository root:

```bash
python -m pytest
scorecard-audit \
  --archive data/raw/College_Scorecard_Raw_Data_11022026.zip \
  --dictionary data/raw/CollegeScorecardDataDictionary.xlsx \
  --output-dir data/processed
```

The CLI writes:

- `data/processed/scorecard_scope_waterfall.csv`
- `data/processed/scorecard_ccbasic_profile.csv`
- `data/processed/scorecard_privacy_suppressed_missingness.csv`

Missingness is counted separately for blank (`""`), `NA`, `NULL`, `PS`, and
`PrivacySuppressed` values. Values are stripped of surrounding whitespace
before marker matching.

The pipeline and the Part 1 EDA use different scopes. `pipeline.py` includes
currently operating institutions with `PREDDEG` in `{1, 2, 3}` and positive
`UGDS`; it does not apply a `MAIN == 1` filter. The Part 1 EDA uses operating
main campuses (`MAIN == 1`) with `PREDDEG == 3` and reported `C150_4`.

## Part 1 EDA notebook

Run `notebooks/scorecard_eda.ipynb` with the `.venv` kernel to follow the
section-by-section analysis and interpretation. The notebook calls the shared
workflow in
[`src/scorecard_audit/eda/report.py`](src/scorecard_audit/eda/report.py), the
data helpers in [`src/scorecard_audit/eda/data.py`](src/scorecard_audit/eda/data.py),
and the plotting helpers in [`src/scorecard_audit/eda/plots.py`](src/scorecard_audit/eda/plots.py).
To generate the same tables and figures without opening Jupyter, run
`scorecard-eda` from the repository root:

```bash
scorecard-eda \
  --archive data/raw/College_Scorecard_Raw_Data_11022026.zip \
  --dictionary data/raw/CollegeScorecardDataDictionary.xlsx \
  --output-dir data/processed \
  --figures-dir figures
```

The command accepts `--archive`, `--dictionary`, `--output-dir`, and
`--figures-dir`; defaults point to the project input and output locations.

The notebook profiles `PCTPELL_DCS`, `PCTFLOAN_DCS`, the full `UGDS_*`
partition, `UGNONDS`, `D150_4`, `OPENADMP`, and `DISTANCEONLY`, alongside
enrollment, age, part-time, admissions, and other aid measures. It reports the
all-sector associate-predominant, bachelor's-or-higher comparison group
separately by control type. Among institutions with reported `C150_4`, that
group includes 136 public bachelor's-granting community colleges, 69 private
nonprofit institutions, and 40 private for-profit institutions, for 245 total.
Private institutions are labeled by control type and are not called community
colleges.

The student-population figures are
`figures/part3_student_population.png` (all-sector comparison) and
`figures/part3_student_population_public_ccb.png` (public community colleges).
Gate 1 is approved: the historical prediction-time scope contains 2,068
institutions, and 1,856 have a reported 2025-26 `C150_4` outcome for the
Fall 2019 / AY2019-20 cohort. The reconciliation separates 111 unmatched
`UNITID`s from 101 matched rows with `C150_4=NA`; the 1,903-school current
release frame remains a descriptive comparator only. Gate 2's historically
timed feature table and cross-validation folds are frozen; Gate 3 aggregate
evaluation is complete.

The historical cohort map verifies `PCTPELL` as AY2018-19, but does not map
`PCTPELL_DCS` or `PCTFLOAN_DCS`; both are `NA` for all 2,068 historical-scope
rows. Those degree-seeking measures are not eligible baseline features unless
an independent, time-aligned AY2018-19 source is verified.
The current Part 2 proposal therefore uses the verified all-undergraduate
`PCTPELL` measure in both model pipelines. Race/ethnicity shares and 2025-26
`TRANS_4` are kept in a separate descriptive metadata table, not in the
proposed predictors. The exact feature proposal and Naive/Domain-Aware diff are
available in
[`data/processed/part2_feature_allowlist_proposal.csv`](data/processed/part2_feature_allowlist_proposal.csv);
the model table and CV folds are frozen following Gate 2 approval.

## Part 2 modeling pipeline

Rebuild the frozen Gate 2 artifacts and run the five-fold AutoML fit with
`scorecard-gate2` and `scorecard-stage3`:

```bash
uv run --extra model scorecard-gate2
uv run --extra model scorecard-stage3
```

The locked evaluation settings are in
[`configs/part2_evaluation.json`](configs/part2_evaluation.json). Regenerate
Gate 3 aggregate tables from the frozen
[`oof_predictions.parquet`](data/processed/oof_predictions.parquet) without
retraining by running `scorecard-stage3 --eval-only` (metadata logging still
requires `autogluon.tabular` from the `model` extra). Its SHA-256 is
`68a175dafe779f69609ad9074f613043a91be8c9739746dd776d782cc7597f5b`.
The locked AutoGluon 1.6.4 stack includes `GBM`, `XGB`, `CAT`, `RF`, and `XT`;
FastAI is excluded after its CPU smoke fit failed on an internal
`fasttransform`/`fastcore` API mismatch. Fold runtimes were not persisted during
the original training run, so `stage3_fold_runtime.csv` is empty and time-limit
status is unknown. `stage3_matched_thresholds.csv` logs the matched-flag-rate
thresholds, realized flag counts, deviations from the Naive `p >= 0.50` count,
and boundary tie counts. `stage3_rank_sensitivity.csv` reports top- and
bottom-predicted-risk quartiles and thirds across the overall cohort and all
three sector scopes against the fixed `C150_4 < 0.50` outcome (with
`captured_positive_fraction` populated for top-risk segments and omitted for
bottom-risk segments).
Gate 3 reports aggregate findings only; a post-wall sanity check confirmed no
join or coding bugs, and Part 3 uses distributional slices and anonymized
institutional archetypes rather than named schools.

## Part 3 error slices & carousels

Generate the Part 3 aggregate tables (`post3_transfer_context.csv`,
`post3_error_slices.csv`, `post3_model_disagreement.csv`, and
`post3_archetypes.csv`) from the frozen Part 2 outputs without retraining:

```bash
scorecard-part3
```

Regenerate the two-slide LinkedIn carousel PDFs for Posts 2 and 3 from the
frozen aggregate CSVs with `python -m scorecard_audit.part2_carousel` and
`python -m scorecard_audit.part3_carousel`.

## Walkthrough notebooks (aggregate-only, no institution names)

- Part 1 (EDA & data dictionary): [`notebooks/scorecard_eda.ipynb`](notebooks/scorecard_eda.ipynb)
- Part 2 (Gate 3 AutoML audit): [`notebooks/part2_automl_audit.ipynb`](notebooks/part2_automl_audit.ipynb)
- Part 3 (Transfer-out, error slices & archetypes): [`notebooks/part3_error_slices_and_archetypes.ipynb`](notebooks/part3_error_slices_and_archetypes.ipynb)

## Post series

- Part 1 (EDA & data dictionary audit): [LinkedIn post](https://lnkd.in/p/gPkhScnf)
- Part 2 (AutoML benchmark & paired bootstrap): [LinkedIn post](https://lnkd.in/p/g7ndDh6D)
- Part 3 (Transfer-out sensitivity & error slices): [LinkedIn post](https://lnkd.in/p/gEupt4zK)

## License

The code in this repository is licensed under the MIT License; see [LICENSE](LICENSE) for details. External datasets, including U.S. Department of Education College Scorecard data and documentation, remain subject to their original provider terms.
