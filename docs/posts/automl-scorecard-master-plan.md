# Master Plan: College Scorecard AutoML Validation Series (3 Parts)

I'm Jason, a data scientist (Ph.D. in Higher Education). I'm running a public,
3-part LinkedIn series (Mon, Dec 28 through Wed, Dec 30, 2026) auditing an AutoML-built
screening model on U.S. College Scorecard data. It follows a published prequel
project, my admissions-validation-sandbox repo (a fixed-capacity admissions
simulation with a single-cycle audit and a 50-cycle extension).

## Core Question
Does the "best" AutoML model improve headline performance while flagging some kinds
of institutions less reliably than others?

## Narrative Arc
**Part 1: Setup → Part 2: Full Quantitative Audit → Part 3: The "So What?"**

Part 2 contains the complete model-performance audit. Part 3 interprets the frozen
results through distributional slices and anonymized institutional archetypes
(keeping individual schools unnamed); it does not split off more performance metrics
or retrain models.

## Links & Artifacts
- Series repo: https://github.com/jasongoldfarb/college-scorecard-validation-audit
- Part 1 post (final): [post_01_scorecard_project_intro_final.md](./post_01_scorecard_project_intro_final.md)
- Part 1 notebook: [scorecard_eda.ipynb](../../notebooks/scorecard_eda.ipynb)
- Part 1 carousel PDF:
  - [Two-slide carousel](./post_01_scorecard_project_intro_carousel.pdf)
- Supporting figures:
  - [Scope and completion-rate comparison](../../figures/part3_scope_eda.png)
  - [Pell denominator comparison](../../figures/part3_pell_denominator_flip.png)
- Additional CCB figure: [public CCB student-population comparison](../../figures/part3_student_population_public_ccb.png)
- Prequel repo: https://github.com/jasongoldfarb/admissions-validation-sandbox
- Data & dictionary: https://collegescorecard.ed.gov/data/

---

## 3-Part Release Roadmap (Mon, Dec 28 to Wed, Dec 30, 2026)

### Prequel (Published)
- Focus: Fixed-capacity admissions simulation (admissions-validation-sandbox).
- Key takeaway: Headline accuracy can look best on the exact group experiencing the
  highest wrongful auto-rejection rate; context-aware human review helps, but doesn't
  eliminate the gap.

### Part 1: Setup (Target: Mon, Dec 28, 2026)
- Focus: Data dictionary audit before modeling. Scope discovery, Pell denominator
  flip, and "Most Recent" temporal leakage catch.
- Artifacts: post draft, EDA notebook, and the figures linked above.
- Status: Final post copy and two-slide PDF are polished and ready to upload.
  Part 1 remains descriptive; no models have been trained.

### Part 2: Full Quantitative Audit (Naive vs. Domain-Aware AutoML)
- Target date: Tue, Dec 29, 2026
- Branch: `part-2-baseline-and-automl` (current working branch; keep this name).
- Public post: State the fixed 50% completion cutoff (`C150_4 < 0.50`) up front
  and lead with the clearest performance finding across sectors. Use a tight
  3–4-slide carousel covering sector miss rates with 95% intervals, paired
  false-positive-rate / flag-rate tradeoffs with raw counts for small cells,
  calibration, and decile lift. Keep field timing, missingness taxonomy, cutoff
  sensitivity, and the logistic-regression baseline in the repo.
- Repo focus: Complete the leak-free 2019-20 baseline and the full quantitative
  AutoML audit before interpreting individual errors.
- Stage 2: Feature Table & Environment
  - Gate 2 is signed off; the feature table, descriptive metadata, and folds are
    frozen on `part-2-baseline-and-automl`.
  - Build only from historically verified, start-of-enrollment predictors.
    Record exact raw missing tokens before coercion, save the locked feature
    table and five-fold assignments, and smoke-test the CPU AutoGluon environment.
  - Candidate timing/missingness review is in
    [part2_feature_candidate_timing_missingness.csv](../../data/processed/part2_feature_candidate_timing_missingness.csv);
    raw token totals are in
    [part2_raw_missing_token_summary.csv](../../data/processed/part2_raw_missing_token_summary.csv).
    The approved/frozen exact columns and pipeline differences are specified in
    [part2_feature_allowlist_proposal.csv](../../data/processed/part2_feature_allowlist_proposal.csv);
    the frozen 1,856-row modeling table is
    [part2_modeling_table.parquet](../../data/processed/part2_modeling_table.parquet).
    Gate 2 is frozen; rebuild and validate its artifacts with
    `uv run --extra model scorecard-gate2`.
  - The modeling table preserves raw `ADM_RATE` for Naive; Domain-Aware fills
    only missing rates where `OPENADMP == 1` (312 rows) in its separate feature
    builder. It explicitly types `OPENADMP`, `DISTANCEONLY`, `HIGHDEG`,
    `CONTROL`, and `sector` as categoricals. Predictor missingness is recorded
    in [part2_predictor_missingness.csv](../../data/processed/part2_predictor_missingness.csv);
    this includes 267 missing `UGNONDS` values and 5 missing `PCTPELL` values.
  - Five-fold assignments are saved in
    [folds.csv](../../data/processed/folds.csv), stratified by `(sector, y_true)`
    with seed 42. Every `(sector, y_true)` cell appears in every fold, and the
    public associate-predominant `y_true=0` cell has exactly two schools per fold.
  - The separate [descriptive metadata table](../../data/processed/part2_descriptive_metadata.csv)
    is keyed by `UNITID` and contains 2025-26 `TRANS_4` and all 16 historical
    `UGDS_*` race/ethnicity and gender share fields. Institution names
    (`INSTNM`) are validated internally during Gate 2 and intentionally omitted
    from the committed table. None of these metadata fields are model predictors.
  - Locked Stage 3 threshold, tie, bootstrap, fold, and model settings are in
    [part2_evaluation.json](../../configs/part2_evaluation.json). The smoke fit
    confirmed AutoGluon 1.6.4 and scikit-learn 1.7.2; exact run versions are also
    recorded in the Stage 3 run metadata.
  - Gate 1/2 breadcrumbs: keep the 26 unlabeled private associate-predominant
    schools split into 15 unmatched `UNITID`s and 11 matched `C150_4=NA` rows;
    document the 136-to-106 public CCB frame bridge; pull 2025-26 `TRANS_4`
    only as descriptive metadata, never as a predictor or label. It is stored
    with the historical demographic shares in the separate
    [descriptive metadata table](../../data/processed/part2_descriptive_metadata.csv),
    not in either model's predictor columns.
  - Raw token check: `PS` is the observed suppression marker; literal
    `PrivacySuppressed`, `NULL`, and blank cells were absent in the historical
    2019-20 scope. The 82 reviewed admission, enrollment, Pell/loan, tuition,
    and demographic candidates contained only `NA` markers. Add suppression
    indicators only if the final allowlist contains a field with `PS`.
  - Gate 2 feature checks: `PREDDEG` is only 2 or 3, so the three-tier sector
    captures that distinction. Keep `CONTROL` and `HIGHDEG` explicitly
    categorical in Domain-Aware alongside `sector`; they preserve ownership
    differences within sectors and degree level. `ICLEVEL` is constant 1 in
    all 1,856 labeled rows and is excluded. `UGNONDS` is missing for 267/1,856
    (14.4%); keep it, while noting that 41/86 private associate-predominant
    rows are missing it.
  - Use the verified historical `PCTPELL` (AY2018-19, all-undergraduate) in both
    pipelines; do not label it degree-seeking Pell. Historical `PCTPELL_DCS`
    has no 2019-20 cohort-map timing and is `NA` for all 2,068 historical-scope
    schools, so it is excluded from baseline predictors.
- Stage 3: Frozen OOF Model Audit (Gate 3)
  - Use the exact Naive 17-feature and Domain-Aware 18-feature views from Gate 2.
    Fit Naive AutoGluon and Domain-Aware AutoGluon on each of the five saved
    folds with `presets="medium_quality"`, `eval_metric="log_loss"`, CPU-only,
    `time_limit=180` seconds per fold per pipeline, and
    `included_model_types=["GBM", "XGB", "CAT", "RF", "XT"]`. No
    `excluded_model_types` argument is supplied. Record elapsed time and
    time-limit status for every fold.
  - Seed Python and NumPy with 42. For AutoGluon 1.6.4, pass `seed=42` to GBM
    and XGB, `random_seed=42` to CatBoost, and `random_state=42` to RF and XT.
    The corrected CPU smoke fit trained all five requested families.
  - Fit the L2 LogisticRegression glass-box baseline on the Domain-Aware
    feature view. Keep median-imputation/scaling and most-frequent-imputation/
    one-hot encoding inside a fold-local `ColumnTransformer` and `Pipeline`.
    Use `C=1.0`, `solver="lbfgs"`, `max_iter=1000`, and `random_state=42`.
  - Use `B=5,000` paired bootstrap draws stratified by `(sector, y_true)`;
    sample the same `UNITID`s across models and hold OOF-derived thresholds
    fixed in every draw. Report percentile 95% CIs for metrics and paired
    model-minus-Naive differences.
  - Primary threshold is `p >= 0.50` for every model. For matched flag rate,
    let `k` be Naive AutoGluon's OOF count at `p >= 0.50`; select each comparison
    model's kth-largest OOF score and flag every score `>= t`. Include boundary
    ties, with no arbitrary tie-break; report `t`, realized count, deviation
    from `k`, and boundary tie count (`0` when the threshold score is unique;
    otherwise the count of scores tied at `t`).
  - Save and hash `oof_predictions.parquet` before generating aggregate metrics.
    The OOF table has no institution names. Gate 3 aggregate evaluation is
    complete: overall/sector performance, raw FPR/FNR counts, thresholds,
    bootstrap intervals, calibration, decile lift, and predicted-risk
    quartile/third triage (`stage3_rank_sensitivity.csv`) are
    recorded in `data/processed/stage3_*.csv`. The public associate-predominant
    FPR cell is 10/10; its percentile-bootstrap interval collapses to [1, 1].
    The LogisticRegression FNR cell is 0/96 and its interval collapses to [0, 0].
    Always show raw counts and denominators alongside these boundary-cell CIs.
    `stage3_fold_runtime.csv` is empty because fold runtimes were not persisted
    during the original training run; time-limit status is unknown. A
    post-wall sanity check confirmed zero join or coding bugs; public posts,
    charts, and write-ups keep individual institutions unnamed.
  - Reproduce with `uv run --extra model scorecard-stage3`; AutoGluon model
    directories are under the ignored `AutogluonModels/` path. Re-run the
    aggregate evaluation without fitting models with
    `uv run --extra model scorecard-stage3 --eval-only`.
  - Checkpoint (2026-12-19): the corrected CPU smoke fit trained all five
    requested AutoGluon families (AutoGluon 1.6.4; scikit-learn 1.7.2). The
    Stage 3 configuration and runner are committed as `cf4d834`. All five
    folds completed and `oof_predictions.parquet` is frozen with 1,856 unique
    UNITIDs and finite probabilities from all three pipelines
    (SHA-256 `68a175dafe779f69609ad9074f613043a91be8c9739746dd776d782cc7597f5b`).
    Gate 3 aggregate evaluation is complete from the frozen predictions, and
    a post-wall sanity check verified zero join or coding bugs (individual
    institutions remain unnamed in all public posts and artifacts).
- Modeling and audit milestones:
  1. (Gate 1 complete) Verify field timing in `MERGED2019_20_PP.csv`. `CURROPER`
     is unmapped and missing in all 6,694 historical rows; its current value is a
     PEPS snapshot from Aug 27, 2026, so it is not a historical eligibility filter.
     `MAIN` and `CONTROL` map to AcadYr 2019-20; `PREDDEG` and `HIGHDEG` map to
     AY2018-19.
  2. (Gate 1 approved) Define the prediction-time population as `MAIN == 1` and
     either `PREDDEG == 3` or `PREDDEG == 2` with `HIGHDEG >= 3`, splitting
     associate-predominant institutions by historical `CONTROL`. This yields
     2,068 institutions: 1,848 core four-year, 108 public associate-predominant,
     and 112 private associate-predominant.
  3. Join by `UNITID` to 2025-26 `C150_4`, which maps to the Fall 2019 /
     AY2019-20 cohort. There are 1,856 reported outcomes, 111 unmatched
     `UNITID`s, and 101 matched rows with `C150_4=NA`. For private
     associate-predominant schools, explicitly split the 26 unlabeled cases into
     15 unmatched IDs and 11 matched `C150_4=NA` rows in
     [part2_private_associate_unlabeled_reconciliation.csv](../../data/processed/part2_private_associate_unlabeled_reconciliation.csv).
  4. Retain the 1,903 schools selected with current-release fields as a descriptive
     comparator only. The public associate-predominant count is 136 in that frame
     versus 106 labeled institutions in the historical frame; these are not nested
     populations. The bridge in
     [part2_public_associate_136_to_106_bridge.csv](../../data/processed/part2_public_associate_136_to_106_bridge.csv)
     shows the sector shifts and entrants.
  5. Build historical mission/sector from `PREDDEG` and `CONTROL`; use
     `HIGHDEG` to distinguish associate-predominant schools that awarded
     bachelor's degrees. Do not use current-release mission or operating status
     to define the historical modeling cohort.
  6. Enforce start-of-enrollment features only (exclude retention, repayment, earnings).
  7. Classify missingness into join gaps, privacy suppression (PS), and structural
     missingness (anchored by ADM_RATE vs. OPENADMP).
  8. Lock the target at a fixed 50% completion floor before model comparisons.
     State this cutoff up front in the post; keep the relative bottom-quartile
     comparison as a repo-only sensitivity check.
  9. Run and compare a naive AutoML baseline against a domain-aware pipeline,
     reporting overall and stratified metrics (PREDDEG=3 vs. PREDDEG=2 public
     vs. PREDDEG=2 private). Compute paired institution-level bootstrap intervals
     by resampling within each `(sector, y_true)` stratum, preserving each cell's
     sample size and using the same sampled `UNITID`s for every model in a draw.
     The primary operating point flags at OOF probability `p >= 0.50` for every
     model. For the matched-flag-rate sensitivity, let `k` be Naive AutoGluon's
     OOF flag count at `p >= 0.50`; set Domain-Aware AutoGluon and LogisticRegression
     thresholds to their respective kth-largest OOF probabilities. Flag all
     scores `>= t`, include all boundary ties, and log `t`, realized count,
     deviation from `k`, and tie count without using outcome labels or arbitrary
     tie-breaks. Hold the OOF-derived thresholds (`0.50`, `t_domain`, `t_logreg`)
     fixed inside every paired-bootstrap draw.
     Report raw error counts as well as rates: `FNR = FN / (FN + TP)` and
     `FPR = FP / (FP + TN)`, including the denominator for every sector. The
     public associate-predominant `y_true=0` cell has only 10 institutions, so
     its FPR intervals must be described as imprecise even though five-fold
     stratification is feasible.
  10. Log every AutoML run: tool, version, time budget, seed, search space, metric.
     Use `presets="medium_quality"`, `eval_metric="log_loss"`, CPU-only, and
     `included_model_types=["GBM", "XGB", "CAT", "RF", "XT"]` in both pipelines.
     The smoke fit did not supply `excluded_model_types`.
      The FastAI neural family failed the CPU smoke test on an internal
      `fasttransform`/`fastcore` API mismatch, so neural families are excluded
      from the locked stack rather than silently skipped.
- One-Way Wall: Freeze `oof_predictions.parquet` before inspecting individual
  missed institutions.

### Part 3: The "So What?" (Transfer Portal Blind Spot, Error Slices & Archetypes)
- Target date: Wed, Dec 30, 2026
- Status: Aggregate tables (`post3_*.csv`), walkthrough notebook
  (`notebooks/part3_error_slices_and_archetypes.ipynb`), final post copy
  (`post_03_error_slices_and_archetypes_final.md`), and two-slide carousel
  (`post_03_error_slices_and_archetypes_carousel.pdf`) complete.
- Public post: Synthesize what the audit teaches data scientists and higher-ed
  leaders. Do not retrain; read from the frozen Part 2 OOF table and clearly
  labeled descriptive metadata (no institution names).
- Core narrative:
  1. The "Transfer Portal" blind spot: adding descriptive `TRANS_4` to
     `C150_4` as an **upper-bound sensitivity check** flips 52 public
     associate-predominant colleges above 50% (9.4% to 58.5%) and highlights
     67 high-transfer core four-year misses (56.3% of Domain-Aware core FNs).
  2. Distributional error slices and recurring group profiles (no schools
     named): AY2018-19 Pell quartile FPR gradient (4.6% Q1 to 72.0% Q4) and
     open-admissions gap (80.3% vs. 15.6%).
  3. Governance questions for reviewing risk lists: what does the label ignore,
     and which groups absorb the false positives?
- Pull `TRANS_4` from the 2025-26 release strictly as descriptive metadata in
  [part2_descriptive_metadata.csv](../../data/processed/part2_descriptive_metadata.csv),
  alongside historical student composition shares. Do not use it as a model
  feature or label. The historical `PCTPELL_DCS` field is unavailable; do not
  describe it as a 2019-20 degree-seeking Pell measure unless a time-aligned
  source is independently verified.
- The dictionary maps 2025-26 `TRANS_4` to the Fall 2019 / AY2019-20 cohort;
  it is reported for all 1,856 labeled institutions. Its cohort alignment does
  not change its descriptive-only role.
- Format: matching two-slide portrait PDF carousel
  (`docs/posts/post_03_error_slices_and_archetypes_carousel.pdf`) plus
  read-only walkthrough notebook
  (`notebooks/part3_error_slices_and_archetypes.ipynb`).

---

## Settled Methodology & Verified Part 1 Numbers
- Data & timing: College Scorecard institution-level data (2025-26 release, current
  data dictionary). Outcome C150_4 is the 6-year completion rate for the Fall 2019 /
  AY2019-20 cohort. "Most recent" enrollment, Pell, and part-time columns come from
  Fall 2023 through AY2024-25 and must NOT be used as predictors (temporal leakage).
  Predictors come from MERGED2019_20_PP.csv. Keep "2025-26 release" vs. "AY2024-25
  data" terminology consistent across posts.
- Current-release descriptive scope (2025-26 fields; not yet the modeling
  population):
  - Core four-year (CURROPER=1, MAIN=1, PREDDEG=3, reported C150_4): 1,658
    institutions, median C150_4 of 55.3%.
  - Associate-predominant bachelor's-granting (CURROPER=1, MAIN=1, PREDDEG=2,
    HIGHDEG>=3, reported C150_4): 245 institutions, median C150_4 of 38.1%
    (136 public bachelor's-granting community colleges; 109 private nonprofit or
    for-profit). These groups are descriptive comparators; their current-release
    scope fields do not by themselves define the historical modeling cohort.
- Prediction-time population (Gate 1 approved): 2,068 historically eligible
  institutions; 1,856 have a reported 2025-26 `C150_4` outcome, with 111
  unmatched `UNITID`s and 101 matched outcomes marked `NA`. The 2×3
  outcome-by-sector counts are validated in `part2_gate2.py`
  (`OUTCOME_SECTOR_COUNTS`), and the linked reconciliation bridges
  (`part2_private_associate_unlabeled_reconciliation.csv` and
  `part2_public_associate_136_to_106_bridge.csv`) are in `data/processed/`.
  The current-release 1,903-school frame is descriptive only.
- Verified Part 1 contrasts (136 public CCBs vs. 1,658 core four-year,
  enrollment-weighted):
  - Part-time share: 56% vs. 14%
  - Open-admissions enrollment share: 97% vs. 9%
  - Pell share (all-undergrad measure): 32.6% vs. 36.5%
  - Pell share (degree-seeking measure): 42.9% vs. 38.5%
  - Non-degree-seeking undergrads (UGNONDS): 349,704 across 132 of the 136 public CCBs.
- Features: Start-of-enrollment only; exclude retention, repayment, and earnings.
- Pell timing: Use historical `PCTPELL` (all-undergraduate, AY2018-19) in both
  model pipelines and label it accurately. `PCTPELL_DCS` and `PCTFLOAN_DCS`
  have no historical cohort-map entry and are `NA` for all 2,068 historical-
  scope rows; exclude them from baseline features.
- Target: Fixed 50% completion floor, locked before model comparisons and stated
  up front in the Part 2 post. Keep the relative bottom-quartile comparison as a
  repo-only sensitivity check.
- Audit metric: Miss rate = truly low-completion institutions the model failed to flag.
  Also report false-positive rate = institutions not below the cutoff that the
  model wrongly flags, especially in the Part 3 sector and Pell comparisons.
- AutoML logging: Log every run with tool, version, time budget, seed, search space,
  and metric.

## Style & Guardrail Rules
- No em dashes.
- First-person, dry/tongue-in-cheek humor where natural, one unpolished human
  sentence per post.
- Use human-readable labels in LinkedIn prose (e.g., "enrollment-weighted" instead
  of undefined acronyms like UGDS), while keeping exact column names in the repo.
- Vary transition signposts across consecutive posts (avoid repeating the exact
  "A few things stood out" / "Honestly," pattern back-to-back).
- State assumptions up front. Say "reduces (but doesn't eliminate)" and "flags these
  institutions less reliably," never "is biased."
- Institution-level results say nothing about individual students (ecological fallacy).
- Label simulations and exploratory audit results as illustrative, not proof.