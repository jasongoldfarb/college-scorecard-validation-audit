# Master Plan: College Scorecard AutoML Validation Series (3 Parts)

I'm Jason, a data scientist (Ph.D. in Higher Education). I'm running a public,
3-part LinkedIn series (publishing every other Wednesday) auditing an AutoML-built
screening model on U.S. College Scorecard data. It follows a published prequel
project, my admissions-validation-sandbox repo (a fixed-capacity admissions
simulation with a single-cycle audit and a 50-cycle extension).

## Core Question
Does the "best" AutoML model improve headline performance while flagging some kinds
of institutions less reliably than others?

## Links & Artifacts
- Series repo: https://github.com/jasongoldfarb/college-scorecard-validation-audit
- Part 1 post draft: [post_03_scorecard_project_intro_draft.md](./post_03_scorecard_project_intro_draft.md)
- Part 1 notebook: [scorecard_eda.ipynb](../../notebooks/scorecard_eda.ipynb)
- Figures embedded in the Part 1 post:
  - [Scope and completion-rate comparison](../../figures/part3_scope_eda.png)
  - [Pell denominator comparison](../../figures/part3_pell_denominator_flip.png)
- Additional CCB figure: [public CCB student-population comparison](../../figures/part3_student_population_public_ccb.png)
- Prequel repo: https://github.com/jasongoldfarb/admissions-validation-sandbox
- Data & dictionary: https://collegescorecard.ed.gov/data/

---

## 3-Part Biweekly Release Roadmap (Wednesdays)

### Prequel (Published)
- Focus: Fixed-capacity admissions simulation (admissions-validation-sandbox).
- Key takeaway: Headline accuracy can look best on the exact group experiencing the
  highest wrongful auto-rejection rate; context-aware human review helps, but doesn't
  eliminate the gap.

### Part 1: Before the Model (Target: Wed, Dec 16, 2026)
- Focus: Data dictionary audit before modeling. Scope discovery, Pell denominator
  flip, and "Most Recent" temporal leakage catch.
- Artifacts: post draft, EDA notebook, and the two figures linked above.
- Status: Draft and visuals ready for review. No models trained yet.

### Part 2: Temporal Alignment, Missingness & AutoML Defaults
- Target date: Wed, Dec 30, 2026 (Holiday-adjusted alt: Wed, Jan 6, 2027)
- Branch: part-2-baseline-and-automl
- Focus: Build the leak-free 2019-20 baseline dataset, settle the target cutoff, and
  compare naive AutoML defaults against domain-aware preprocessing.
- Code milestones:
  1. Define the prediction-time institution population using the 2019-20
     `CURROPER`, `MAIN`, `PREDDEG`, `HIGHDEG`, and `CONTROL` fields in
     MERGED2019_20_PP.csv, then join the 2025-26 `C150_4` outcome mapped to the
     Fall 2019 / AY2019-20 cohort. Log join attrition and exclusions.
  2. Keep the 1,903 institutions profiled with 2025-26 scope fields as a
     descriptive comparison set, not as the preselected final modeling cohort.
     Compare 2019-20 and 2025-26 classifications and report status/sector
     changes; do not let post-outcome scope fields determine historical
     eligibility.
  3. Build the 2019-20 baseline mission/sector indicator from historical
     `PREDDEG` and `CONTROL` so public CCBs and private schools stay distinct.
  4. Enforce start-of-enrollment features only (exclude retention, repayment, earnings).
  5. Classify missingness into join gaps, privacy suppression (PS), and structural
     missingness (anchored by ADM_RATE vs. OPENADMP).
  6. Lock the target cutoff (fixed 50% completion floor vs. relative bottom quartile)
     with a brief sensitivity check showing how pooling the 245 lower-median schools
     shifts a relative cutoff.
  7. Run and compare a naive AutoML baseline against a domain-aware pipeline,
     reporting both overall and stratified metrics (PREDDEG=3 vs. PREDDEG=2 public
     vs. PREDDEG=2 private).
  8. Log every AutoML run: tool, version, time budget, seed, search space, metric.
- Primary visual: Naive vs. domain-aware AutoML comparison (overall vs. stratified),
  backed by missingness breakdown in the notebook/repo.

### Part 3: Subgroup Miss-Rate Audit, Calibration & Mitigation Checks
- Target date: Wed, Jan 13, 2027 (Holiday-adjusted alt: Wed, Jan 20, 2027)
- Branch: part-3-audit-and-mitigation
- Focus: Look past the AutoML leaderboard to measure who gets missed, evaluate
  mitigation levers within the offline audit, and close with a reusable validation
  playbook.
- Code milestones:
  1. Audit subgroup miss rate (truly low-completion institutions the model fails to
     flag) across:
     - Pell share (tertiles, degree-seeking 2019-20 baseline measure)
     - Institution type / sector (core four-year vs. public CCBs vs. private
       associate-predominant)
     - Minority-serving status (if cleanly populated in 2019-20 baseline)
  2. Check probability calibration across subgroups and inspect concrete missed cases.
  3. Test threshold tuning, recalibration, and a borderline "I'm not sure"
     manual-review escalation rule as offline validation analyses. Report metric
     changes and trade-offs; do not present them as evidence of real-world
     intervention effects.
  4. Synthesize where AutoML helped, where headline metrics misled, and where domain
     knowledge changed the outcome; tag final repo release (v1.0.0) with a concise
     validation checklist.
- Primary visual: Subgroup miss-rate breakdown before and after selected
  validation levers, showing changes in measured miss rates without implying
  real-world impact.

---

## Settled Methodology & Verified Part 1 Numbers
- Data & timing: College Scorecard institution-level data (2025-26 release, current
  data dictionary). Outcome C150_4 is the 6-year completion rate for the Fall 2019 /
  AY2019-20 cohort. "Most recent" enrollment, Pell, and part-time columns come from
  Fall 2023 through AY2024-25 and must NOT be used as predictors (temporal leakage).
  Predictors come from MERGED2019_20_PP.csv. Keep "2025-26 release" vs. "AY2024-25
  data" terminology consistent across posts.
- Current-release descriptive scope (2025-26 fields; not the final modeling
  population):
  - Core four-year (CURROPER=1, MAIN=1, PREDDEG=3, reported C150_4): 1,658
    institutions, median C150_4 of 55.3%.
  - Associate-predominant bachelor's-granting (CURROPER=1, MAIN=1, PREDDEG=2,
    HIGHDEG>=3, reported C150_4): 245 institutions, median C150_4 of 38.1%
    (136 public bachelor's-granting community colleges; 109 private nonprofit or
    for-profit). Profiled alongside the core group for descriptive comparison;
    not presumed to be part of the final modeling cohort.
- Prediction-time population: Define eligibility from 2019-20 scope fields in
  the historical release. Reconcile those institutions to the 2025-26 outcome
  cohort before treating them as the modeling population; report any scope,
  status, or sector changes rather than silently filtering on current values.
- Verified Part 1 contrasts (136 public CCBs vs. 1,658 core four-year,
  enrollment-weighted):
  - Part-time share: 56% vs. 14%
  - Open-admissions enrollment share: 97% vs. 9%
  - Pell share (all-undergrad measure): 32.6% vs. 36.5%
  - Pell share (degree-seeking measure): 42.9% vs. 38.5%
  - Non-degree-seeking undergrads (UGNONDS): 349,704 across 132 of the 136 public CCBs.
- Features: Start-of-enrollment only; exclude retention, repayment, and earnings.
- Target (resolve in Part 2): Leaning toward a fixed 50% completion floor, with a
  sensitivity check against the relative bottom quartile.
- Audit metric: Miss rate = truly low-completion institutions the model failed to flag.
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