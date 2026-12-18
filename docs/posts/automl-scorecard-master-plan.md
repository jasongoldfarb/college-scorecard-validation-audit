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
- Part 1 post draft: [post_01_scorecard_project_intro_draft.md](./post_01_scorecard_project_intro_draft.md)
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

### Part 1: Before the Model (Target: Wed, Dec 23, 2026)
- Focus: Data dictionary audit before modeling. Scope discovery, Pell denominator
  flip, and "Most Recent" temporal leakage catch.
- Artifacts: post draft, EDA notebook, and the figures linked above.
- Status: Draft and figures are prepared for Josh's review. No models trained yet.

### Part 2: Naive vs. Domain-Aware AutoML (Miss Rates by Sector)
- Target date: Wed, Jan 6, 2027
- Branch: part-2-baseline-and-automl
- Public post: Lead with one finding, comparing naive vs. domain-aware miss rates
  by sector. State the fixed 50% completion cutoff up front, before presenting
  results. Keep detailed field-timing checks, population reconciliation, and the
  missingness taxonomy in the repo rather than as separate post storylines.
- Repo focus: Build the leak-free 2019-20 baseline dataset and compare naive
  AutoML defaults against domain-aware preprocessing.
- Code milestones:
  1. Verify the historical definitions and timing of `CURROPER`, `MAIN`, `PREDDEG`,
     `HIGHDEG`, and `CONTROL` in MERGED2019_20_PP.csv. In particular, determine
     whether `CURROPER` describes 2019-20 status or a later status. Do not treat
     field presence in the historical file as proof that its value is
     time-aligned.
  2. Define the prediction-time institution population using only fields verified
     to describe the intended 2019-20 prediction point. If the historical file
     cannot establish that population, document the limitation and decide whether
     the project should instead be framed as a retrospective audit of currently
     observable institutions.
  3. Join the verified historical population to the 2025-26 `C150_4` outcome,
     which maps to the Fall 2019 / AY2019-20 cohort. Log unmatched institutions
     and unreported outcomes separately, with counts and reasons.
  4. Retain the 1,903 institutions selected using 2025-26 scope fields as a
     descriptive comparison frame, not as the assumed historical modeling
     population. Compare its membership and classifications with the
     prediction-time frame; report status and sector changes.
  5. Build the baseline mission/sector indicator from historically verified
     `PREDDEG` and `CONTROL` values so public CCBs and private schools stay distinct.
  6. Enforce start-of-enrollment features only (exclude retention, repayment, earnings).
  7. Classify missingness into join gaps, privacy suppression (PS), and structural
     missingness (anchored by ADM_RATE vs. OPENADMP).
  8. Lock the target at a fixed 50% completion floor before model comparisons.
     State this cutoff up front in the post; keep the relative bottom-quartile
     comparison as a repo-only sensitivity check.
  9. Run and compare a naive AutoML baseline against a domain-aware pipeline,
     reporting overall and stratified metrics (PREDDEG=3 vs. PREDDEG=2 public
     vs. PREDDEG=2 private). For subgroup rates and paired model differences,
     report evaluated sample counts and 95% institution-level bootstrap intervals.
     Pay particular attention to the small private associate-predominant subgroup;
     its actual historical-cohort and evaluation counts may differ from the
     current-release descriptive count of 109.
  10. Log every AutoML run: tool, version, time budget, seed, search space, metric.
- Primary visual: Naive vs. domain-aware miss rate by sector, with sample counts
  and bootstrap intervals. Keep the missingness taxonomy and supporting timing
  checks in the repo.

### Part 3: Visual Model Validation Deep Dive (Lift, Calibration & Subgroup Errors)
- Target date: Wed, Jan 20, 2027
- Branch: part-3-visual-validation
- Format: Visual-first walkthrough (5-slide LinkedIn PDF carousel, one clean
  diagnostic chart per slide with a concise takeaway header).
- Focus: Look past the AutoML leaderboard using classic validation visuals to see
  where the model ranks well, where predictions drift from reality, and which
  institutions are missed or wrongly flagged.
- Diagnostic charts:
  1. Decile lift / gains chart: evaluate aggregate rank-ordering power across risk
     deciles (give AutoML credit where it genuinely separates schools).
  2. Calibration: plot predicted probability of low completion against the
     observed low-completion rate, overall and by sector and Pell tertile, to
     identify groups where predicted risks differ from observed event rates.
     Show continuous completion-rate comparisons separately only if a regression
     model is also fit.
  3. Sector error rates: show both miss rate (the share of truly low-completion
     institutions the model fails to flag) and false-positive rate (the share of
     other institutions it wrongly flags) for:
     - Core four-year
     - Public CCBs
     - Private associate-predominant institutions
  4. Pell error rates: show both miss rate and false-positive rate across:
     - Pell share (tertiles, degree-seeking 2019-20 baseline measure)
  5. One missed-school example: inspect a concrete false negative and compare its
     baseline feature profile with flagged low-completion institutions. Treat it
     as an illustration, not a representative case.
- Show subgroup denominators and 95% bootstrap intervals for error rates so small
  groups do not read as precise estimates. Do not include minority-serving status
  in the carousel unless its 2019-20 field passes a documented quality check; do
  not add a slide for it.
- Put the series wrap-up in the post text, not the carousel: synthesize where
  AutoML helped, where headline leaderboards misled, and where domain knowledge
  changed the answer; tag final release (v1.0.0).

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
- Prediction-time population: To be established in Part 2 after checking the
  historical timing of scope fields. Use only verified 2019-20 eligibility
  information, reconcile the cohort with the historical outcome, and document
  any limitation if the files cannot establish the intended prediction-time
  population.
- Verified Part 1 contrasts (136 public CCBs vs. 1,658 core four-year,
  enrollment-weighted):
  - Part-time share: 56% vs. 14%
  - Open-admissions enrollment share: 97% vs. 9%
  - Pell share (all-undergrad measure): 32.6% vs. 36.5%
  - Pell share (degree-seeking measure): 42.9% vs. 38.5%
  - Non-degree-seeking undergrads (UGNONDS): 349,704 across 132 of the 136 public CCBs.
- Features: Start-of-enrollment only; exclude retention, repayment, and earnings.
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