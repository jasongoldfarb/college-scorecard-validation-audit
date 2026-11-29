# AutoML + College Scorecard: Master Plan (5-Part Series + PSM)

Series working title (placeholder): *Better for Whom?*

Last updated: 2026-11-29. This version replaces the earlier 6-post plan and the earlier `automl-scorecard-project-plan.md`.

**How to use this file across tools:** keep it as the single source of truth. Paste the Context block at the start of a session in any tool. When you finish a session, update Status, Decision log, and Changelog, then carry the file to the next tool.

---

## 1. Context block (paste into any tool)

```
I'm Jason, a data scientist (Ph.D. in Higher Education). I'm running a public,
5-part LinkedIn series that audits an AutoML-built screening model on U.S. College
Scorecard data. It follows a prequel project, my admissions-validation-sandbox repo
(a fixed-capacity admissions simulation with a single-cycle audit and a 50-cycle
simulation).

Core question: does the "best" AutoML model improve headline performance while
flagging some kinds of institutions less reliably than others?

Settled choices:
- Data: College Scorecard institution-level data (use the current data dictionary).
  Outcome C150_4 is the 6-year completion rate for the Fall 2019 / AY2019-20 cohort
  in the 2025-26 release. "Most recent" enrollment, Pell, and part-time columns come
  from Fall 2023 to AY2024-25, so they must NOT be used as predictors (temporal leakage).
  Predictors come from the 2019-20 baseline in the historical release.
- Scope (core four-year): CURROPER=1, MAIN=1, PREDDEG=3, with a reported C150_4.
  Excluded comparison group: same filters, PREDDEG=2 and HIGHDEG>=3 (associate-
  predominant schools that also award bachelor's degrees).
- Working target: low completion (bottom quartile = 1). Final choice between a relative
  bottom quartile and a fixed 50% floor is still open (decide before Part 3).
- Features: start-of-enrollment only; exclude retention, repayment, earnings.
- Audit lenses: Pell share (tertiles), institution type, minority-serving status if available.
- Audit metric: miss rate = truly low-completion institutions the model failed to flag.
- Log every AutoML run: tool, version, time budget, seed, search space, metric.
- Part 5 is a basic propensity score matching (PSM) exploration of whether the audit gap
  survives matching on baseline characteristics.

Style rules for anything written:
- No em dashes. First-person, a little tongue in cheek, one unpolished human sentence per post.
- State assumptions up front. Say "reduces (but doesn't eliminate)" and "flags these
  institutions less reliably," never "is biased."
- Institution-level results say nothing about individual students (ecological fallacy).
- Label simulations and exploratory results as illustrative, not proof.
```

---

## 2. Series structure

Part | Title / theme | Core idea | Depends on

Prequel | Admissions sandbox simulation | Headline accuracy can hide who gets missed | Open items below

1 | Who's in the comparison | Scope filter, the Pell denominator flip, "Most Recent" temporal trap | Draft ready; charts to fix

2 | 2019-20 baseline features and what's missing | Align features before the outcome; missingness is not random | Block 2

3 | The cutoff is an assumption | Quartile vs. fixed floor; who gets flagged | Block 3

4 | AutoML runs and the audit: better for whom? | Headline gains vs. miss rate by slice | Block 4

5 | PSM exploration: does the gap survive matching? | Echo of the thesis lesson, framed as exploration | Block 5

Optional | "What I got wrong" epilogue (not counted) | Candid lessons | After Part 5

Optional | Pipeline revisit interlude (standalone) | Revisit a past talk on reusable cleaning pipelines and the assumptions in it | Block 2

**Dropped:** a separate "packaging" post. The repo is used throughout, so each part links to its own folder and the README works as the series hub.

**Series conventions**

- Closing line: `Part N of a planned 5-part series, "Better for Whom?" Next up: ...`
- Each post stands alone, for readers who join midway.
- Part 1's closing question (quartile vs. fixed floor) seeds Part 3. Save the replies.
- First comment template: prequel or "series so far" links, repo folder for that part, data source and dictionary.
- The first two lines of every post carry the hook; the series tag comes after.

---

## 3. Status snapshot

Item | Status

Thesis post | Published 11/24/2026. Record day-7 metrics around 12/1

Admissions sandbox post (prequel) | Drafted. Must go out before Part 1, which says "earlier this week I shared a simulation"

Part 1 | Draft written; charts and checks pending (below)

Parts 2 to 5 | Not started

**Open items before the prequel goes out**

- [ ] Replace `[Colab link]` in the first comment
- [ ] Confirm the author names and the two research links (INFORMS repo, arXiv paper)
- [ ] Confirm the "accuracy can look fine when most of a group is correctly rejected" explanation matches the data
- [ ] Update `docs/linkedin_post.md` in the repo with the final draft
- [ ] Get Josh's feedback

**Open items before Part 1 goes out**

- [ ] Confirm what you tell new associates (opening line is a guess) and the series name
- [ ] Make a simplified Pell chart (Pell all undergraduates vs. degree-seeking, both groups; optionally part-time and open admissions) as the main image
- [ ] Fix the scope chart (legend overlaps the "16.3%" label; empty gap in the right panel) and use it as the second image
- [ ] Reconcile counts: scope chart shows 1,658 and 245, student-population charts show 1,657 and 244. Fix or footnote
- [ ] Verify "109 private" (245 minus 136) and "roughly one in nine" (nonprofit 5.5% plus for-profit 6.0% enrollment share, which comes from the 244-school version) against the summary CSV
- [ ] Add a sentence that student characteristics are Fall 2023 to 2024-25 while completion is the 2019 cohort
- [ ] Fill in first-comment links (prequel, repo, Scorecard data and dictionary)
- [ ] Keep held charts for later: missingness for Part 2, correlations for Part 2 (relabel as "most recent" columns or rerun on 2019-20)

---

## 4. Decision log

**Settled**

- 5-part series; Part 5 is a basic PSM exploration; no separate packaging post
- Numbering restarts at Part 1; the admissions post is the prequel
- Predictors come from the 2019-20 baseline in the historical release
- Scope: four-year, PREDDEG=3 core group
- Audit lenses: Pell share and institution type
- Repo used throughout: one folder or tag per part, README as hub

**Still open**

- [ ] Target: relative bottom quartile vs. fixed 50% floor (before Part 3; keep quartile as the working assumption)
- [ ] AutoML tool: AutoGluon, FLAML, or H2O (before Block 4)
- [ ] Missing-value handling: indicators vs. imputation (before Block 2). Note that admission rate is missing by design at many open-admission schools, which differs from random gaps
- [ ] Which Pell variable and which loan variable to keep (Pell all vs. degree-seeking correlate 0.93; loan pair 0.95)
- [ ] PSM comparison definition (before Block 5). Recommended: high-Pell (top tertile) vs. the rest, outcome = model miss rate
- [ ] Series name

---

## 5. Work blocks (rough estimates; each ends in a post)

### Block 1: Scope and data dictionary (mostly done; about 1 hour to finish)

- [ ] Finish the Part 1 open items above
- [ ] Save the scope filter, cohort map notes, and denominator finding in `assumptions.md`

### Block 2: 2019-20 baseline features and missingness (about 2 hours)

- [ ] Pull 2019-20 baseline predictors from the historical release
- [ ] Confirm each predictor precedes the C150_4 cohort
- [ ] Build the cleaning pipeline with unit tests for each transformer
- [ ] Profile missingness by group (core vs. comparison, sector, size); decide handling
- [ ] Choose among correlated pairs; relabel or rerun the correlation heatmap on 2019-20 features
- [ ] Hold out a test set before any modeling

**Post:** Part 2

### Block 3: Target and cutoff (about 1.5 hours)

- [ ] Build the quartile target plus alternates (bottom third, fixed 50% floor)
- [ ] Compare who gets flagged under each cutoff (by sector, size, Pell tertile)
- [ ] Settle quartile vs. floor, using Part 1 replies as input

**Post:** Part 3

### Block 4: AutoML runs and the audit (about 4 hours)

- [ ] Fit a transparent baseline (logistic regression)
- [ ] Run one AutoML tool with a fixed budget and seed; log all settings
- [ ] Rerun with a second metric (balanced accuracy or positive-class recall)
- [ ] Report accuracy, AUC, precision, recall for every model
- [ ] Audit by Pell tertile, institution type, minority-serving status: miss rate per slice
- [ ] Test sensitivity to the alternate cutoffs
- [ ] Check feature importance (is the model mostly recovering sector or selectivity?)
- [ ] Check whether missingness correlates with the target and the slices

**Post:** Part 4 (split into two posts only if it runs too long, keeping PSM last)

### Block 5: PSM exploration (about 3 hours)

- [ ] Define the comparison (recommended: high-Pell top tertile vs. the rest) and the outcome (model miss rate)
- [ ] Estimate propensity scores from 2019-20 baseline covariates that precede the comparison; avoid covariates that are consequences of it (part-time and age shares are suspect)
- [ ] Check overlap (common support) first; report it even if it is poor
- [ ] Match with a caliper; report standardized mean differences before and after
- [ ] Repeat with a different caliper as a sensitivity check
- [ ] Frame as exploration: the claim is "the gap shrinks (or doesn't) among similar institutions," not a causal effect

**Post:** Part 5

---

## 6. Posting calendar (target weeks; flexible)

Rule: do not publish a post until the work it describes exists. Swap in a backup if a block slips.

Week of | Post | Notes

11/23 | Thesis post | Published 11/24

11/30 | Prequel: admissions sandbox | After open items are closed

12/7 | Part 1 | After the prequel is live

12/14 | Part 2 | Needs Block 2

12/21 | Light week or optional pipeline interlude | Holiday week; story post, needs no new results

12/28 | Part 3 | Needs Block 3

1/11 | Part 4 | Needs Block 4 (heaviest)

1/25 | Part 5 | Needs Block 5

**Backup posts:** validation checklist for higher ed; propensity matching for a campus program; "What I got wrong."

**Before every post**

- [ ] Verify every number, date, author name, and link
- [ ] Replace all placeholders
- [ ] Remove em dashes; add one unpolished human sentence
- [ ] Hedge what the results show; label exploratory results as such
- [ ] Blank lines between paragraphs, before bullets, and before hashtags
- [ ] Links go in the first comment; do not paste the "First comment" label into the post

---

## 7. Repo structure (suggested; adapt to what exists)

- `README.md`: series hub with the list of parts and links to each post
- `part1_scope/`, `part2_features/`, `part3_cutoff/`, `part4_automl_audit/`, `part5_psm/`
- Shared: `assumptions.md`, `run_log.md`, `audit_results.md`
- A tag or release per part so a reader can reproduce what the post described
- Pinned versions and a Colab notebook for each runnable part

---

## 8. Performance tracking (record at day 7)

Baseline from earlier posts (read at different ages; rough):

Post | Date | Impressions | In/out of network | Members reached | Reactions | Comments | Saves | Followers gained

AI and junior data scientists | 3/14/2026 | 1,211 | 17% / 83% | 815 | 13 | 1 | 3 | 1

Millikin Board of Trustees | 7/2/2026 | 1,228 | 41% / 59% | 630 | 42 | 8 | 0 | 1

Thesis | 11/24/2026 | 989 (day 4) | 20% / 80% | 654 | 6 | 3 | 1 | 0

New posts:

Post | Date | Impressions | In/out | Reached | Reactions | Comments | Saves | Followers | Notes

Prequel |  |  |  |  |  |  |  |  | 

Part 1 |  |  |  |  |  |  |  |  | 

Part 2 |  |  |  |  |  |  |  |  | 

Part 3 |  |  |  |  |  |  |  |  | 

Part 4 |  |  |  |  |  |  |  |  | 

Part 5 |  |  |  |  |  |  |  |  | 

Small numbers are noisy. Look for patterns across several posts. Your own first comment may be counted in the comment total.

---

## 9. Handoff protocol between tools

**Suggested division of work**

- Planning, drafting, reviewing, checking claims: a chat assistant such as Claude
- Running code, AutoML, notebooks: your notebook or IDE environment
- Public record and versioning: the repo
- Performance data: the LinkedIn analytics export

**Start of a session:** paste the Context block, say which block or part you're on, paste only the files that matter.

**End of a session:** update Status and Decision log, add a Changelog line (date, tool, what changed), save artifacts with consistent names (`assumptions.md`, `run_log.md`, `audit_results.md`, `partN_title_draft.md`).

**Verification rule:** any number, field name, or link produced by another tool is unverified until checked against the data dictionary, your run log, or the source.

---

## 10. Risks to watch

- Temporal leakage: any "most recent" column used as a predictor (also in PSM covariates)
- A strong headline model that mostly recovers sector or selectivity
- A result that depends on one cutoff
- AutoML results that depend on the tool, budget, and search space
- PSM with poor overlap, or covariates that are consequences of the comparison
- Presenting PSM or audit results as causal or as claims about individual students
- Posting before the work exists, then walking claims back
- Burnout from the weekly cadence: use backup and short posts

---

## 11. Changelog

- 2026-11-28: Created master plan (6-post lineup, calendar, tracking, handoff).
- 2026-11-29: Restructured to a 5-part series with PSM as Part 5. Numbering restarts at Part 1 with the admissions post as prequel. Dropped the packaging post. Added scope definitions, cohort-alignment rule, Part 1 open items, PSM design notes, and repo structure. Target choice (quartile vs. floor) moved back to open.
