In college sports, the transfer portal is just part of the game. In federal six-year graduation rates, a student who transfers out earns the starting school zero credit and counts as a dropout.

In Part 2, all three models flagged 10 out of 10 public community colleges that cleared the 50% cutoff. Once I looked at transfer-out rates alongside graduation, the picture changed fast.

1. The "Transfer Portal" Blind Spot (Slide 1)
Federal transfer-out rates don't track whether students graduate at their next school, so graduation plus transfer-out is an upper-bound sensitivity check, not a full completion rate. Still, once you stop counting transfers the same as dropouts:

- Public associate-predominant colleges (106 schools): the share reaching at least 50% jumps from 9.4% to 58.5%, and the sector median rises from 35.0% to 53.9%. Beyond the 10 schools already above 50% (all flagged), 52 more (49.1%) move above 50% once transfers count, yet 51 to 52 of them (98.1% to 100%) were still flagged (all three sector shifts on Slide 1). Only 44 schools (41.5%) stay below 50%.
- High-transfer core four-year misses (67 schools): 56.3% of Domain-Aware AutoGluon's core four-year misses have 20%+ transfer-out rates (median 43.7% completion, 32.7% transfer-out), and all 67 clear 50% combined (median 77.3%).

One IPEDS reporting note: exact 0.0% transfer-out in 32.3% of core four-year and 40.7% of private associate-predominant schools (vs. 2.8% of public associate-predominant schools) reflects reporting rules, not true zero transfers.

2. Who Else Absorbs the False Positives? (Slide 2)
Across the full 1,856-school cohort (not just public associate-predominant colleges), false positives concentrate sharply under Domain-Aware AutoGluon at the 0.50 cutoff:

- AY2018-19 Pell share: from Q1 (<= 25.7%) to Q4 (>= 47.7%), the false-positive rate jumps over 15x, from 4.6% (18/392) to 72.0% (90/125).
- Admissions policy: open-admissions colleges (312 schools) face an 80.3% false-positive rate (57/71) vs. 15.6% (157/1,009) for selective and other schools (1,544).
- Core four-year false positives (175 schools): schools above 50% (median 55.4%) that still get flagged tend to be smaller (1,025 median undergrads) with higher Pell shares (43.5% median).

Stepping back across all three posts, the algorithms weren't the issue. The issue was training on a narrow graduation yardstick that penalizes open-access and transfer-heavy missions. If I take one habit from this project, it's checking what the target label leaves out and who eats the false positives long before calling model.fit().

Quick notes on scope: these are institution-level aggregates on the frozen 1,856-school 2019-20 cohort, not student claims. No schools are named, and small cells (n < 5) are suppressed.

#DataScience #ModelValidation #MachineLearning #HigherEd #AutoML

**Carousel attachment:** [Two-slide PDF carousel](./post_03_error_slices_and_archetypes_carousel.pdf)

---

**First comment:**

Catch up on the full 3-part audit:
- Part 1 (EDA & data traps): https://lnkd.in/p/gPkhScnf
- Part 2 (AutoML benchmark & paired bootstrap): https://lnkd.in/p/g7ndDh6D

Part 3 aggregate tables and reproducible analysis code are in the repo: https://github.com/jasongoldfarb/college-scorecard-validation-audit

Part 3 walkthrough notebook: https://github.com/jasongoldfarb/college-scorecard-validation-audit/blob/main/notebooks/part3_error_slices_and_archetypes.ipynb

College Scorecard data and data dictionary: https://collegescorecard.ed.gov/data/
