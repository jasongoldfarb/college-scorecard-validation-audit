In college sports, everyone treats the transfer portal as a normal part of the game. In standard federal six-year graduation rates, a student who transfers out earns the starting school zero credit and counts the same as a dropout.

In Part 2, all three models flagged 10 out of 10 public community colleges that cleared the 50% cutoff. Once I added transfer-out rates back into the data, the entire picture flipped.

1. The "Transfer Portal" Blind Spot (Slide 1)
Federal transfer-out rates do not track whether students graduate at their next school, so graduation plus transfer-out is an upper-bound sensitivity check, not a full completion rate. Still, once you stop counting transfers identically to dropouts:

- Public associate-predominant colleges (106 schools): the share reaching at least 50% jumps from 9.4% to 58.5%, and the sector median rises from 35.0% to 53.9%. Beyond the 10 schools (9.4%) already above 50% (all 10 flagged), 52 more schools (49.1%) flip above 50% once transfers count (median 39.7% completion, 19.8% transfer-out, 58.9% combined), yet 98.1% to 100% were still flagged. Only 44 schools (41.5%) stay below 50%.
- High-transfer core four-year misses (67 schools): 56.3% of Domain-Aware AutoGluon's core four-year misses have 20%+ transfer-out rates (median 43.7% completion, 32.7% transfer-out). All 67 clear 50% combined (median 77.3%).

(IPEDS caveat: exact 0.0% transfer-out in 32.3% of core four-year and 40.7% of private associate-predominant schools vs. 2.8% of public associate-predominant schools reflects reporting rules, not true zero transfers.)

2. Who Else Absorbs the False Positives? (Slide 2)
Even outside public associate-predominant colleges, false positives concentrate sharply under Domain-Aware AutoGluon at the 0.50 cutoff:

- AY2018-19 Pell share: from Q1 (<= 25.7%) to Q4 (>= 47.7%), false-positive rate jumps over 15x, from 4.6% (18/392) to 72.0% (90/125).
- Admissions policy: open-admissions colleges (312 schools) face an 80.3% false-positive rate (57/71) vs. 15.6% (157/1,009) for selective and other schools (1,544).
- Core four-year false positives (175 schools): schools above 50% (median 55.4%) that still get flagged tend to be smaller (1,025 median undergrads) with higher Pell shares (43.5% median).

The takeaway from this 3-part audit:
AutoML did not fail because the algorithms were weak. It failed because a narrow graduation yardstick penalizes open-access and transfer-heavy missions. Before trusting any risk list, ask two questions: what does the label ignore, and which groups absorb the blind spots and false alarms? The highest-leverage work in applied ML still happens before model.fit().

(Institution-level aggregates on the frozen 1,856-school 2019-20 cohort, not student-level claims; no schools named, small cells n < 5 suppressed.)

#DataScience #ModelValidation #MachineLearning #HigherEd #AutoML

**Carousel attachment:** [Two-slide PDF carousel](./post_03_error_slices_and_archetypes_carousel.pdf)

---

**First comment:**

Catch up on the full 3-part audit:
- Part 1 (EDA & data traps): [Link to Part 1]
- Part 2 (AutoML benchmark & paired bootstrap): [Link to Part 2]

Full Part 3 aggregate tables (post3_transfer_context.csv, post3_error_slices.csv, post3_model_disagreement.csv, post3_archetypes.csv) and reproducible analysis code are in the repo here: https://github.com/jasongoldfarb/college-scorecard-validation-audit

Part 3 walkthrough notebook: https://github.com/jasongoldfarb/college-scorecard-validation-audit/blob/main/notebooks/part3_error_slices_and_archetypes.ipynb
