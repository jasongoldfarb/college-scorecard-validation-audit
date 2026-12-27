A 0.906 ROC-AUC looks like a slam dunk. Until I split errors by sector and saw all three models falsely flagged 100% of public community colleges clearing the 50% cutoff.

In Part 2, I locked the setup: 1,856 institutions on the frozen 2019-20 cohort (vs. Part 1's 1,903 current-release frame), five stratified folds, and an illustrative 50% six-year completion cutoff (not a policy standard). I compared Naive AutoGluon, Domain-Aware AutoGluon (adding sector labels, open-admissions handling, and test-reporting indicators), and an L2 logistic regression baseline.

Both Naive and Domain-Aware AutoGluon hit 0.906 overall ROC-AUC, with balanced overall errors (16.5% to 16.9% miss rate; 19.8% to 19.9% false-positive rate at the 0.50 cutoff).

Then I split out-of-fold errors by sector (Slide 1):

- Core four-year colleges (1,664 schools) drive the headline. Domain-Aware AutoGluon misses 18.8% of low-completion schools (119/633, 95% CI 15.8% to 21.8%) and falsely flags 17.0% above the 50% cutoff (175/1,031, 95% CI 14.7% to 19.3%).

- Public associate-predominant colleges (106 schools) flip the failure mode completely. Because 90.6% (96/106) sit below 50% before modeling starts, the miss rate is tiny (2.1% AutoGluon; 0% logistic regression), but all three models flag almost the entire sector (98.1% to 100%), falsely flagging all 10 schools that cleared the 50% cutoff (100% FPR, 10/10; bootstrap CI [1, 1]). Small row count does not mean small impact: this is a near-census of the sector, and minority segments are where global metrics hide failure.

- Private associate-predominant colleges (86 schools) are flagged least reliably across every model (0.55 to 0.60 ROC-AUC; 21.3% miss rate, 10/47; 74.4% FPR, 29/39 for Domain-Aware).

Domain feature engineering barely moved the needle (Slide 2). Across 5,000 paired bootstrap draws, every 95% CI for Domain-Aware minus Naive ROC-AUC crosses zero (overall -0.001 [-0.003, +0.002]). They agree on 97.2% of schools (1,804/1,856), differing on just 52.

So what? Acting on this 0.906 ROC-AUC risk list would not screen individual community colleges. It would flag an entire mission as "at risk," and better features would not fix it. Audit both subgroup error rates (blind spots and false alarms) with raw counts before trusting a global score.

(Caveats: 5-fold out-of-fold institution-level aggregates on the 2019-20 cohort, not student claims or named schools. Both pipelines use AY2018-19 all-undergrad Pell; historical degree-seeking Pell is unavailable. Calibration, lift, and matched-rate tables are in the repo.)

In Part 3, I'll check what happens when you stop counting student transfers as losses, and slice who absorbs the false positives across Pell share and open-admissions access.

#DataScience #ModelValidation #MachineLearning #HigherEd #AutoML

**Carousel attachment:** [Two-slide PDF carousel](./post_02_baseline_vs_automl_carousel.pdf)

---

**First comment:**

Missed Part 1? Start here for the EDA and Pell denominator flip: [Link to Part 1]

Full Stage 3 evaluation tables (stage3_metric_summary.csv, stage3_paired_differences.csv, stage3_matched_thresholds.csv, stage3_rank_sensitivity.csv) and reproducible --eval-only code are in the repo: https://github.com/jasongoldfarb/college-scorecard-validation-audit

Part 2 walkthrough notebook: https://github.com/jasongoldfarb/college-scorecard-validation-audit/blob/main/notebooks/part2_automl_audit.ipynb

College Scorecard data and data dictionary: https://collegescorecard.ed.gov/data/

Note: 50% is an illustrative benchmark, not a federal standard, chosen because it is the kind of round global cutoff teams often reach for when framing binary risk models.
