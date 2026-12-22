In Part 1, I ended with one question: how do model miss rates vary by sector? Now I ran the models, and the headline metric almost fooled me anyway.

I locked the setup before comparing pipelines: 1,856 historically eligible institutions (the frozen 2019-20 cohort, vs. Part 1's 1,903 current-release frame), five stratified folds, and a fixed 50% six-year completion floor. I compared Naive AutoGluon, Domain-Aware AutoGluon (adding sector labels, open-admissions handling, and test-reporting indicators), and an L2 logistic regression baseline.

On paper, AutoML looks strong. Both Naive and Domain-Aware AutoGluon hit 0.906 overall ROC-AUC, with balanced overall errors (16.5% to 16.9% miss rate; 19.8% to 19.9% false-positive rate at the 0.50 cutoff). I stared at that table thinking I had built a weirdly boring follow-up post.

Then I split out-of-fold errors by sector (Slide 1):

- Core four-year colleges (1,664 schools) drive the headline. Domain-Aware AutoGluon misses 18.8% of low-completion schools (119/633, 95% CI 15.8% to 21.8%) and falsely flags 17.0% above the 50% floor (175/1,031, 95% CI 14.7% to 19.3%).

- Public associate-predominant colleges (106 bachelor's-granting community colleges) flip the failure mode completely. The miss rate is tiny (2.1%, 2/96 for AutoGluon; 0/96 for logistic regression) because 90.6% (96/106) sit below 50% before modeling starts. All three models flag almost the entire sector (98.1% AutoGluon, 104/106; 100% logistic regression, 106/106), falsely flagging all 10 schools that cleared the 50% floor (100% FPR, 10/10; bootstrap CI [1, 1]).
  Small row count does not mean small impact: this is a near-census of the sector, and minority segments are where global metrics hide failure.

- Private associate-predominant colleges (86 schools) are flagged least reliably across every model (0.55 to 0.60 ROC-AUC; 21.3% miss rate, 10/47; 74.4% FPR, 29/39 for Domain-Aware).

- Domain feature engineering barely moved the needle (Slide 2). Across 5,000 paired bootstrap draws, every 95% CI for Domain-Aware minus Naive ROC-AUC crosses zero (overall -0.001 [-0.003, +0.002]). They agree on 97.2% of schools (1,804/1,856), differing on just 52.

Good tabular features cannot rescue a yardstick mismatch. When 90.6% of a sector sits on one side of a fixed cutoff, any well-calibrated model will over-flag that group.

(Caveats: 5-fold out-of-fold institution-level aggregates on the 2019-20 cohort, not student-level claims or named schools. Both pipelines use AY2018-19 all-undergrad Pell because historical degree-seeking Pell is unavailable. Full calibration, lift, and matched-rate tables are in the repo.)

In Part 3, I'll check what happens when you stop counting student transfers as losses, slice false positives by Pell and open access, and break down the recurring school profiles without naming a single school.

#DataScience #ModelValidation #MachineLearning #HigherEd #AutoML

**Carousel attachment:** [Two-slide PDF carousel](./post_02_baseline_vs_automl_carousel.pdf)

---

**First comment:**

Missed Part 1? Start here for the EDA and Pell denominator flip: `[Link to Part 1]`

Full Stage 3 evaluation tables (`stage3_metric_summary.csv`, `stage3_paired_differences.csv`, `stage3_matched_thresholds.csv`, `stage3_rank_sensitivity.csv`) and reproducible `--eval-only` code are in the repo: https://github.com/jasongoldfarb/college-scorecard-validation-audit

College Scorecard data and data dictionary: https://collegescorecard.ed.gov/data/
