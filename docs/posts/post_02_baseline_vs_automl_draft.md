In Part 1, I spent the whole post reading the College Scorecard data dictionary before fitting a single model. Now I actually ran the models, and the headline metric almost fooled me anyway.

I locked the setup before comparing pipelines: 1,856 historically eligible main-campus institutions (the 2019-20 historical modeling frame, vs. Part 1's 1,903 current-release descriptive frame) using 2019-20 start-of-enrollment features, five stratified folds, and one fixed target cutoff. A school is flagged as low-completion if its six-year completion rate (`C150_4`) falls below 50%. I compared Naive AutoGluon, a Domain-Aware AutoGluon pipeline (adding explicit sector labels, open-admissions handling, and test-reporting indicators), and an L2 logistic regression baseline.

On paper, the AutoML models look great. Both Naive and Domain-Aware AutoGluon land at 0.906 overall ROC-AUC, with balanced-looking overall error rates (16.5% to 16.9% miss rate; 19.8% to 19.9% false-positive rate at the 0.50 cutoff). I stared at that summary table for a full minute thinking I had just built a weirdly boring follow-up post.

Then I split the out-of-fold errors by sector:

- Core four-year colleges (1,664 schools) drive the overall picture. Domain-Aware AutoGluon misses 18.8% of low-completion schools (119/633, 95% CI 15.8% to 21.8%) and falsely flags 17.0% of schools above the 50% floor (175/1,031, 95% CI 14.7% to 19.3%).

- Public bachelor's-granting community colleges (106 schools) flip the error problem completely. The miss rate is tiny (2.1%, 2/96 for both AutoGluon models; 0/96 for logistic regression), not because the models understand community colleges, but because 90.6% (96/106) fall below the 50% completion floor before modeling starts. All three models flag almost the entire sector (98.1% for both AutoGluon models, 104/106; 100.0% for logistic regression, 106/106). Every single one of the 10 public community colleges that cleared the 50% floor still got flagged (100% false-positive rate, 10/10). That cell has only 10 institutions, so its bootstrap interval collapses to [1, 1] and is imprecise, which is why raw counts belong next to every rate.

- Private associate-predominant institutions (86 schools) are where every model flags least reliably. ROC-AUC drops to 0.55 to 0.60 across models, and Domain-Aware AutoGluon combines a 21.3% miss rate (10/47) with a 74.4% false-positive rate (29/39).

- Domain-aware feature engineering barely moved the needle. Across 5,000 paired bootstrap draws, every 95% confidence interval for Domain-Aware minus Naive ROC-AUC crosses zero (overall -0.001, 95% CI [-0.003, +0.002]). At p >= 0.50, the two AutoGluon pipelines agree on 97.2% of institutions (1,804/1,856), differing on just 52 schools. Matching flag rates across models tells the same story.

Good tabular feature engineering cannot rescue a yardstick mismatch. When 90.6% of one sector sits on one side of a fixed cutoff, a well-calibrated risk model will reliably over-flag that entire group.

(Quick caveats: all numbers are five-fold out-of-fold aggregates on the frozen 2019-20 historical cohort, not claims about individual students or named institutions. Because historical degree-seeking Pell is unavailable in the 2019-20 file, both pipelines use the verified AY2018-19 all-undergraduate Pell measure. Full calibration, decile lift, logistic regression, and matched-rate sensitivity tables live in the repo.)

In Part 3, I'll dig into the "so what?" using descriptive transfer-out context, Pell and open-admissions error slices, and anonymized institutional archetypes without retraining or naming individual schools.

#DataScience #ModelValidation #MachineLearning #HigherEd #AutoML

**Carousel attachment:** [Two-slide PDF carousel](./post_02_baseline_vs_automl_carousel.pdf)

---

**First comment:**

College Scorecard audit repo: https://github.com/jasongoldfarb/college-scorecard-validation-audit

Stage 3 evaluation script & locked config: https://github.com/jasongoldfarb/college-scorecard-validation-audit/blob/main/src/scorecard_audit/part2_stage3.py

College Scorecard data and data dictionary: https://collegescorecard.ed.gov/data/
