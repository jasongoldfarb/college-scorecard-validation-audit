On paper, a 0.906 ROC-AUC looks great. Then I broke the errors down by sector and saw all three models falsely flagged every single public community college that cleared the 50% cutoff.

For Part 2, I switched to the frozen 2019-20 cohort (1,856 schools vs. 1,903 in Part 1), used five stratified folds, and kept the same illustrative 50% six-year completion cutoff (not a policy standard). I tested Naive AutoGluon, a Domain-Aware AutoGluon run adding sector labels, open-admissions handling, and test-reporting indicators, and a plain L2 logistic regression baseline.

Overall, both AutoGluon runs hit 0.906 ROC-AUC with fairly balanced errors: 16.5% to 16.9% miss rate and 19.8% to 19.9% false-positive rate at the 0.50 cutoff.

Once you split out-of-fold errors by sector, that balance disappears (Slide 1 has the full 95% CIs):

- Core four-year colleges (1,664 schools) drive that headline score. Domain-Aware AutoGluon misses 18.8% of low-completion schools (119/633) and falsely flags 17.0% above 50% (175/1,031).

- Public associate-predominant colleges (106 schools) behave completely differently. Because 90.6% (96/106) already sit below 50%, the miss rate looks tiny at 2.1% for AutoGluon and 0% for logistic regression. The catch is that all three models flag 98.1% to 100% of the sector, including all 10 schools that cleared 50% (100% FPR, 10/10). It's easy to brush off 106 schools as a small slice, except that's nearly the whole sector, and headline metrics tend to bury smaller groups.

- Private associate-predominant colleges (86 schools) are the hardest group for every model, landing around 0.55 to 0.60 ROC-AUC with a 21.3% miss rate (10/47) and 74.4% FPR (29/39) for Domain-Aware.

I expected the domain features to help, and they mostly didn't (Slide 2). Across 5,000 paired bootstrap draws, every 95% CI comparing Domain-Aware to Naive ROC-AUC crosses zero (overall diff: -0.001). The two models agree on 97.2% of schools (1,804/1,856), differing on just 52.

My takeaway from running this: a 0.906 ROC-AUC makes it look like the model can tell community colleges apart, when in practice it's just flagging the whole sector, and better features didn't fix it. Before trusting a global score, I want to see both subgroup error rates with the raw counts next to them.

Quick notes on scope: these are 5-fold out-of-fold institution aggregates on the 2019-20 cohort, not student claims or named schools. Both pipelines use AY2018-19 all-undergrad Pell since historical degree-seeking Pell isn't available. Calibration, lift, and matched-rate tables are in the repo.

In Part 3, I'll check what changes when transfers stop counting as losses, and see who absorbs those false positives across Pell share and open-admissions access.

#DataScience #ModelValidation #MachineLearning #HigherEd #AutoML

**Published on LinkedIn:** https://lnkd.in/p/g7ndDh6D

**Carousel attachment:** [Two-slide PDF carousel](./post_02_baseline_vs_automl_carousel.pdf)

---

**First comment:**

Missed Part 1? Start here for the EDA and Pell denominator flip: https://lnkd.in/p/gPkhScnf

Part 2 evaluation tables and reproducible --eval-only code are in the repo: https://github.com/jasongoldfarb/college-scorecard-validation-audit

Part 2 walkthrough notebook: https://github.com/jasongoldfarb/college-scorecard-validation-audit/blob/main/notebooks/part2_automl_audit.ipynb

College Scorecard data and data dictionary: https://collegescorecard.ed.gov/data/

Note: 50% is an illustrative cutoff (not a federal or policy standard), chosen as a simple benchmark to test how global thresholds behave across sectors.
