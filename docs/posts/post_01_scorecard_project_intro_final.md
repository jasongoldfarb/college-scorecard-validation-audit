While everyone is debating the College Football Playoff, I was doing something far more exciting: auditing the College Scorecard data dictionary.

Before you ever fit a model, this dataset has three quiet traps: who makes the cut, which metric actually counts, and whether every school is even on the same timeline.

This is Part 1 of a 3-part AutoML series on a concrete task: using College Scorecard data to flag bachelor's-granting colleges below an illustrative 50% six-year graduation cutoff. I haven't trained a model yet, and I'm glad I slowed down. The documentation humbled me quickly:

1. The "community colleges" weren't all community colleges (Slide 1). My first-draft filter ran without a single error, a polite reminder that clean code still needs a human at the helm. Private institutions also fit the associate-predominant, bachelor's-granting profile. Those 245 schools differ sharply from the 1,658 core four-year colleges (38.1% vs. 55.3% median completion). Only 136 are public bachelor's-granting community colleges; 109 are private nonprofit or for-profit. At those 136 public colleges, part-time share averages 56% vs. 14% in the core (enrollment-weighted), and 97% of enrollment is open-admissions vs. 9%.

2. One denominator choice flipped the Pell story. On the all-undergraduate measure, public community colleges look less Pell-heavy than core four-year schools (32.6% vs. 36.5%, enrollment-weighted). Switch to degree-seeking students, and it reverses (42.9% vs. 38.5%). Same schools, same release; the all-undergrad pool is just broader. In AY2024-25 data, 132 of those public colleges report 349,704 non-degree-seeking undergrads (some may be dual-credit or other non-degree learners, though the Scorecard doesn't break that out). You can see the flip on slide 2.

3. "Most recent" doesn't mean the same point in time. I almost missed this until opening the Cohort Map tab. Completion reflects the Fall 2019 / AY2019-20 cohort, while "most recent" enrollment, Pell, and part-time columns come from Fall 2024 and AY2024-25. Feeding those into a model leaks years of post-enrollment change.

AutoML can get you to a working model in minutes. Skip the data dictionary, and you risk getting a confident answer to the wrong question.

(Caveats: every number here is an institution-level aggregate, not a claim about individual students. Weighted rates are enrollment-weighted averages from the 2025-26 release for descriptive groups only.)

Part 1 explores the 2025-26 release (n = 1,903 bachelor's-granting colleges across those three sectors); Parts 2 and 3 lock onto the frozen 2019-20 cohort (n = 1,856) to audit models on observed 6-year outcomes without temporal leakage. Next, I'll test that 50% cutoff and ask one question: how do model miss rates vary by sector? Notebook and repo links are in the first comment.

#DataScience #ModelValidation #MachineLearning #HigherEd #AutoML

**Published on LinkedIn:** https://lnkd.in/p/gPkhScnf

**Carousel attachment:** [Two-slide PDF carousel](./post_01_scorecard_project_intro_carousel.pdf)

---

**First comment:**

College Scorecard repo: https://github.com/jasongoldfarb/college-scorecard-validation-audit

EDA notebook: https://github.com/jasongoldfarb/college-scorecard-validation-audit/blob/main/notebooks/scorecard_eda.ipynb

College Scorecard data and data dictionary: https://collegescorecard.ed.gov/data/
