While everyone else is arguing about who belongs in the College Football Playoff field, I was doing something far more exciting: auditing the College Scorecard data dictionary. Turns out, higher-ed data has its own selection-committee problem before you ever fit a model: who makes the cut, which metric you trust, and whether everyone is even from the same season.

This is Part 1 of a 3-part AutoML series. I haven't trained a model yet, and I'm glad I slowed down. The documentation humbled me quickly:

- The "community colleges" weren't all community colleges. My first-draft filter ran without a single error, which should have been my first red flag. Private institutions also fit the associate-predominant, bachelor's-granting profile. Those 245 schools differ sharply from the 1,658 core four-year colleges (38.1% vs. 55.3% median completion). Only 136 are public bachelor's-granting community colleges; 109 are private nonprofit or for-profit.
  At those 136 public colleges, part-time share averages 56% vs. 14% in the core (enrollment-weighted), and 97% of enrollment is open-admissions vs. 9%.

- One denominator choice flipped the Pell story. On the all-undergraduate measure, public community colleges look less Pell-heavy than core four-year schools (32.6% vs. 36.5%, enrollment-weighted). Switch to degree-seeking students, and it reverses (42.9% vs. 38.5%). Same schools, same release; the all-undergrad pool is just broader.
  In AY2024-25 data, 132 of those public colleges report 349,704 non-degree-seeking undergrads (the Scorecard doesn't break out why they enroll). You can see the flip in slide 2.

- "Most recent" doesn't mean the same point in time. I nearly missed this until opening the Cohort Map tab. Completion reflects the Fall 2019 / AY2019-20 cohort, while "most recent" enrollment, Pell, and part-time columns come from Fall 2023 through AY2024-25. Feeding those into a model leaks years of post-enrollment change.

AutoML gives a fast first read on what the data can do. Skip checking who is in the data, and it returns clean-looking risk scores for the wrong schools.

(Caveats: every number here is an institution-level aggregate, not a claim about individual students. Weighted rates are enrollment-weighted averages from the 2025-26 release for descriptive groups only.)

Part 1 explores the 2025-26 release (n = 1,903); Parts 2 and 3 lock onto the frozen 2019-20 cohort (n = 1,856) to audit models on observed 6-year graduation outcomes without temporal leakage. Next, I'll lock the completion cutoff at 50% and ask one question: how do model miss rates vary by sector? Notebook and repo links are in the first comment.

#DataScience #ModelValidation #MachineLearning #HigherEd #AutoML

**Carousel attachment:** [Two-slide PDF carousel](./post_01_scorecard_project_intro_carousel.pdf)

---

**First comment:**

College Scorecard repo: https://github.com/jasongoldfarb/college-scorecard-validation-audit

EDA notebook: https://github.com/jasongoldfarb/college-scorecard-validation-audit/blob/main/notebooks/scorecard_eda.ipynb

College Scorecard data and data dictionary: https://collegescorecard.ed.gov/data/
