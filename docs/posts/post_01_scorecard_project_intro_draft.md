I was playing with some College Scorecard data, like everyone does in their free time, and decided to write a series on AutoML. My first post is a reminder to open the data dictionary before writing a single line of modeling code.

I haven't trained a model yet, and I'm glad I slowed down. The documentation humbled me pretty quickly:

- The "community colleges" weren't all community colleges. My first-draft filter ran without a single error, which should have been my first red flag. When I actually checked the excluded schools, I realized private institutions also fit the associate-predominant, bachelor's-granting profile. Those 245 schools with reported completion data look very different from the 1,658 core four-year colleges: a 38.1% median completion rate vs. 55.3%. Only 136 are public bachelor's-granting community colleges; the other 109 are private nonprofit or for-profit. At those 136 public colleges, the part-time rate averages 56% vs. 14% in the core (enrollment-weighted), and 97% of undergraduate enrollment is at institutions reporting open admissions vs. 9% in the core.

- One denominator choice flipped the Pell story. On the all-undergraduate Pell measure, public community colleges actually look less Pell-heavy than core four-year schools (32.6% vs. 36.5%, enrollment-weighted). Switch to the degree-seeking measure, and the story reverses (42.9% vs. 38.5%). Same schools, same release. The all-undergraduate measure just covers a broader pool. Separately, AY2024-25 data in the 2025-26 release show 132 of those public colleges collectively report 349,704 non-degree-seeking undergraduates. The data don't say why these students are enrolled. Some may be dual-enrollment high schoolers or other non-degree learners, but the Scorecard doesn't break that down. You can see the flip in the second slide.

- "Most recent" doesn't mean the same point in time. I almost missed this until I opened the Cohort Map tab. The completion rate reflects the Fall 2019 or AY2019-20 cohort, depending on the school, while the "most recent" enrollment, Pell, and part-time columns come from Fall 2023 through AY2024-25. Feeding those into a model would leak years of post-enrollment change straight into the results.

AutoML can give me a useful first read on what the data can do. But if I haven't checked which institutions are represented, it can return clean-looking results for the wrong population.

(Quick caveats: every number here is an institution-level aggregate, not a claim about individual students. Weighted rates are enrollment-weighted averages of institution-reported rates from the 2025-26 release; these are descriptive groups, and I'll define the final modeling cohort using historically verified 2019-20 fields.)

While Part 1 explores the current 2025-26 release (n = 1,903), Parts 2 and 3 lock onto the frozen 2019-20 historical cohort (n = 1,856) so models are audited on observed 6-year graduation outcomes without temporal leakage. Next, I'll build the 2019-20 baseline, lock the completion cutoff at 50% before comparing models, and ask one question: how does each model's miss rate vary by sector? Want to poke around the notebook? Links are in the first comment.

#DataScience #ModelValidation #MachineLearning #HigherEd #AutoML

**Carousel attachment:** [Two-slide PDF carousel](./post_01_scorecard_project_intro_carousel.pdf)

---

**First comment:**

College Scorecard repo: https://github.com/jasongoldfarb/college-scorecard-validation-audit

EDA notebook: https://github.com/jasongoldfarb/college-scorecard-validation-audit/blob/main/notebooks/scorecard_eda.ipynb

College Scorecard data and data dictionary: https://collegescorecard.ed.gov/data/
