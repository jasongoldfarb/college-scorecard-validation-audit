I was playing with some College Scorecard data, like everyone does in their free time, and decided to create a series of posts on AutoML. My first one is a reminder to open the data dictionary before writing a single line of modeling code.

I haven't trained a model yet, and I'm glad I slowed down. A few things stood out once I started digging into the columns and definitions:

- The "community colleges" weren't all community colleges. My first-draft filter ran without errors, but when I checked the schools it excluded, I realized some private institutions also fit the associate-predominant, bachelor's-granting profile. They are a different population: 245 institutions with a median completion rate of 38.1%, compared to 55.3% for the 1,658 core four-year colleges. Only 136 of those 245 are public bachelor's-granting community colleges; the other 109 are private nonprofit or for-profit. At those 136 public colleges, the enrollment-weighted part-time share is 56% vs. 14% in the core, and the enrollment-weighted share at open-admissions institutions is 97% vs. 9%.

  ![Institution control mix and reported C150_4 completion rates for core four-year and all-sector associate-predominant institutions](../../figures/part3_scope_eda.png)

- One denominator choice flipped the Pell story. Using the all-undergraduate Pell measure, public community colleges look less Pell-heavy than core four-year schools (32.6% vs. 36.5%, enrollment-weighted). Switch to the degree-seeking measure, and the comparison reverses (42.9% vs. 38.5%). Same schools, same release. The all-undergraduate measure uses a broader population. In the 2024-25 release, 132 of those public colleges report 349,704 non-degree-seeking undergraduates (UGNONDS). The Scorecard doesn't tell me how many are dual-enrollment high schoolers. You can see the flip in the chart below.

  ![UGDS-weighted institution-level Pell rates for all undergraduates and degree-seeking students, comparing core four-year colleges with public bachelor's-granting community colleges](../../figures/part3_pell_denominator_flip.png)

- "Most recent" doesn't mean the same point in time. I almost missed this until I opened the Cohort Map tab. The completion rate reflects the Fall 2019 or AY2019-20 cohort, depending on the school, while the "most recent" enrollment, Pell, and part-time columns come from Fall 2023 through AY2024-25. Feeding those features into a model to predict that outcome would leak years of post-enrollment change right into the results.

This is why I try not to rush to the modeling step. When you don't understand the underlying population, it's easy to get clean-looking results and an outcome you never intended.

(Quick note: every number here is an institution-level aggregate, not a claim about individual students.)

This is Part 1 of a 5-part public AutoML exploration. Next up, I'll pull 2019-20 baseline features from the historical release so the inputs actually come before the outcome, and look closely at missingness. Want to poke around the notebook or check my work? The repo and College Scorecard links are in the first comment.

#DataScience #ModelValidation #MachineLearning #HigherEd #AutoML

---

**First comment:**

College Scorecard repo: https://github.com/jasongoldfarb/college-scorecard-validation-audit

EDA notebook: https://github.com/jasongoldfarb/college-scorecard-validation-audit/blob/main/notebooks/scorecard_eda.ipynb

College Scorecard data and data dictionary: https://collegescorecard.ed.gov/data/