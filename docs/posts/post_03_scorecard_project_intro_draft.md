Before writing a single line of modeling code, open the data dictionary. This week reminded me why.

Part 1 of my 5-part public College Scorecard AutoML exploration has no models in it yet. Everything below is institution-level, not a claim about individual students. Here are three things that made me pause:

The "community colleges" weren't all community colleges.

My first-draft filter ran fine. Then I sat back and wondered why some of the schools I'd excluded were private. Associate-predominant schools that also award bachelor's degrees are a different population: 245 institutions with a median completion rate of 38.1%, vs. 55.3% for the 1,658 core four-year colleges (1,657 in the chart below, since one school lacks enrollment data). Only 136 are public bachelor's-granting community colleges; the other 109 are private nonprofit or for-profit.

The UGDS-weighted part-time share at those 136 public colleges is 56% vs. 14% in the core. The UGDS-weighted share of enrollment at open-admissions institutions is 97% vs. 9%.

One denominator choice flipped the Pell story.

Using the all-undergraduate Pell measure, the UGDS-weighted average of institution-level rates is lower for public community colleges than for core four-year schools (32.6% vs. 36.5%). Switch to the degree-seeking measure, and the comparison reverses (42.9% vs. 38.5%). Same schools, same release. The all-undergraduate measure uses a broader population. In the 2024-25 release, 132 of those public colleges report 349,704 non-degree-seeking undergraduates (UGNONDS). The Scorecard doesn't tell me how many are dual-enrollment high schoolers. Look at the two Pell rows in the chart below.

"Most Recent" is a trap.

I almost missed this until I opened the Cohort Map tab. The six-year completion measure, C150_4, reflects the Fall 2019 or AY2019-20 cohort, depending on the school. The "most recent" enrollment, Pell, and part-time columns come from Fall 2023 through AY2024-25. Training on those features to predict that outcome would leak years of post-enrollment change into the model. Same lesson as my thesis: a clean-looking snapshot can hide very different moments in time.

Next up in this series: pulling 2019-20 baseline features from the historical release so the inputs come before the outcome, and profiling what's missing.

#DataScience #ModelValidation #MachineLearning #HigherEd #AutoML

First comment (paste only this, right after publishing):

Earlier posts: thesis post [link], admissions-sandbox prequel [link]

Repo and notebook: https://github.com/jasongoldfarb/college-scorecard-validation-audit

College Scorecard data and data dictionary: https://collegescorecard.ed.gov/data/