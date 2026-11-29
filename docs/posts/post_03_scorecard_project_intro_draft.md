I tell new associates the same thing every time: read the data dictionary before you write any modeling code. This week, I took my own advice.

Earlier this week I shared a simulation showing how an admissions model can look strong on headline accuracy while quietly missing qualified students. The same risk shows up at the institution level, before you ever train a model.

That's why Part 1 of my public College Scorecard AutoML audit has no models in it yet. It's also personal: my oldest is a freshman, and Scorecard is where families like mine will start comparing colleges.

Three things made me stop and say "wait, why is that?"

1. The "community colleges" weren't all community colleges.

My first-draft filter ran fine. Then I sat back and wondered why some of the schools I'd excluded were private. These are associate-predominant schools that also award bachelor's degrees, and they're a different population: 245 institutions with a median completion rate of 38.1%, vs. 55.3% for the 1,658 core four-year colleges. Only 136 are public bachelor's-granting community colleges. The other 109 are private nonprofit or for-profit institutions. Together, they account for about 11.5% of the group's reported undergraduate enrollment, roughly one in nine. The UGDS-weighted part-time share is 56% vs. 14%, and the corresponding open-admissions share is 97% vs. 9%.

2. One denominator choice flipped the Pell story.

Using the all-undergraduate Pell measure, the UGDS-weighted average of institution-level rates is lower for public community colleges than for core four-year schools (32.6% vs. 36.5%). Using the degree-seeking measure, the comparison reverses (42.9% vs. 38.5%). Same schools, same release. The public colleges report about 350,000 non-degree-seeking undergraduates (349,704 across institutions with reported UGNONDS). The Scorecard count doesn't tell me how many are dual-enrollment high schoolers. See the first image.

3. "Most Recent" is a trap.

I almost missed this until I opened the Cohort Map tab. The completion measure reflects the Fall 2019 or AY2019-20 cohort, depending on the institution. The "most recent" enrollment, Pell, and part-time columns come from Fall 2023 through AY2024-25. Training on those features to predict that outcome would leak years of post-enrollment change into the audit. Same family of lesson as my thesis: a clean-looking snapshot can hide very different moments in time.

So I hit pause. No models yet. Next, I'm pulling 2019-20 baseline features from the historical release so the inputs come before the outcome.

One guardrail: every number here is an institution-level aggregate, not a claim about individual students.

Before I lock the target definition, I'd love your take. For a screening model that flags "low completion" institutions, would you use a relative bottom quartile (which moves with each cohort) or a fixed 50% completion floor, and why?

Part 1 of a planned 5-part series, "Better for Whom?" Next up: aligning 2019-20 baseline features and profiling missingness.

#DataScience #ModelValidation #MachineLearning #HigherEd #AutoML

---

**First comment (paste on its own after publishing):**

> Earlier posts: thesis post [link], admissions-sandbox prequel [link]
>
> Repo and notebook: [link]
>
> College Scorecard data and data dictionary: [link]
