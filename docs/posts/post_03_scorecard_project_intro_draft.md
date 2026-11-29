I tell new associates the same thing every time: read the data dictionary before you write any modeling code. This week, I took my own advice.

Earlier this week I shared a simulation showing how an admissions model can look strong on headline accuracy while quietly missing qualified students. The same risk shows up at the institution level, before you ever train a model.

That's why Part 3 of my public College Scorecard AutoML audit has no models in it yet. It's also personal: my oldest is a freshman, and Scorecard is where families like mine will start comparing colleges.

If you're just joining: I'm auditing an AutoML model built on College Scorecard data, in public, one step at a time, to see whether the "best" model works equally well for every kind of institution.

Three things made me stop and say "wait, why is that?"

1. The "community colleges" weren't all community colleges.

My first-draft filter ran fine. Then I sat back and wondered why some of the schools I'd excluded were private. These are associate-predominant schools that also award bachelor's degrees, and they're a different population: 245 campuses with a median completion rate of 38.1%, vs. 55.3% for the 1,658 core four-year colleges. Only 136 are public community colleges. The other 109 are private, yet they enroll roughly one in nine of the group's students. And the public ones look nothing like the core: 56% part-time vs. 14%, and 97% open admissions vs. 9%.

2. One denominator choice flipped the Pell story.

Count all undergraduates, and those 136 public community colleges look less Pell-heavy than core four-year schools (32.6% vs. 36.5%). Count only degree-seeking students, and it reverses (42.9% vs. 38.5%). Same schools, same release. The culprit is about 350,000 non-degree-seeking students, many of them dual-enrollment high schoolers, sitting in the denominator (see the second image).

3. "Most Recent" is a trap.

I almost missed this until I opened the Cohort Map tab. The completion rate tracks students who entered in fall 2019. The "most recent" enrollment, Pell, and part-time columns come from fall 2023 through 2024-25. Training on those features to predict that outcome would leak years of post-enrollment change into the audit. Same family of lesson as my thesis: a clean-looking snapshot can hide very different moments in time.

So I hit pause. No models yet. Next, I'm pulling 2019-20 baseline features from the historical release so the inputs come before the outcome.

One guardrail: every number here is an institution-level aggregate, not a claim about individual students.

Before I lock the target definition, I'd love your take. For a screening model that flags "low completion" institutions, would you use a relative bottom quartile (which moves with each cohort) or a fixed 50% completion floor, and why?

Part 3 of 6 in "Better for Whom?" Next up: aligning 2019-20 baseline features and testing how moving the cutoff changes who gets flagged.

#DataScience #ModelValidation #MachineLearning #HigherEd #AutoML

---

**First comment (paste on its own after publishing):**

> Series so far: Part 1 [link], Part 2 [link]
>
> Repo and notebook: [link]
>
> College Scorecard data and data dictionary: [link]
