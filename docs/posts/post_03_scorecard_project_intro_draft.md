# Part 3: Before asking what AutoML misses, who is in the comparison?

**Status:** EDA-backed working draft for the week of 12/7. Descriptive findings
only; no model has been trained.

Can an AutoML model look good overall and still miss some kinds of colleges
more often? That’s the question behind this College Scorecard project. Before
fitting a model, I wanted to see who is represented in the comparison.

In the 2025–26 Scorecard release, my core group is operating main campuses
classified as predominantly bachelor’s institutions. Of 1,760 with that
classification, 1,658 report the six-year completion measure I’m using. Their
median rate is 55.3%.

I’m profiling Community College Baccalaureate institutions separately, not
folding them into that core group. Under the boundary I’m using, 245 of 261
institutions report the measure, and their median is 38.1%. The groups also
have different control mixes among those reporting the measure: 65.1% of the
core group is private nonprofit, while 55.5% of the CCB boundary group is
public.

One important caveat: this release’s `C150_4` is for the Fall 2019 or
2019–20 cohort. These are descriptive institution-level differences, not
evidence that ownership or group membership causes an outcome. The measure
also does not represent every student pathway.

So before asking whether a model misses some institutions more often, I need
to be clear about who the model is meant to compare. What changes when we
change the scope or examine institutions with different characteristics?
That’s what the next posts will work through. I haven’t trained a model yet.

![Institution control mix and reported C150_4 completion rates for the core four-year and CCB boundary groups](../../figures/part3_scope_eda.png)

Part 3 of a 7-part public audit series. Next: I’ll revisit one assumption about
reusable cleaning pipelines before moving into the Scorecard analysis.

## First-comment links

- Project repository: [add public repository URL]
- College Scorecard data and dictionary: [verify official source URL]
- Colab notebook: [add after the notebook is available]

## Pre-publication checks

- Confirm the chosen completion-rate field and cohort against the current data
  dictionary; keep the 2019–20 cohort caveat visible.
- Reconcile the current local audit pipeline's population with the settled
  modeling scope before citing any counts.
- Confirm each chart number against the executed EDA notebook and include the
  image with the post.
- Replace or remove every link placeholder.
- Keep this framed as descriptive EDA until the audit and modeling results
  exist.
