# AutoML Scorecard Audit

A reproducible audit of College Scorecard institution scope, Carnegie Basic
classification coverage, and missing-value markers. The raw data archive is
kept local and is not committed to Git.

## Inputs

Place these source files in `data/raw/`:

- `College_Scorecard_Raw_Data_11022026.zip`
- `CollegeScorecardDataDictionary.xlsx`
- `InstitutionDataDocumentation.pdf` (reference documentation)

The pipeline uses three annual institution files from the archive:

- `MERGED2025_26_PP.csv` for current operating status and predominant degree
- `MERGED2024_25_PP.csv` for undergraduate enrollment and variable missingness
- `MERGED2023_24_PP.csv` for Carnegie Basic classification (`CCBASIC`)

This follows the data dictionary's “Most Recent Institution Cohort Map.” These
fields are not all sourced from the same academic year.

## Environment

Python 3.10 or newer is required. With [uv](https://docs.astral.sh/uv/), create
the local environment and install the project, tests, and EDA dependencies:

```bash
uv venv --python 3.10 --managed-python .venv
uv pip install --python .venv/bin/python -e '.[test,eda]'
source .venv/bin/activate
```

The `.venv/` directory is ignored by Git. In VS Code, select `.venv` as the
Python interpreter and notebook kernel.

## Run

```bash
python -m pytest
scorecard-audit \
  --archive data/raw/College_Scorecard_Raw_Data_11022026.zip \
  --dictionary data/raw/CollegeScorecardDataDictionary.xlsx \
  --output-dir data/processed
```

The pipeline writes:

- `scorecard_scope_waterfall.csv`
- `scorecard_ccbasic_profile.csv`
- `scorecard_privacy_suppressed_missingness.csv`

Missingness is counted separately for blank, `NA`, `NULL`, `PS`, and literal
`PrivacySuppressed` cells. The project does not treat `PS` as the same string
as `PrivacySuppressed`.

The scope includes currently operating institutions with `PREDDEG` in `{1, 2,
3}` and positive `UGDS`. Carnegie classification coverage is reported
separately; institutions without a matching `CCBASIC` record are not removed
from the population used for missingness.

## Part 3 EDA notebook

Run `notebooks/scorecard_eda.ipynb` with the `.venv` kernel after installing
the `eda` extra. Reusable release-aware loading, `UNITID` join checks,
marker-safe parsing, scope masks, and descriptive summaries live in
`src/scorecard_audit/eda.py`; plots and interpretation stay in the notebook.

The notebook writes focused provenance, source-join, feature-quality,
student-population, outcome-strata, and evidence-ledger tables under
`data/processed/`, plus scope, missingness, population-comparison, and
relationship figures under `figures/`. Missing source joins are counted
separately from missing values within a matched release.

The notebook separates operating main campuses where associate's degrees are
predominant (`PREDDEG = 2`) and the highest-degree category is bachelor's or
above (`HIGHDEG >= 3`) by institutional control. The public subset is labeled
“Bachelor's-granting community colleges”; private nonprofit and private
for-profit institutions are labeled separately. The all-sector comparison is labeled
“Associate-predominant, bachelor's+ institutions (all sectors).” These are
Scorecard-based comparison groups, not a verified list of specific
baccalaureate programs. The `CONTROL` field distinguishes public, private
nonprofit, and private for-profit ownership; it does not identify more specific
private-college types such as independent junior colleges or proprietary
career colleges.

The notebook's completion outcome is for the Fall 2019 / AY2019-20 cohort,
while many student-population characteristics are measured in 2023–25. Those
later values are descriptive context, not valid baseline predictors for the
historical outcome without corresponding historical measurements.
Institution-level correlations and enrollment-weighted summaries are
descriptive and do not establish student-level or causal effects.

## Post series

This repository also supports a public post series about auditing an AutoML
screening model. The [post series index](docs/posts/README.md) explains the
sequence, links to local drafts, and distinguishes published posts from work
that still depends on analysis.
