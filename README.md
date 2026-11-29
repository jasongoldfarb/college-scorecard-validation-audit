# College Scorecard Validation Audit

A reproducible audit of U.S. College Scorecard institution scope, Carnegie Basic
classification coverage, missing-value markers, and student-population context
ahead of an AutoML screening model audit. The raw data archive is kept local and
is not committed to Git.

## Inputs

Place these source files in `data/raw/`:

- `College_Scorecard_Raw_Data_11022026.zip`
- `CollegeScorecardDataDictionary.xlsx`
- `InstitutionDataDocumentation.pdf` (reference documentation)

The baseline audit pipeline and Part 3 EDA use annual institution files from the
archive mapped via the data dictionary's "Most Recent Institution Cohort Map":

- `MERGED2025_26_PP.csv` for current operating status, predominant degree,
  completion outcomes (`C150_4`, `C150_4_POOLED`, `D150_4`), financial aid rates
  (`PCTPELL`, `PCTPELL_DCS`, `PCTFLOAN`, `PCTFLOAN_DCS`), and institutional flags
- `MERGED2024_25_PP.csv` for undergraduate enrollment (`UGDS`, `UGNONDS`),
  student composition (`UGDS_*`, `PPTUG_EF`), admissions rate, and variable
  missingness
- `MERGED2023_24_PP.csv` for Carnegie Basic classification (`CCBASIC`) and
  adult learner share (`UG25ABV`)

Because these fields come from different academic years, release provenance is
tracked explicitly on every output table.

## Environment

Python 3.10 or newer is required. With [uv](https://docs.astral.sh/uv/), create
the local environment and install the project, tests, and EDA dependencies:

```bash
uv venv --python 3.10 --managed-python .venv
uv pip install --python .venv/bin/python -e '.[test,eda]'
source .venv/bin/activate

## Inputs

Download the source files from the U.S. Department of Education's
[College Scorecard](https://collegescorecard.ed.gov/)
([Data Home](https://collegescorecard.ed.gov/data/) and
[Data Documentation](https://collegescorecard.ed.gov/data/data-documentation/),
November 2, 2026 release) and place them in `data/raw/`:

- `College_Scorecard_Raw_Data_11022026.zip` ("All Data Files" archive)
- `CollegeScorecardDataDictionary.xlsx`
- `InstitutionDataDocumentation.pdf` (reference documentation)