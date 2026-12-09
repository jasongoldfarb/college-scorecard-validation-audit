# College Scorecard Validation Audit

A reproducible audit of U.S. College Scorecard institution scope, Carnegie
Basic classification coverage, missing-value markers, and student-population
context. Raw source files remain local in `data/raw/` and are not committed.

## Inputs

Download the November 2, 2026 release from the U.S. Department of Education's
[College Scorecard](https://collegescorecard.ed.gov/), [Data Home](https://collegescorecard.ed.gov/data/),
and [Data Documentation](https://collegescorecard.ed.gov/data/data-documentation/).
Place these files in `data/raw/`:

- `College_Scorecard_Raw_Data_11022026.zip`
- `CollegeScorecardDataDictionary.xlsx`
- `InstitutionDataDocumentation.pdf`

The dictionary's "Most Recent Institution Cohort Map" maps fields to these
annual files in the archive:

- `MERGED2025_26_PP.csv` for operating status, predominant and highest degree,
  completion outcomes, financial-aid measures, and institution flags.
- `MERGED2024_25_PP.csv` for undergraduate enrollment, the full `UGDS_*`
  student-composition partition, part-time share, admissions rate, and related
  measures.
- `MERGED2023_24_PP.csv` for Carnegie Basic classification (`CCBASIC`) and the
  age-25-and-over share (`UG25ABV`).

The mapped measures do not all describe the same academic year. Source release
and cohort provenance are retained in the EDA outputs.

## Environment

Python 3.10 is supported. With [uv](https://docs.astral.sh/uv/), create and
install the local environment:

```bash
uv venv --python 3.10 --managed-python .venv
uv pip install --python .venv/bin/python -e '.[test,eda]'
source .venv/bin/activate
```

## Run

Run the test suite and the reproducible scope audit from the repository root:

```bash
python -m pytest
scorecard-audit \
  --archive data/raw/College_Scorecard_Raw_Data_11022026.zip \
  --dictionary data/raw/CollegeScorecardDataDictionary.xlsx \
  --output-dir data/processed
```

The CLI writes:

- `data/processed/scorecard_scope_waterfall.csv`
- `data/processed/scorecard_ccbasic_profile.csv`
- `data/processed/scorecard_privacy_suppressed_missingness.csv`

Missingness is counted separately for blank (`""`), `NA`, `NULL`, `PS`, and
`PrivacySuppressed` values. Values are stripped of surrounding whitespace
before marker matching.

The pipeline and the Part 3 EDA use different scopes. `pipeline.py` includes
currently operating institutions with `PREDDEG` in `{1, 2, 3}` and positive
`UGDS`; it does not apply a `MAIN == 1` filter. The Part 3 EDA uses operating
main campuses (`MAIN == 1`) with `PREDDEG == 3` and reported `C150_4`.

## Part 3 EDA notebook

Run `notebooks/scorecard_eda.ipynb` with the `.venv` kernel to follow the
section-by-section analysis and interpretation. The notebook calls the shared
workflow in
[`src/scorecard_audit/eda/report.py`](src/scorecard_audit/eda/report.py), the
data helpers in [`src/scorecard_audit/eda/data.py`](src/scorecard_audit/eda/data.py),
and the plotting helpers in [`src/scorecard_audit/eda/plots.py`](src/scorecard_audit/eda/plots.py).
To generate the same tables and figures without opening Jupyter, run
`scorecard-eda` from the repository root:

```bash
scorecard-eda \
  --archive data/raw/College_Scorecard_Raw_Data_11022026.zip \
  --dictionary data/raw/CollegeScorecardDataDictionary.xlsx \
  --output-dir data/processed \
  --figures-dir figures
```

The command accepts `--archive`, `--dictionary`, `--output-dir`, and
`--figures-dir`; defaults point to the project input and output locations.

The notebook profiles `PCTPELL_DCS`, `PCTFLOAN_DCS`, the full `UGDS_*`
partition, `UGNONDS`, `D150_4`, `OPENADMP`, and `DISTANCEONLY`, alongside
enrollment, age, part-time, admissions, and other aid measures. It reports the
all-sector associate-predominant, bachelor's-or-higher comparison group
separately by control type. Among institutions with reported `C150_4`, that
group includes 136 public bachelor's-granting community colleges, 69 private
nonprofit institutions, and 40 private for-profit institutions, for 245 total.
Private institutions are labeled by control type and are not called community
colleges.

The student-population figures are
`figures/part3_student_population.png` (all-sector comparison) and
`figures/part3_student_population_public_ccb.png` (public community colleges).
The Phase 1 readiness decision is to pause before modeling until historically
aligned baseline predictors from `MERGED2019_20_PP.csv` can be joined to the
`C150_4` outcome cohort. Current student-population measures are later
descriptive context, not valid baseline predictors for that outcome.

## Post series

See the [post series index](docs/posts/README.md).
