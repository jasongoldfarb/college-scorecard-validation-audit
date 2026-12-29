# Public post series

This index tracks the three-part College Scorecard AutoML exploration, scheduled
for consecutive publication from Mon, Dec 28 through Wed, Dec 30, 2026.

See the [three-part master plan](./automl-scorecard-master-plan.md).

| Series placement | Post | Status | Local file |
|---|---|---|---|
| 1 (Mon, Dec 28, 2026) | Scorecard project introduction | Published on LinkedIn ([live post](https://lnkd.in/p/gPkhScnf)) with two-slide PDF ([carousel](./post_01_scorecard_project_intro_carousel.pdf)); descriptive findings only, no model results | [post_01_scorecard_project_intro_final.md](./post_01_scorecard_project_intro_final.md) |
| 2 (Tue, Dec 29, 2026) | Full Quantitative Audit | Published on LinkedIn ([live post](https://lnkd.in/p/g7ndDh6D)) with two-slide PDF ([carousel](./post_02_baseline_vs_automl_carousel.pdf)); Gate 3 aggregate evaluation complete | [post_02_baseline_vs_automl_final.md](./post_02_baseline_vs_automl_final.md) |
| 3 (Wed, Dec 30, 2026) | The "So What?" | Final post copy and two-slide PDF ready ([carousel](./post_03_error_slices_and_archetypes_carousel.pdf)); Part 3 aggregate CSVs complete | [post_03_error_slices_and_archetypes_final.md](./post_03_error_slices_and_archetypes_final.md) |

## LinkedIn Cross-Link Comment Templates

### When Part 1 Goes Live
**First comment on Part 1:**
> College Scorecard repo: https://github.com/jasongoldfarb/college-scorecard-validation-audit
>
> EDA notebook: https://github.com/jasongoldfarb/college-scorecard-validation-audit/blob/main/notebooks/scorecard_eda.ipynb
>
> College Scorecard data and data dictionary: https://collegescorecard.ed.gov/data/

### When Part 2 Goes Live
**First comment on Part 2:**
> Missed Part 1? Start here for the EDA and Pell denominator flip: https://lnkd.in/p/gPkhScnf
>
> Part 2 evaluation tables and reproducible `--eval-only` code are in the repo: https://github.com/jasongoldfarb/college-scorecard-validation-audit
>
> Part 2 walkthrough notebook: https://github.com/jasongoldfarb/college-scorecard-validation-audit/blob/main/notebooks/part2_automl_audit.ipynb
>
> College Scorecard data and data dictionary: https://collegescorecard.ed.gov/data/
>
> Note: 50% is an illustrative cutoff (not a federal or policy standard), chosen as a simple benchmark to test how global thresholds behave across sectors.

**Follow-up comment back on Part 1:**
> Update: Part 2 is now live. Instead of missing public associate-predominant colleges, all three models flagged 100% of the ones clearing the 50% bar, and 5,000 paired bootstrap draws showed domain feature engineering didn't beat naive AutoML.
>
> Read Part 2 here: https://lnkd.in/p/g7ndDh6D

### When Part 3 Goes Live
**First comment on Part 3:**
> Catch up on the full 3-part audit:
> - Part 1 (EDA & data traps): https://lnkd.in/p/gPkhScnf
> - Part 2 (AutoML benchmark & paired bootstrap): https://lnkd.in/p/g7ndDh6D
>
> Part 3 aggregate tables and reproducible analysis code are in the repo: https://github.com/jasongoldfarb/college-scorecard-validation-audit
>
> Part 3 walkthrough notebook: https://github.com/jasongoldfarb/college-scorecard-validation-audit/blob/main/notebooks/part3_error_slices_and_archetypes.ipynb
>
> College Scorecard data and data dictionary: https://collegescorecard.ed.gov/data/

**Follow-up comment back on Part 2:**
> Update: Part 3 (the finale) is now live. Adding transfer-out rates (`TRANS_4`) flips 52 public associate-predominant colleges above the 50% bar, and exposes a 15x false positive gradient across Pell quartiles.
>
> Read Part 3 here: `[Link to Part 3]`

**Optional final comment back on Part 1:**
> The full 3-part series is now complete:
> • Part 2 (AutoML benchmark & 100% FPR): https://lnkd.in/p/g7ndDh6D
> • Part 3 (Transfer-out shift & Pell/open-admissions FPR gradient): `[Link to Part 3]`
