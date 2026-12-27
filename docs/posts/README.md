# Public post series

This index tracks the three-part College Scorecard AutoML exploration, scheduled
for consecutive publication from Mon, Dec 28 through Wed, Dec 30, 2026.

See the [three-part master plan](./automl-scorecard-master-plan.md).

| Series placement | Post | Status | Local file |
|---|---|---|---|
| 1 (Mon, Dec 28, 2026) | Scorecard project introduction | Final post copy and two-slide PDF ready ([carousel](./post_01_scorecard_project_intro_carousel.pdf)); descriptive findings only, no model results | [post_01_scorecard_project_intro_draft.md](./post_01_scorecard_project_intro_draft.md) |
| 2 (Tue, Dec 29, 2026) | Full Quantitative Audit | Final post copy and two-slide PDF ready ([carousel](./post_02_baseline_vs_automl_carousel.pdf)); Gate 3 aggregate evaluation complete | [post_02_baseline_vs_automl_draft.md](./post_02_baseline_vs_automl_draft.md) |
| 3 (Wed, Dec 30, 2026) | The "So What?" | Final post copy and two-slide PDF ready ([carousel](./post_03_error_slices_and_archetypes_carousel.pdf)); Part 3 aggregate CSVs complete | [post_03_error_slices_and_archetypes_draft.md](./post_03_error_slices_and_archetypes_draft.md) |

## LinkedIn Cross-Link Comment Templates

### When Part 1 Goes Live
**First comment on Part 1:**
> Code, frozen EDA outputs, and methodology notes for this 3-part audit are in the repo here: https://github.com/jasongoldfarb/college-scorecard-validation-audit
>
> EDA notebook: https://github.com/jasongoldfarb/college-scorecard-validation-audit/blob/main/notebooks/scorecard_eda.ipynb
>
> College Scorecard data and data dictionary: https://collegescorecard.ed.gov/data/

### When Part 2 Goes Live
**First comment on Part 2:**
> Missed Part 1? Start here for the EDA and Pell denominator flip: `[Link to Part 1]`
>
> Full Stage 3 evaluation tables (`stage3_metric_summary.csv`, `stage3_paired_differences.csv`, `stage3_matched_thresholds.csv`, `stage3_rank_sensitivity.csv`) and reproducible `--eval-only` code are in the repo: https://github.com/jasongoldfarb/college-scorecard-validation-audit
>
> Part 2 walkthrough notebook: https://github.com/jasongoldfarb/college-scorecard-validation-audit/blob/main/notebooks/part2_automl_audit.ipynb
>
> College Scorecard data and data dictionary: https://collegescorecard.ed.gov/data/
>
> Note: 50% is an illustrative benchmark, not a federal standard, chosen because it is the kind of round global cutoff teams often reach for when framing binary risk models.

**Follow-up comment back on Part 1:**
> Update: Part 2 is now live. Instead of missing public associate-predominant colleges, all three models flagged 100% of the ones clearing the 50% bar, and 5,000 paired bootstrap draws showed domain feature engineering didn't beat naive AutoML.
>
> Read Part 2 here: `[Link to Part 2]`

### When Part 3 Goes Live
**First comment on Part 3:**
> Catch up on the full 3-part audit:
> • Part 1 (EDA & data traps): `[Link to Part 1]`
> • Part 2 (AutoML benchmark & paired bootstrap): `[Link to Part 2]`
>
> All frozen aggregate tables (`post3_transfer_context.csv`, `post3_error_slices.csv`, `post3_model_disagreement.csv`, `post3_archetypes.csv`) and reproducible code are here: https://github.com/jasongoldfarb/college-scorecard-validation-audit
>
> Part 3 walkthrough notebook: https://github.com/jasongoldfarb/college-scorecard-validation-audit/blob/main/notebooks/part3_error_slices_and_archetypes.ipynb

**Follow-up comment back on Part 2:**
> Update: Part 3 (the finale) is now live. Adding transfer-out rates (`TRANS_4`) flips 52 public associate-predominant colleges above the 50% bar, and exposes a 15x false positive gradient across Pell quartiles.
>
> Read Part 3 here: `[Link to Part 3]`

**Optional final comment back on Part 1:**
> The full 3-part series is now complete:
> • Part 2 (AutoML benchmark & 100% FPR): `[Link to Part 2]`
> • Part 3 (Transfer-out shift & Pell/open-admissions FPR gradient): `[Link to Part 3]`
