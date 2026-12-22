# Project Context: automl-scorecard-audit

## Repository Layout
- Source code: `src/scorecard_audit/` (e.g., `part2_stage3.py`)
- Tests: `tests/` (e.g., `test_part2_stage3.py`)
- Configs: `configs/part2_evaluation.json`
- Processed artifacts: `data/processed/` (`oof_predictions.parquet`, `stage3_*.csv`, `stage3_run_metadata.json`)
- Models: `AutogluonModels/` (do not modify unless explicitly requested)
- Docs & planning: `README.md`, `docs/posts/automl-scorecard-master-plan.md`

## Environment & Tooling
- Python virtual environment: `.venv` (use `.venv/bin/python -m pytest` if not activated in the current shell).
- Dependency and lockfile management: `uv`. Always verify with `uv lock --check` after any dependency or `pyproject.toml` change.
- Running `scorecard-stage3 --eval-only` regenerates Gate 3 aggregate tables from frozen `data/processed/oof_predictions.parquet` without retraining, but still requires `autogluon.tabular` from the `model` extra for metadata logging.

## Verification Commands
Run these checks before finishing any code or doc change:
1. `.venv/bin/python -m pytest`
2. `scorecard-stage3 --eval-only` (only when modifying Stage 3 evaluation logic)
3. `uv lock --check`
4. `git diff --check`

## Analysis & Reporting Rules
- **No named institutions:** Never name or call out individual schools/institutions in code, comments, tests, CSV outputs, tables, or documentation. Keep all reporting aggregated by sector/group or anonymized institutional archetypes.
- **Schema stability:** Do not rename existing CSV columns or change `boundary_tie_count` / `stage3_rank_sensitivity.csv` semantics unless explicitly asked.
- **Scoped diffs:** Keep edits focused on the requested task. Leave unrelated files (especially `data/processed/`, `AutogluonModels/`, `uv.lock`, and `docs/posts/automl-scorecard-master-plan.md`) untouched unless instructed.
- **Plan before large edits:** For multi-file or milestone changes (such as Part 3 work), summarize the plan and wait for approval before modifying files.