import json
import re
from pathlib import Path

import pandas as pd


def _notebook_output_text(notebook: dict) -> str:
    parts: list[str] = []
    for cell in notebook.get("cells", []):
        for output in cell.get("outputs", []):
            if "text" in output:
                text = output["text"]
                parts.append("".join(text) if isinstance(text, list) else str(text))
            for mime, value in output.get("data", {}).items():
                if mime.startswith("text/"):
                    parts.append("".join(value) if isinstance(value, list) else str(value))
    return "\n".join(parts)


def test_all_notebooks_are_valid_and_contain_no_unitid_values_or_instnm_column() -> None:
    root = Path(__file__).resolve().parents[1]
    notebooks = sorted((root / "notebooks").glob("*.ipynb"))
    assert {nb.name for nb in notebooks} >= {
        "scorecard_eda.ipynb",
        "part2_automl_audit.ipynb",
        "part3_error_slices_and_archetypes.ipynb",
    }

    metadata_path = root / "data/processed/part2_descriptive_metadata.csv"
    frozen_unitids: set[str] = set()
    if metadata_path.is_file():
        unitid_series = pd.read_csv(metadata_path, usecols=["UNITID"])["UNITID"]
        frozen_unitids = set(unitid_series.astype(str))

    for nb_path in notebooks:
        notebook = json.loads(nb_path.read_text(encoding="utf-8"))
        assert notebook.get("nbformat") == 4, f"{nb_path.name} must be nbformat v4"
        output_text = _notebook_output_text(notebook)

        assert "INSTNM" not in output_text, (
            f"{nb_path.name} outputs must not reference or display INSTNM"
        )
        if frozen_unitids:
            six_digit_tokens = set(re.findall(r"\b\d{6}\b", output_text))
            leaked_ids = sorted(six_digit_tokens & frozen_unitids)
            assert not leaked_ids, (
                f"{nb_path.name} outputs contain frozen UNITID values: {leaked_ids[:5]}"
            )


def test_part2_and_part3_notebooks_have_saved_outputs_and_no_unitid_in_source() -> None:
    root = Path(__file__).resolve().parents[1]
    for name in ("part2_automl_audit.ipynb", "part3_error_slices_and_archetypes.ipynb"):
        nb_path = root / "notebooks" / name
        notebook = json.loads(nb_path.read_text(encoding="utf-8"))
        code_cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
        assert code_cells, f"{name} must contain code cells"
        assert all(c.get("outputs") for c in code_cells), (
            f"{name} code cells must have executed outputs saved"
        )
        for cell in code_cells:
            source = "".join(cell["source"])
            assert "INSTNM" not in source, f"{name} must not load INSTNM"
            assert "UNITID" not in source, f"{name} must not load UNITID"
            assert "oof_predictions.parquet" not in source, (
                f"{name} must read only frozen aggregate CSVs"
            )
