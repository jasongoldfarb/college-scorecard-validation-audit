import csv
import sys
import zipfile
from io import StringIO
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scorecard_audit.eda.report import (
    EdaReportConfig,
    ReportOutputs,
    analyze_populations,
    load_anchor_frame,
    main,
)


def _write_archive_csv(
    archive: zipfile.ZipFile,
    filename: str,
    header: list[str],
    rows: list[list[str]],
) -> None:
    buffer = StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(header)
    writer.writerows(rows)
    archive.writestr(filename, buffer.getvalue())


def test_load_anchor_frame_reads_selected_fields_and_parses_numeric_columns(
    tmp_path: Path,
) -> None:
    archive_path = tmp_path / "scorecard.zip"
    columns = [
        "UNITID",
        "CURROPER",
        "MAIN",
        "PREDDEG",
        "HIGHDEG",
        "CONTROL",
        "STABBR",
        "C150_4",
        "C150_4_POOLED",
        "POOLYRS",
        "PCTPELL",
        "PCTFLOAN",
    ]
    with zipfile.ZipFile(archive_path, "w") as archive:
        _write_archive_csv(
            archive,
            "MERGED2025_26_PP.csv",
            columns,
            [["100", "1", "1", "3", "4", "1", "IL", "0.55", "0.52", "4", "PS", "NA"]],
        )

    config = EdaReportConfig(
        archive_path=archive_path,
        dictionary_path=tmp_path / "dictionary.xlsx",
        processed_dir=tmp_path / "processed",
        figures_dir=tmp_path / "figures",
    )
    frame = load_anchor_frame(config)

    assert frame.loc[0, "C150_4_numeric"] == 0.55
    assert frame.loc[0, "PREDDEG_numeric"] == 3
    assert frame.loc[0, "PCTPELL"] == "PS"
    assert frame.loc[0, "PCTFLOAN"] == "NA"


def test_analyze_populations_preserves_scope_counts_and_outcome_measures() -> None:
    frame = pd.DataFrame(
        {
            "UNITID": ["100", "200", "300"],
            "CURROPER": ["1", "1", "1"],
            "MAIN": ["1", "1", "1"],
            "PREDDEG_numeric": [3, 2, 2],
            "HIGHDEG_numeric": [4, 3, 2],
            "CONTROL": ["1", "1", "2"],
            "C150_4": ["0.55", "0.35", "PS"],
            "C150_4_numeric": [0.55, 0.35, float("nan")],
            "C150_4_POOLED": ["0.52", "0.32", "NA"],
            "C150_4_POOLED_numeric": [0.52, 0.32, float("nan")],
        }
    )

    analysis = analyze_populations(frame)

    core_eligible, core_reported = analysis.masks["Core four-year"]
    boundary_eligible, boundary_reported = analysis.masks[
        "Associate-predominant, bachelor's+ institutions (all sectors)"
    ]
    assert int(core_eligible.sum()) == 1
    assert int(core_reported.sum()) == 1
    assert int(boundary_eligible.sum()) == 1
    assert int(boundary_reported.sum()) == 1
    assert set(analysis.measure_comparison["measure"]) == {
        "C150_4",
        "C150_4_POOLED",
    }


def test_main_forwards_cli_paths_and_reports_generated_outputs(
    monkeypatch, tmp_path: Path, capsys
) -> None:
    defaults = EdaReportConfig(
        archive_path=tmp_path / "default.zip",
        dictionary_path=tmp_path / "default.xlsx",
        processed_dir=tmp_path / "default-processed",
        figures_dir=tmp_path / "default-figures",
    )
    outputs = ReportOutputs(
        csv_files=(tmp_path / "processed" / "summary.csv",),
        figure_files=(tmp_path / "figures" / "summary.png",),
    )
    received: list[EdaReportConfig] = []
    monkeypatch.setattr(
        "scorecard_audit.eda.report.default_report_config", lambda: defaults
    )
    monkeypatch.setattr(
        "scorecard_audit.eda.report.run_eda_report",
        lambda config: received.append(config) or outputs,
    )

    result = main(
        [
            "--archive",
            str(tmp_path / "input.zip"),
            "--dictionary",
            str(tmp_path / "input.xlsx"),
            "--output-dir",
            str(tmp_path / "processed"),
            "--figures-dir",
            str(tmp_path / "figures"),
        ]
    )

    assert result == 0
    assert received == [
        EdaReportConfig(
            archive_path=tmp_path / "input.zip",
            dictionary_path=tmp_path / "input.xlsx",
            processed_dir=tmp_path / "processed",
            figures_dir=tmp_path / "figures",
        )
    ]
    assert str(outputs.csv_files[0]) in capsys.readouterr().out
