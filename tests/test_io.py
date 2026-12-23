from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pytest

from msa import io


def test_nist_gauge_shape_and_balance(nist: pd.DataFrame) -> None:
    assert len(nist) == 300
    assert sorted(nist["probe"].unique()) == [1, 281, 283, 2062, 2362]
    assert sorted(nist["wafer"].unique()) == [138, 139, 140, 141, 142]
    cells = nist.groupby(["run", "probe"]).size()
    assert (cells == 30).all()
    per_wafer_day = nist.groupby(["run", "probe", "wafer"]).size()
    assert (per_wafer_day == 6).all()
    assert nist[["avg", "sd"]].notna().all().all()


def test_nist_operator_confounded_with_run(nist: pd.DataFrame) -> None:
    tab = pd.crosstab(nist["run"], nist["op"])
    assert tab.loc[1, 1] == 123 and tab.loc[1, 2] == 27
    assert tab.loc[2, 1] == 33 and tab.loc[2, 2] == 117


def test_nist_bias_and_check_standard(nist_bias: pd.DataFrame, nist_check: pd.DataFrame) -> None:
    assert len(nist_bias) == 25
    assert len(nist_check) == 25
    assert (nist_check["probe"] == 2362).all()
    assert (nist_check["df"] == 5).all()


def test_plos_long_form(plos: pd.DataFrame) -> None:
    assert len(plos) == 42 * 3 * 3 * 3
    assert plos["value"].notna().all()
    images = plos.groupby("muscle")["image"].nunique().to_dict()
    assert images == {"VL": 15, "RF": 15, "FDI": 12}
    cells = plos.groupby(["measure", "image", "rater"]).size()
    assert (cells == 3).all()


def test_plos_first_value_matches_sheet(plos: pd.DataFrame) -> None:
    row = plos.query("image == 'VL1' and rater == 1 and trial == 1 and measure == 'thickness'")
    assert row["value"].item() == pytest.approx(1.212)


def test_plos_rater_sheets_vs_combined(plos: pd.DataFrame) -> None:
    """Per-rater sheets equal the combined sheet except Rater 2, RF11-RF15 (measure-major layout)."""
    mismatched = set()
    for rater in (1, 2, 3):
        sheet = io.read_plos_rater_sheet(rater)
        for (image, trial, measure), value in (
            plos[plos["rater"] == rater].set_index(["image", "trial", "measure"])["value"].items()
        ):
            unit = {"thickness": " (cm)", "area": " (cm2)", "echo": ""}[measure]
            if abs(sheet.at[f"USR-{image}", f"{measure}{trial}{unit}"] - value) > 1e-9:
                mismatched.add((rater, image))
    assert mismatched == {(2, f"RF{i}") for i in range(11, 16)}


def test_checksum_mismatch_raises(tmp_path: Path) -> None:
    src = io.raw_path("plos")
    dst = tmp_path / src.name
    shutil.copy(src, dst)
    with dst.open("ab") as fh:
        fh.write(b"x")
    with pytest.raises(io.ChecksumError):
        io.raw_path("plos", tmp_path)


def test_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        io.raw_path("mpc61", tmp_path)
