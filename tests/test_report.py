from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from msa import charts, constants, report


@pytest.fixture()
def study() -> report.Study:
    rng = np.random.default_rng(7)
    rows = [{"part": f"P{p}", "operator": o, "trial": str(t), "value": 10 + 0.4 * p + 0.03 * (o == "B")
             + rng.normal(0, 0.05)} for p in range(1, 11) for o in "ABC" for t in (1, 2, 3)]
    return report.Study(pd.DataFrame(rows), "mm", "test", charts.GageInfo("G-01", "2026-12-23", "QA"), tolerance=2.0)


def test_workbook_layout_and_constants(study: report.Study) -> None:
    wb = load_workbook(io.BytesIO(report.aiag_workbook(study)))
    assert wb.sheetnames == ["데이터 수집", "Gage R&R 보고서", "ANOVA 결과"]
    data = wb["데이터 수집"]
    # first reading of operator A, part P1, trial 1 sits under the header row
    first = study.s[(study.s["operator"] == "A") & (study.s["part"] == "P1") & (study.s["trial"] == "1")]
    assert data["B9"].value == pytest.approx(float(first["value"].iloc[0]))
    rep = wb["Gage R&R 보고서"]
    values = {rep[f"A{r}"].value: rep[f"B{r}"].value for r in range(5, 12)}
    assert values["K1 = 1/d2(3)"] == pytest.approx(constants.k1(3))
    assert values["K2 = 1/d2*(3,1)"] == pytest.approx(constants.k2(3))
    assert values["K3 = 1/d2*(10,1)"] == pytest.approx(constants.k3(10))
    assert values["공차 (USL − LSL)"] == 2.0


def test_workbook_cells_are_formulas_with_plain_references(study: report.Study) -> None:
    wb = load_workbook(io.BytesIO(report.aiag_workbook(study)))
    rep = wb["Gage R&R 보고서"]
    formulas = [rep[f"B{r}"].value for r in range(15, 20)]
    assert all(isinstance(f, str) and f.startswith("=") for f in formulas)
    assert "'데이터 수집'!$B$" in formulas[0]   # EV = R-bar x K1 points at the data sheet
    assert not wb.defined_names              # plain references only
    assert rep["B21"].value.startswith("=IF(") and "SQRT(2)" in rep["B21"].value


def test_sub_replaces_whole_tokens_only() -> None:
    refs = {"EV": "$B$1", "TV": "$B$2", "RP": "$B$3"}
    assert report._sub("=SQRT(EV^2)/TV", refs) == "=SQRT($B$1^2)/$B$2"
    assert report._sub("=RBAR*K1", refs) == "=RBAR*K1"
    assert report._sub(3.5, refs) == 3.5


def test_pdf_without_image_and_comments(study: report.Study) -> None:
    pdf = report.pdf_report(study, None)
    assert pdf.startswith(b"%PDF")
    text = " ".join(report.comments(study, study.anova()))
    assert "%연구 변동" in text and "%공차" in text


def test_p_value_format() -> None:
    assert report._p(3.05e-22) == "0.000"
    assert report._p(0.04321) == "0.043"
    assert report._p(float("nan")) == ""
