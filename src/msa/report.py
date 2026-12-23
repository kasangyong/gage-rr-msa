"""Deliverables of a crossed Gage R&R study: an AIAG-form Excel workbook and a PDF report.

The workbook follows the layout of the AIAG MSA (4th ed.) "Gage Repeatability and Reproducibility Data
Collection Sheet" and "Gage R&R Report" (average-and-range method). Every derived cell is an Excel formula,
so the sheet recalculates when readings are edited; K1, K2, K3, D3, D4 are written as numbers computed from
d2/d3 (msa.constants) because they depend only on the study size.

The PDF follows the Minitab Gage R&R (ANOVA) report: header with gage info, verdict, six-pack, then the
ANOVA, variance component and gage evaluation tables.
"""

from __future__ import annotations

import html
import io
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.worksheet import Worksheet

from msa import charts, constants, crossed

FONT_DIR = Path(__file__).resolve().parents[2] / "assets" / "fonts"
KO_SOURCE = {"Total Gage R&R": "총 Gage R&R", "Repeatability": "  반복성", "Reproducibility": "  재현성",
             "Operator": "    측정자", "Operator*Part": "    측정자*부품", "Part-To-Part": "부품 간",
             "Total Variation": "총 변동"}
KO_ANOVA = {"Part": "부품", "Operator": "측정자", "Part * Operator": "부품 * 측정자", "Repeatability": "반복성",
            "Total": "총계"}


@dataclass(frozen=True)
class Study:
    """A balanced crossed study ready for the deliverables."""

    s: pd.DataFrame                # part, operator, trial, value
    unit: str
    title: str
    info: charts.GageInfo
    tolerance: float | None = None
    alpha: float = 0.05
    mult: float = 6.0

    @property
    def parts(self) -> list[object]:
        return charts.sorted_parts(self.s)

    @property
    def operators(self) -> list[object]:
        return sorted(self.s["operator"].unique())

    @property
    def trials(self) -> list[object]:
        return sorted(self.s["trial"].unique(), key=charts._part_key)

    def anova(self) -> crossed.GageRR:
        ms = crossed.sums_of_squares(self.s, "part", "operator", "value")
        return crossed.gage_rr_from_ms(ms, alpha_remove=self.alpha, tolerance=self.tolerance,
                                       study_var_mult=self.mult)

    def xbar_r(self) -> crossed.XbarR:
        return crossed.gage_rr_xbar_r(self.s)


# ============================================================================ Excel (AIAG form)
THIN = Side(style="thin", color="808080")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)
HEAD_FILL = PatternFill("solid", fgColor="DCE3EE")
CALC_FILL = PatternFill("solid", fgColor="F2F2F2")
KEY_FILL = PatternFill("solid", fgColor="FFF2CC")
BOLD = Font(bold=True)
TITLE = Font(bold=True, size=14)
CENTER = Alignment(horizontal="center", vertical="center")
NUM = "0.0000"


def _num(v: object) -> float:
    """pandas scalar lookup as float (pandas-stubs types .loc results as a wide union)."""
    return float(np.asarray(v, dtype=float))


def _cell(ws: Worksheet, ref: str, value: object, *, bold: bool = False, fill: PatternFill | None = None,
          fmt: str | None = None, box: bool = True, align: Alignment | None = None) -> None:
    c = ws[ref]
    c.value = value
    if bold:
        c.font = BOLD
    if fill is not None:
        c.fill = fill
    if fmt:
        c.number_format = fmt
    if box:
        c.border = BOX
    if align is not None:
        c.alignment = align


def _sub(formula: object, refs: dict[str, str]) -> object:
    """Replace NAME tokens in a formula by absolute cell references (plain references, no defined names)."""
    if not isinstance(formula, str) or not formula.startswith("="):
        return formula
    for name in sorted(refs, key=len, reverse=True):
        formula = re.sub(rf"\b{name}\b", refs[name], formula)
    return formula


def aiag_workbook(st: Study) -> bytes:
    """AIAG average-and-range data collection sheet and report as an .xlsx (formulas, not pasted values)."""
    parts, ops, trials = st.parts, st.operators, st.trials
    p, o, r = len(parts), len(ops), len(trials)
    wb = Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "데이터 수집"
    last_part_col = get_column_letter(1 + p)
    avg_col = get_column_letter(2 + p)

    ws["A1"] = "Gage 반복성 및 재현성 데이터 수집 시트 (AIAG 평균-범위법)"
    ws["A1"].font = TITLE
    for i, (k, v) in enumerate([("게이지 이름", st.info.gage_name), ("연구 날짜", st.info.date),
                                ("작성자", st.info.reported_by), ("단위", st.unit),
                                ("공차", st.tolerance if st.tolerance else "")], start=2):
        ws[f"A{i}"], ws[f"B{i}"] = k, v
        ws[f"A{i}"].font = BOLD
    head = 8
    _cell(ws, f"A{head}", "측정자 / 반복", bold=True, fill=HEAD_FILL, align=CENTER)
    for j, part in enumerate(parts):
        _cell(ws, f"{get_column_letter(2 + j)}{head}", str(part), bold=True, fill=HEAD_FILL, align=CENTER)
    _cell(ws, f"{avg_col}{head}", "평균", bold=True, fill=HEAD_FILL, align=CENTER)

    cells = st.s.set_index(["operator", "part", "trial"])["value"]
    row = head + 1
    op_avg_rows: list[int] = []
    op_rng_rows: list[int] = []
    for op in ops:
        first = row
        for t in trials:
            _cell(ws, f"A{row}", f"{op}  {t}회", bold=True)
            for j, part in enumerate(parts):
                v = _num(cells.loc[(op, part, t)])  # type: ignore[index]
                _cell(ws, f"{get_column_letter(2 + j)}{row}", v, fmt=NUM)
            _cell(ws, f"{avg_col}{row}", f"=AVERAGE(B{row}:{last_part_col}{row})", fmt=NUM, fill=CALC_FILL)
            row += 1
        last = row - 1
        _cell(ws, f"A{row}", f"{op}  평균", bold=True, fill=CALC_FILL)
        for j in range(p):
            col = get_column_letter(2 + j)
            _cell(ws, f"{col}{row}", f"=AVERAGE({col}{first}:{col}{last})", fmt=NUM, fill=CALC_FILL)
        _cell(ws, f"{avg_col}{row}", f"=AVERAGE(B{row}:{last_part_col}{row})", fmt=NUM, fill=KEY_FILL, bold=True)
        op_avg_rows.append(row)
        row += 1
        _cell(ws, f"A{row}", f"{op}  범위", bold=True, fill=CALC_FILL)
        for j in range(p):
            col = get_column_letter(2 + j)
            _cell(ws, f"{col}{row}", f"=MAX({col}{first}:{col}{last})-MIN({col}{first}:{col}{last})", fmt=NUM,
                  fill=CALC_FILL)
        _cell(ws, f"{avg_col}{row}", f"=AVERAGE(B{row}:{last_part_col}{row})", fmt=NUM, fill=KEY_FILL, bold=True)
        op_rng_rows.append(row)
        row += 2

    part_avg_row = row
    _cell(ws, f"A{row}", "부품 평균", bold=True, fill=CALC_FILL)
    for j in range(p):
        col = get_column_letter(2 + j)
        avg_refs = ",".join(f"{col}{rr}" for rr in op_avg_rows)
        _cell(ws, f"{col}{row}", f"=AVERAGE({avg_refs})", fmt=NUM, fill=CALC_FILL)
    _cell(ws, f"{avg_col}{row}", f"=AVERAGE(B{row}:{last_part_col}{row})", fmt=NUM, fill=KEY_FILL, bold=True)

    # summary block with names used by the report sheet
    d2r, d3r = constants.d2(r), constants.d3(r)
    summary = [
        ("R̄ (범위 평균)", "=AVERAGE(" + ",".join(f"{avg_col}{rr}" for rr in op_rng_rows) + ")", "RBAR"),
        ("X̄ DIFF (측정자 평균 최대-최소)",
         "=MAX(" + ",".join(f"{avg_col}{rr}" for rr in op_avg_rows) + ")-MIN("
         + ",".join(f"{avg_col}{rr}" for rr in op_avg_rows) + ")", "XDIFF"),
        ("Rp (부품 평균 최대-최소)", f"=MAX(B{part_avg_row}:{last_part_col}{part_avg_row})"
         f"-MIN(B{part_avg_row}:{last_part_col}{part_avg_row})", "RP"),
        (f"D4 (반복 {r}회)", 1 + 3 * d3r / d2r, "D4"),
        (f"D3 (반복 {r}회)", max(0.0, 1 - 3 * d3r / d2r), "D3"),
        ("UCL_R = R̄ × D4", "=RBAR*D4", "UCLR"),
        ("LCL_R = R̄ × D3", "=RBAR*D3", "LCLR"),
        ("UCL_R을 넘는 범위 개수",
         "=" + "+".join(f'COUNTIF(B{rr}:{last_part_col}{rr},">"&UCLR)' for rr in op_rng_rows), "NOUT"),
    ]
    row = part_avg_row + 2
    refs: dict[str, str] = {}
    for label, value, name in summary:
        _cell(ws, f"A{row}", label, bold=True)
        _cell(ws, f"B{row}", _sub(value, refs), fmt="0" if name == "NOUT" else NUM, fill=KEY_FILL)
        refs[name] = f"$B${row}"
        row += 1
    ws[f"A{row + 1}"] = ("범위가 UCL_R을 넘는 칸은 측정 실수나 특이 부품일 수 있으니 원인을 확인하고, 다시 측정하거나 "
                         "제외한 뒤 계산합니다 (AIAG 4판).")
    ws.column_dimensions["A"].width = 30
    for j in range(p + 1):
        ws.column_dimensions[get_column_letter(2 + j)].width = 10
    ws.freeze_panes = f"B{head + 1}"

    _aiag_report_sheet(wb, st, p, o, r, {k: f"'데이터 수집'!{v}" for k, v in refs.items()})
    _anova_sheet(wb, st)
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _aiag_report_sheet(wb: Workbook, st: Study, p: int, o: int, r: int, refs: dict[str, str]) -> None:
    ws = wb.create_sheet("Gage R&R 보고서")
    ws["A1"] = "Gage 반복성 및 재현성 보고서 (AIAG 평균-범위법)"
    ws["A1"].font = TITLE
    ws["A2"] = f"게이지: {st.info.gage_name}   날짜: {st.info.date}   작성자: {st.info.reported_by}"
    consts = [("부품 수 n", p, "N_PARTS", "0"), ("측정자 수 m", o, "N_OPS", "0"), ("반복 수 r", r, "N_TRIALS", "0"),
              (f"K1 = 1/d2({r})", constants.k1(r), "K1", NUM), (f"K2 = 1/d2*({o},1)", constants.k2(o), "K2", NUM),
              (f"K3 = 1/d2*({p},1)", constants.k3(p), "K3", NUM),
              ("공차 (USL − LSL)", st.tolerance if st.tolerance else "", "TOL", NUM)]
    _cell(ws, "A4", "상수", bold=True, fill=HEAD_FILL)
    _cell(ws, "B4", "값", bold=True, fill=HEAD_FILL)
    row = 5
    for label, value, name, fmt in consts:
        _cell(ws, f"A{row}", label)
        _cell(ws, f"B{row}", value, fmt=fmt)
        refs[name] = f"$B${row}"
        row += 1
    ws[f"A{row}"] = "K 상수는 d2·d2*를 수치 적분으로 구한 값입니다 (AIAG 표의 반올림 값과 셋째 자리에서 다를 수 있음)."
    ws[f"A{row}"].font = Font(italic=True, size=9, color="555555")

    row += 2
    head = row
    for j, h in enumerate(["측정 단위 분석", "값 (σ)", "% 총 변동 (TV)", "% 공차"]):
        _cell(ws, f"{get_column_letter(1 + j)}{head}", h, bold=True, fill=HEAD_FILL, align=CENTER)
    lines = [
        ("반복성 · 장비 변동 EV = R̄ × K1", "=RBAR*K1", "EV"),
        ("재현성 · 측정자 변동 AV = √((X̄DIFF×K2)² − EV²/(n·r))",
         "=SQRT(MAX((XDIFF*K2)^2-EV^2/(N_PARTS*N_TRIALS),0))", "AV"),
        ("반복성 및 재현성 GRR = √(EV² + AV²)", "=SQRT(EV^2+AV^2)", "GRR"),
        ("부품 변동 PV = Rp × K3", "=RP*K3", "PV"),
        ("총 변동 TV = √(GRR² + PV²)", "=SQRT(GRR^2+PV^2)", "TV"),
    ]
    row = head + 1
    for label, formula, name in lines:
        _cell(ws, f"A{row}", label)
        _cell(ws, f"B{row}", _sub(formula, refs), fmt=NUM, fill=CALC_FILL)
        refs[name] = f"$B${row}"
        row += 1
    row = head + 1
    for _ in lines[:-1]:
        _cell(ws, f"C{row}", _sub(f"=100*B{row}/TV", refs), fmt="0.0", fill=CALC_FILL)
        _cell(ws, f"D{row}", _sub(f'=IF(TOL="","",100*B{row}/(TOL/6))', refs), fmt="0.0", fill=CALC_FILL)
        row += 1
    row += 2
    _cell(ws, f"A{row}", "구별 범주 수 ndc = ⌊√2 × PV/GRR⌋", bold=True)
    _cell(ws, f"B{row}", _sub("=IF(GRR>0,ROUNDDOWN(SQRT(2)*PV/GRR,0),0)", refs), fmt="0", fill=KEY_FILL, bold=True)
    row += 1
    _cell(ws, f"A{row}", "%GRR (총 변동 대비)", bold=True)
    _cell(ws, f"B{row}", _sub("=100*GRR/TV", refs), fmt="0.0", fill=KEY_FILL, bold=True)
    pct_ref = f"B{row}"
    row += 1
    _cell(ws, f"A{row}", "판정 (10% 미만 양호 · 10~30% 조건부 · 30% 초과 부적합)", bold=True)
    _cell(ws, f"B{row}", f'=IF({pct_ref}<10,"양호",IF({pct_ref}<=30,"조건부","부적합"))', fill=KEY_FILL, bold=True)
    row += 2
    notes = [
        "계산식은 AIAG MSA 4판 평균-범위법을 따릅니다. 이 방법은 측정자 × 부품 교호작용을 따로 추정하지 못합니다.",
        "교호작용이 있을 수 있으면 'ANOVA 결과' 시트(ANOVA 방법)를 우선합니다.",
        "%공차는 6σ 기준(공차/6으로 나눔)입니다. 공차 칸이 비어 있으면 계산하지 않습니다.",
    ]
    for n in notes:
        ws[f"A{row}"] = n
        ws[f"A{row}"].font = Font(size=9, color="555555")
        row += 1
    ws.column_dimensions["A"].width = 58
    for c in "BCD":
        ws.column_dimensions[c].width = 16


def _anova_sheet(wb: Workbook, st: Study) -> None:
    """Static ANOVA-method results (same numbers as the dashboard and PDF)."""
    g = st.anova()
    ws = wb.create_sheet("ANOVA 결과")
    ws["A1"] = "Gage R&R 연구 - ANOVA 방법 (값 붙여넣기, 수식 아님)"
    ws["A1"].font = TITLE
    row = 3
    tables = [("교호작용이 있는 이원 분산 분석표", _anova_rows(g.anova_full))]
    if g.anova_reduced is not None:
        tables.append(("교호작용이 없는 이원 분산 분석표", _anova_rows(g.anova_reduced)))
    tables.append(("Gage R&R 분산 성분", _varcomp_rows(g)))
    tables.append((f"Gage 평가 (연구 변동 = {st.mult:g} × SD)", _evaluation_rows(g, st.mult)))
    for title, (header, rows) in tables:
        ws[f"A{row}"] = title
        ws[f"A{row}"].font = BOLD
        row += 1
        for j, h in enumerate(header):
            _cell(ws, f"{get_column_letter(1 + j)}{row}", h, bold=True, fill=HEAD_FILL, align=CENTER)
        row += 1
        for vals in rows:
            for j, v in enumerate(vals):
                _cell(ws, f"{get_column_letter(1 + j)}{row}", v, fmt=None if j == 0 else "General")
            row += 1
        row += 1
    ws[f"A{row}"] = f"구별 범주 수 = {g.ndc}"
    ws[f"A{row}"].font = BOLD
    ws.column_dimensions["A"].width = 22
    for c in "BCDEFG":
        ws.column_dimensions[c].width = 15


def _r(v: float, sig: int = 5) -> float | str:
    return "" if v is None or (isinstance(v, float) and np.isnan(v)) else float(f"{v:.{sig}g}")


def _p(v: object) -> str:
    """P value as Minitab prints it: three decimals (0.000 when smaller)."""
    f = _num(v)
    return "" if np.isnan(f) else f"{f:.3f}"


def _anova_rows(t: pd.DataFrame) -> tuple[list[str], list[list[object]]]:
    rows = []
    for name, rr in t.iterrows():
        rows.append([KO_ANOVA.get(str(name), str(name)), int(rr["df"]), _r(rr["ss"]), _r(rr.get("ms", np.nan)),
                     _r(rr.get("F", np.nan), 4), _p(rr.get("p", np.nan))])
    return ["출처", "DF", "SS", "MS", "F", "P"], rows


def _varcomp_rows(g: crossed.GageRR) -> tuple[list[str], list[list[object]]]:
    rows: list[list[object]] = [[KO_SOURCE.get(str(n), str(n)), _r(v["varcomp"]), round(_num(v["pct_contribution"]), 2)]
                                for n, v in g.varcomp.iterrows()]
    return ["출처", "분산 성분", "%기여 (분산 성분의)"], rows


def _evaluation_rows(g: crossed.GageRR, mult: float) -> tuple[list[str], list[list[object]]]:
    has_tol = "pct_tolerance" in g.evaluation
    header = ["출처", "표준 편차 (SD)", f"연구 변동 ({mult:g} × SD)", "%연구 변동 (%SV)"]
    if has_tol:
        header.append("%공차 (SV/Toler)")
    rows = []
    for n, v in g.evaluation.iterrows():
        line: list[object] = [KO_SOURCE.get(str(n), str(n)), _r(v["sd"]), _r(v["study_var"]),
                              round(_num(v["pct_study_var"]), 2)]
        if has_tol:
            line.append(round(_num(v["pct_tolerance"]), 2))
        rows.append(line)
    return header, rows


# ============================================================================ PDF (Minitab-style report)
def _register_fonts() -> tuple[str, str]:
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    reg, bold = FONT_DIR / "Pretendard-Regular.ttf", FONT_DIR / "Pretendard-Bold.ttf"
    if "Pretendard" not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont("Pretendard", str(reg)))
        pdfmetrics.registerFont(TTFont("Pretendard-Bold", str(bold)))
        from reportlab.lib.fonts import addMapping
        addMapping("Pretendard", 0, 0, "Pretendard")
        addMapping("Pretendard", 1, 0, "Pretendard-Bold")
    return "Pretendard", "Pretendard-Bold"


def comments(st: Study, g: crossed.GageRR) -> list[str]:
    """Plain-language findings for the report, derived from the numbers only."""
    ev, vc = g.evaluation, g.varcomp
    pct_sv = _num(ev.loc["Total Gage R&R", "pct_study_var"])
    v_grr = _num(vc.loc["Total Gage R&R", "varcomp"])
    share_repro = _num(vc.loc["Reproducibility", "varcomp"]) / v_grr if v_grr > 0 else 0.0
    word = {"good": "양호", "marginal": "조건부 사용 가능", "bad": "부적합"}[charts.level(pct_sv)]
    out = [f"%연구 변동 {pct_sv:.1f}%, 구별 범주 수 {g.ndc}: 측정 시스템은 {word}입니다 "
           "(AIAG: 10% 미만 양호, 10~30% 조건부, 30% 초과 부적합, ndc 5 이상)."]
    if "pct_tolerance" in ev:
        pt = _num(ev.loc["Total Gage R&R", "pct_tolerance"])
        out.append(f"%공차 {pt:.1f}%: 합부 판정에 쓰는 게이지라면 이 값으로 판정합니다.")
    driver = "재현성(측정자 간 차이)" if share_repro > 0.5 else "반복성(같은 측정자가 다시 잴 때의 차이)"
    share = max(share_repro, 1 - share_repro) * 100
    out.append(f"측정 분산의 {share:.0f}%가 {driver}에서 옵니다. 개선은 이쪽부터 합니다.")
    p_int = _num(g.anova_full.loc["Part * Operator", "p"])
    out.append(f"부품 × 측정자 교호작용 p = {p_int:.3f}: α = {g.alpha_remove:g} 기준으로 "
               + ("모형에서 제거했습니다." if g.interaction_removed
                  else "모형에 남겼습니다. 측정자 차이가 부품마다 다릅니다."))
    out_r = charts.pct_outside_r(st.s)
    if out_r > 0:
        out.append(f"R 관리도에서 범위의 {out_r:.0f}%가 UCL 밖입니다. 해당 측정자·부품의 측정 방법을 확인합니다.")
    return out


def pdf_report(st: Study, sixpack_png: bytes | None) -> bytes:
    """Two-page A4 report. sixpack_png: the six-pack image (None writes the tables only, with a note)."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import Image, PageBreak, SimpleDocTemplate, Spacer, Table, TableStyle
    from reportlab.platypus import Paragraph as _Paragraph

    def Paragraph(text: str, style: ParagraphStyle) -> _Paragraph:  # noqa: N802 - escapes '&' and '<'
        return _Paragraph(html.escape(text, quote=False), style)


    reg, bold = _register_fonts()
    g, x = st.anova(), st.xbar_r()
    body = ParagraphStyle("body", fontName=reg, fontSize=9, leading=13)
    small = ParagraphStyle("small", parent=body, fontSize=7.5, leading=10, textColor=colors.HexColor("#555555"))
    h1 = ParagraphStyle("h1", fontName=bold, fontSize=15, leading=19, alignment=TA_CENTER, spaceAfter=6)
    h2 = ParagraphStyle("h2", fontName=bold, fontSize=10.5, leading=14, spaceBefore=8, spaceAfter=3)

    def table(header: list[str], rows: list[list[object]], widths: list[float] | None = None) -> Table:
        data = [header] + [[("" if v == "" else (f"{v:.5g}" if isinstance(v, float) else str(v))) for v in r]
                           for r in rows]
        t = Table(data, colWidths=widths, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("FONT", (0, 0), (-1, -1), reg, 8.2), ("FONT", (0, 0), (-1, 0), bold, 8.2),
            ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
            ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black), ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2), ("TOPPADDING", (0, 0), (-1, -1), 2.2),
        ]))
        return t

    pct_sv = _num(g.evaluation.loc["Total Gage R&R", "pct_study_var"])
    lv = charts.level(pct_sv)
    color, _, word = charts.STATUS[lv]
    info = st.info
    story: list[object] = [Paragraph(f"Gage R&R 연구 보고서 (ANOVA 방법): {st.title}", h1)]
    meta = [["게이지 이름", info.gage_name or "-", "작성자", info.reported_by or "-"],
            ["연구 날짜", info.date or "-", "공차", info.tolerance or "-"],
            ["단위", st.unit or "-", "기타", info.misc or "-"]]
    mt = Table(meta, colWidths=[22 * mm, 63 * mm, 18 * mm, 72 * mm], hAlign="LEFT")
    mt.setStyle(TableStyle([("FONT", (0, 0), (-1, -1), reg, 8.5), ("FONT", (0, 0), (0, -1), bold, 8.5),
                            ("FONT", (2, 0), (2, -1), bold, 8.5), ("BOX", (0, 0), (-1, -1), 0.6, colors.grey),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 2), ("TOPPADDING", (0, 0), (-1, -1), 2)]))
    story += [mt, Spacer(1, 4 * mm)]
    verdict = Table([[f"판정: {word}",
                      f"%연구 변동 {pct_sv:.1f}%   ·   %기여 "
                      f"{_num(g.varcomp.loc['Total Gage R&R', 'pct_contribution']):.2f}%   ·   구별 범주 수 {g.ndc}"
                      + (f"   ·   %공차 {_num(g.evaluation.loc['Total Gage R&R', 'pct_tolerance']):.1f}%"
                         if "pct_tolerance" in g.evaluation else "")]],
                    colWidths=[38 * mm, 137 * mm], hAlign="LEFT")
    verdict.setStyle(TableStyle([
        ("FONT", (0, 0), (0, 0), bold, 10.5), ("FONT", (1, 0), (1, 0), reg, 9.5),
        ("BACKGROUND", (0, 0), (0, 0), colors.HexColor(color)),
        ("TEXTCOLOR", (0, 0), (0, 0), colors.black if lv == "marginal" else colors.white),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor(color)), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story += [verdict, Spacer(1, 3 * mm)]
    if sixpack_png is not None:
        img = Image(io.BytesIO(sixpack_png))
        w = 178 * mm
        img.drawHeight = w * img.imageHeight / img.imageWidth
        img.drawWidth = w
        story.append(img)
    else:
        story.append(Paragraph("그래프 이미지를 만들지 못해 표만 실었습니다.", small))
    story.append(Paragraph("해석", h2))
    story += [Paragraph(f"• {c}", body) for c in comments(st, g)]
    story.append(PageBreak())

    story.append(Paragraph("Gage R&R 연구 - ANOVA 방법", h1))
    hdr, rows = _anova_rows(g.anova_full)
    story += [Paragraph("교호작용이 있는 이원 분산 분석표", h2), table(hdr, rows)]
    story.append(Paragraph(f"교호작용 제거 기준 α = {g.alpha_remove:g}", small))
    if g.anova_reduced is not None:
        hdr, rows = _anova_rows(g.anova_reduced)
        story += [Paragraph("교호작용이 없는 이원 분산 분석표", h2), table(hdr, rows)]
    hdr, rows = _varcomp_rows(g)
    story += [Paragraph("Gage R&R", h2), table(hdr, rows, [45 * mm, 32 * mm, 38 * mm])]
    hdr, rows = _evaluation_rows(g, st.mult)
    story += [Paragraph("Gage 평가", h2), table(hdr, rows)]
    story.append(Paragraph(f"구별 범주 수 = {g.ndc}", ParagraphStyle("b", parent=body, fontName=bold,
                                                               spaceBefore=4)))
    xr_rows: list[tuple[str, float, float]] = [
        ("EV (반복성)", x.ev, 100 * x.ev / x.tv), ("AV (재현성)", x.av, 100 * x.av / x.tv),
        ("GRR", x.grr, x.pct_grr), ("PV (부품)", x.pv, 100 * x.pv / x.tv), ("TV (총 변동)", x.tv, 100.0)]
    story += [Paragraph("참고: AIAG 평균-범위법 (Xbar-R)", h2),
              table(["항목", "σ", "% TV"], [[a, b, round(c, 1)] for a, b, c in xr_rows], [45 * mm, 32 * mm, 25 * mm]),
              Paragraph(f"Xbar-R 구별 범주 수 = {x.ndc}. 이 방법은 교호작용을 따로 잡지 못해 "
                        "ANOVA와 값이 다를 수 있습니다.", small)]
    story += [Spacer(1, 4 * mm),
              Paragraph("판정 기준: AIAG MSA 4판 관행. %기여 1% 미만 양호, 9% 초과 부적합. "
                        "분산 성분은 음수가 나오면 0으로 둡니다.", small)]

    buf = io.BytesIO()

    def footer(canvas: object, doc: object) -> None:
        canvas.saveState()  # type: ignore[attr-defined]
        canvas.setFont(reg, 7)  # type: ignore[attr-defined]
        canvas.setFillColor(colors.HexColor("#777777"))  # type: ignore[attr-defined]
        canvas.drawString(18 * mm, 10 * mm, f"{st.title} · Gage R&R (ANOVA)")  # type: ignore[attr-defined]
        canvas.drawRightString(192 * mm, 10 * mm, f"{doc.page}쪽")  # type: ignore[attr-defined]
        canvas.restoreState()  # type: ignore[attr-defined]

    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=14 * mm,
                            bottomMargin=16 * mm, title=f"Gage R&R 보고서 - {st.title}", author=info.reported_by)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return buf.getvalue()


def sixpack_png(st: Study, width: int = 1100, scale: float = 2.0, header: bool = True) -> bytes:
    """The six-pack as PNG; header=False for the PDF, whose first page already carries the gage info."""
    g = st.anova()
    fig = charts.sixpack(st.s, g, st.unit, height=960)
    if header:
        fig = charts.with_header(fig, f"Gage R&R (ANOVA) 보고서: {st.title}", info=st.info, width=width)
    return charts.to_png(fig, width=width, scale=scale)
