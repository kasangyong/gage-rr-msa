"""Plotly figures in Minitab report conventions, shared by the dashboard and the report PNG/PDF files.

Conventions followed (Minitab graph defaults as quality engineers know them):
- each panel is framed (full box), no gridlines, panel title centred and bold
- control limits are red lines labelled at the right ("UCL=0.1182"), centre lines green
- R and Xbar charts by operator: one data colour, operators separated by panel dividers and named on top;
  points beyond a limit are drawn red
- interaction plots distinguish operators by colour and symbol (circle, square, diamond, ...),
  so identity never rests on colour alone
- verdict colours (green / yellow / red) appear only on accept / marginal / reject, always with a word
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from msa import constants, crossed, nested, spc

# ----------------------------------------------------------------------------- tokens
INK, INK2, INK3 = "#1a1a1a", "#555555", "#8c8c8c"
FRAME, SURFACE, BAND = "#5f5f5f", "#ffffff", "#f1f3f6"
DATA = "#1f5aa6"          # data blue
LIMIT = "#d40000"         # control limits
CENTER = "#00873e"        # centre lines
OPS = ["#1f5aa6", "#c0392b", "#14a3a3", "#7d3c98", "#b9770e", "#5f6b7a"]  # first three pass the CVD check
SYMBOLS = ["circle", "square", "diamond", "triangle-up", "x", "star"]
BAR_CONTRIB, BAR_SV, BAR_TOL = "#4f7fc0", "#c0504d", "#8fb04a"
GOOD, WARNING, CRITICAL = "#2e9e44", "#f2b705", "#d9342b"
STATUS = {"good": (GOOD, "✓", "양호"), "marginal": (WARNING, "!", "조건부"), "bad": (CRITICAL, "✕", "부적합")}
ZONE_FILL = {"good": "rgba(46,158,68,0.10)", "marginal": "rgba(242,183,5,0.13)", "bad": "rgba(217,52,43,0.09)"}
FONT = ("Pretendard, 'Pretendard Variable', 'Malgun Gothic', 'Apple SD Gothic Neo', NanumGothic, 'Noto Sans CJK KR', "
        "'Segoe UI', sans-serif")

SOURCE_NIST = ('데이터: NIST/SEMATECH e-Handbook of Statistical Methods, 2.6.1 "Gauge study of resistivity probes" '
               "(MPC61.DAT, MPC62.DAT)")
SOURCE_PLOS = "데이터: Cleary CJ 외 (2022) PLOS ONE 17(5): e0267641, S2 File · CC BY 4.0"

MUSCLES = ["VL", "RF", "FDI"]
MUSCLE_KO = {"VL": "외측광근(VL)", "RF": "대퇴직근(RF)", "FDI": "제1배측골간근(FDI)"}
MEASURES = ["thickness", "area", "echo"]
MEASURE_KO = {"thickness": "근두께", "area": "단면적", "echo": "에코 강도"}
UNIT = {"thickness": "cm", "area": "cm²", "echo": "AU"}
PROTOCOL_KO = {"single": "1회 측정", "1 rater, mean of 3 trials": "측정자 1명 × 3회 평균",
               "mean of 3 raters x 1 trial": "측정자 3명 × 1회 평균"}
FONT_DIR = Path(__file__).resolve().parents[2] / "assets" / "fonts"


def install_fonts() -> None:
    """Make the bundled Pretendard visible to Kaleido's Chromium on Linux hosts (no Korean fonts there).
    Copies to the two per-user folders fontconfig scans. Hosted deployments also install NanumGothic from
    packages.txt, which the font stack falls back to. On Windows/macOS this is a no-op."""
    if os.name != "posix" or not FONT_DIR.exists():
        return
    for target in (Path.home() / ".fonts", Path.home() / ".local" / "share" / "fonts"):
        try:
            target.mkdir(parents=True, exist_ok=True)
            for f in FONT_DIR.glob("*.ttf"):
                if not (target / f.name).exists():
                    shutil.copy(f, target / f.name)
        except OSError:
            continue


def level(pct: float) -> str:
    """AIAG practice for %Study Var / %Tolerance: < 10 good, 10-30 marginal, > 30 bad."""
    if pct < 10:
        return "good"
    return "marginal" if pct <= 30 else "bad"


def operator_style(ops: Sequence[object]) -> dict[object, tuple[str, str]]:
    return {o: (OPS[i % len(OPS)], SYMBOLS[i % len(SYMBOLS)]) for i, o in enumerate(ops)}


def _part_key(p: object) -> tuple[int, str]:
    digits = "".join(ch for ch in str(p) if ch.isdigit())
    return (int(digits) if digits else 0, str(p))


def sorted_parts(s: pd.DataFrame) -> list[object]:
    return sorted(s["part"].unique(), key=_part_key)


def fmt(v: float) -> str:
    """Short number as in Minitab output: 4 significant digits."""
    return f"{v:.4g}"


# ----------------------------------------------------------------------------- layout
def style(fig: go.Figure, height: int = 340, legend: bool = False, margin: dict[str, int] | None = None,
          legend_right: bool = False) -> go.Figure:
    fig.update_layout(
        height=height,
        font={"family": FONT, "size": 12, "color": INK},
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        margin=margin or {"l": 62, "r": 24 if not legend_right else 120, "t": 34 if legend else 16, "b": 50},
        showlegend=legend,
        legend=({"orientation": "v", "x": 1.02, "xanchor": "left", "y": 1, "yanchor": "top",
                 "bordercolor": FRAME, "borderwidth": 1, "font": {"size": 11}}
                if legend_right else
                {"orientation": "h", "yanchor": "bottom", "y": 1.015, "xanchor": "left", "x": 0,
                 "font": {"size": 11}, "bgcolor": "rgba(0,0,0,0)"}),
        hoverlabel={"bgcolor": "#ffffff", "bordercolor": FRAME, "font": {"family": FONT, "size": 12, "color": INK}},
        hovermode="closest",
        bargap=0.30,
        bargroupgap=0.06,
    )
    axis = {"showgrid": False, "zeroline": False, "showline": True, "linecolor": FRAME, "linewidth": 1, "mirror": True,
            "ticks": "outside", "ticklen": 4, "tickcolor": FRAME, "tickfont": {"size": 11, "color": INK},
            "title": {"font": {"size": 12, "color": INK}, "standoff": 6}}
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def _kw(row: int | None, col: int | None) -> dict[str, int]:
    return {"row": row, "col": col or 1} if row else {}


def _refs(fig: go.Figure, row: int | None, col: int | None) -> tuple[str, str]:
    """(x domain ref, y data ref) of a subplot, or of the single plot."""
    if not row:
        return "x domain", "y"
    suffix = fig.get_subplot(row, col or 1).xaxis.plotly_name.replace("xaxis", "")
    return f"x{suffix} domain", f"y{suffix}"


def _limit(fig: go.Figure, y: float, name: str, row: int | None = None, col: int | None = None,
           center: bool = False) -> None:
    """Limit line with its label outside the right edge: 'UCL=0.1182'."""
    color = CENTER if center else LIMIT
    fig.add_hline(y=y, line={"color": color, "width": 1.2}, layer="below", **_kw(row, col))
    xref, yref = _refs(fig, row, col)
    fig.add_annotation(x=1.0, xref=xref, y=y, yref=yref, text=f"{name}={fmt(y)}", showarrow=False, xanchor="left",
                       xshift=3, yanchor="middle", font={"size": 10, "color": color})


def _ref_line(fig: go.Figure, y: float, label: str) -> None:
    fig.add_hline(y=y, line={"color": INK3, "width": 1}, layer="below")
    if label:
        fig.add_annotation(x=1.0, xref="x domain", y=y, yref="y", text=label, showarrow=False, xanchor="right",
                           yanchor="bottom", font={"size": 10, "color": INK2})


# ----------------------------------------------------------------------------- verdict bar (Assistant style)
def verdict_bar(pct: float, label: str = "%Study Var", height: int = 120) -> go.Figure:
    """'Is the measurement system adequate?' scale: 0-10 green, 10-30 yellow, 30-100 red, marker at the value."""
    top = max(100.0, float(np.ceil(pct / 10) * 10))
    fig = go.Figure()
    for lo, hi, lv in [(0, 10, "good"), (10, 30, "marginal"), (30, top, "bad")]:
        color, _, word = STATUS[lv]
        fig.add_shape(type="rect", x0=lo, x1=hi, y0=0.30, y1=0.70, fillcolor=color, line={"color": SURFACE, "width": 1},
                      layer="below")
        fig.add_annotation(x=(lo + hi) / 2, y=0.5, text=f"<b>{word}</b>", showarrow=False,
                           font={"size": 11, "color": INK if lv == "marginal" else "#ffffff"})
    fig.add_shape(type="line", x0=pct, x1=pct, y0=0.18, y1=0.82, line={"color": INK, "width": 3})
    fig.add_trace(go.Scatter(x=[pct], y=[0.86], mode="markers+text", marker={"symbol": "triangle-down", "size": 14,
                             "color": INK}, text=[f"<b>{pct:.1f}%</b>"], textposition="top center",
                             textfont={"size": 14, "color": INK}, cliponaxis=False,
                             hovertemplate=f"{label} %{{x:.2f}}%<extra></extra>"))
    style(fig, height=height, margin={"l": 12, "r": 12, "t": 34, "b": 30})
    fig.update_xaxes(range=[0, top], showline=False, mirror=False, ticks="", tickvals=[0, 10, 30, top],
                     ticktext=["0", "10%", "30%", f"{top:g}%"], tickfont={"size": 11})
    fig.update_yaxes(range=[0, 1.05], visible=False)
    return fig


# ----------------------------------------------------------------------------- crossed: six-pack panels
def control_limits(s: pd.DataFrame) -> dict[str, float]:
    """Xbar-R limits with subgroups = cells (operator x part) of r replicates; A2, D3, D4 from d2/d3."""
    r = int(s.groupby(["operator", "part"]).size().iloc[0])
    d2, d3 = constants.d2(r), constants.d3(r)
    cell = s.groupby(["operator", "part"])["value"].agg(lambda v: v.max() - v.min())
    r_bar = float(cell.mean())
    xbb = float(s["value"].mean())
    a2 = 3 / (d2 * np.sqrt(r))
    return {"r": r, "r_bar": r_bar, "ucl_r": (1 + 3 * d3 / d2) * r_bar, "lcl_r": max(0.0, 1 - 3 * d3 / d2) * r_bar,
            "xbb": xbb, "ucl_x": xbb + a2 * r_bar, "lcl_x": xbb - a2 * r_bar}


def _cells(s: pd.DataFrame) -> pd.DataFrame:
    c = s.groupby(["operator", "part"])["value"].agg(["mean", "min", "max"]).reset_index()
    c["range"] = c["max"] - c["min"]
    return c


def pct_outside_xbar(s: pd.DataFrame) -> float:
    lim, cells = control_limits(s), _cells(s)
    return float(100 * ((cells["mean"] > lim["ucl_x"]) | (cells["mean"] < lim["lcl_x"])).mean())


def pct_outside_r(s: pd.DataFrame) -> float:
    lim, cells = control_limits(s), _cells(s)
    return float(100 * (cells["range"] > lim["ucl_r"]).mean())


def components_chart(g: crossed.GageRR, fig: go.Figure | None = None, row: int | None = None,
                     col: int | None = None) -> go.Figure:
    fig = fig if fig is not None else go.Figure()
    names = ["Total Gage R&R", "Repeatability", "Reproducibility", "Part-To-Part"]
    ko = ["Gage R&R", "반복성", "재현성", "부품 간"]
    metrics = [("% 기여", g.varcomp.loc[names, "pct_contribution"], BAR_CONTRIB),
               ("% 연구 변동", g.evaluation.loc[names, "pct_study_var"], BAR_SV)]
    if "pct_tolerance" in g.evaluation:
        metrics.append(("% 공차", g.evaluation.loc[names, "pct_tolerance"], BAR_TOL))
    for n, vals, c in metrics:
        fig.add_trace(go.Bar(x=ko, y=vals.to_numpy(), name=n, marker={"color": c, "line": {"width": 0}},
                             hovertemplate=f"%{{x}}<br>{n} <b>%{{y:.1f}}</b><extra></extra>"), **_kw(row, col))
    if row is None:
        style(fig, height=320, legend=True)
        fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="백분율", rangemode="tozero", **_kw(row, col))
    return fig


def _op_panels(fig: go.Figure, n_parts: int, ops: list[object], row: int | None, col: int | None) -> None:
    """Dividers between operator panels and operator names on top of each panel."""
    xref, yref = _refs(fig, row, col)
    axis_x = xref.replace(" domain", "")
    for i, o in enumerate(ops):
        if i > 0:
            fig.add_shape(type="line", x0=i * n_parts - 0.5, x1=i * n_parts - 0.5, xref=axis_x, y0=0, y1=1,
                          yref=f"{yref} domain", line={"color": FRAME, "width": 1})
        fig.add_annotation(x=i * n_parts + (n_parts - 1) / 2, xref=axis_x, y=1.0, yref=f"{yref} domain",
                           text=f"측정자 {o}", showarrow=False, yanchor="top", yshift=-2,
                           font={"size": 10, "color": INK2})


def _subgroup_trace(fig: go.Figure, x: list[int], y: np.ndarray, out: np.ndarray, cd: list[list[str]], label: str,
                    unit: str, row: int | None, col: int | None) -> None:
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", showlegend=False, line={"color": DATA, "width": 1.2},
                             marker={"size": 6, "color": np.where(out, LIMIT, DATA),
                                     "symbol": np.where(out, "square", "circle")},
                             customdata=cd, hovertemplate=f"측정자 %{{customdata[0]}} · %{{customdata[1]}}"
                             f"<br>{label} <b>%{{y:.4g}}</b> {unit}<extra></extra>"), **_kw(row, col))


def range_chart(s: pd.DataFrame, unit: str, fig: go.Figure | None = None, row: int | None = None,
                col: int | None = None) -> go.Figure:
    fig = fig if fig is not None else go.Figure()
    ops, parts = sorted(s["operator"].unique()), sorted_parts(s)
    lim, cells = control_limits(s), _cells(s)
    n = len(parts)
    for i, o in enumerate(ops):
        y = cells[cells["operator"] == o].set_index("part").reindex(parts)["range"].to_numpy()
        _subgroup_trace(fig, [i * n + j for j in range(n)], y, y > lim["ucl_r"],
                        [[str(o), str(p)] for p in parts], "범위", unit, row, col)
    _limit(fig, lim["ucl_r"], "UCL", row, col)
    _limit(fig, lim["r_bar"], "R̄", row, col, center=True)
    _limit(fig, lim["lcl_r"], "LCL", row, col)
    _op_panels(fig, n, ops, row, col)
    top = max(float(cells["range"].max()), lim["ucl_r"])
    fig.update_xaxes(tickvals=[], range=[-0.6, len(ops) * n - 0.4], **_kw(row, col))
    fig.update_yaxes(title_text="표본 범위", range=[0, top * 1.16], **_kw(row, col))
    if row is None:
        style(fig, height=320, margin={"l": 62, "r": 96, "t": 28, "b": 30})
    return fig


def xbar_chart(s: pd.DataFrame, unit: str, fig: go.Figure | None = None, row: int | None = None,
               col: int | None = None) -> go.Figure:
    fig = fig if fig is not None else go.Figure()
    ops, parts = sorted(s["operator"].unique()), sorted_parts(s)
    lim, cells = control_limits(s), _cells(s)
    n = len(parts)
    for i, o in enumerate(ops):
        y = cells[cells["operator"] == o].set_index("part").reindex(parts)["mean"].to_numpy()
        _subgroup_trace(fig, [i * n + j for j in range(n)], y, (y > lim["ucl_x"]) | (y < lim["lcl_x"]),
                        [[str(o), str(p)] for p in parts], "평균", unit, row, col)
    _limit(fig, lim["ucl_x"], "UCL", row, col)
    _limit(fig, lim["xbb"], "X̿", row, col, center=True)
    _limit(fig, lim["lcl_x"], "LCL", row, col)
    _op_panels(fig, n, ops, row, col)
    lo = min(float(cells["mean"].min()), lim["lcl_x"])
    hi = max(float(cells["mean"].max()), lim["ucl_x"])
    pad = (hi - lo) * 0.06
    fig.update_xaxes(tickvals=[], range=[-0.6, len(ops) * n - 0.4], **_kw(row, col))
    fig.update_yaxes(title_text="표본 평균", range=[lo - pad, hi + (hi - lo) * 0.16], **_kw(row, col))
    if row is None:
        style(fig, height=320, margin={"l": 62, "r": 96, "t": 28, "b": 30})
    return fig


def by_part_chart(s: pd.DataFrame, unit: str, fig: go.Figure | None = None, row: int | None = None,
                  col: int | None = None) -> go.Figure:
    """Every reading as an open circle, part means joined by a line."""
    fig = fig if fig is not None else go.Figure()
    parts = sorted_parts(s)
    pidx = {p: i for i, p in enumerate(parts)}
    trial = s["trial"].astype(str) if "trial" in s.columns else pd.Series([""] * len(s), index=s.index)
    fig.add_trace(go.Scatter(
        x=s["part"].map(pidx), y=s["value"], mode="markers", showlegend=False,
        marker={"size": 6, "symbol": "circle-open", "color": INK3, "line": {"width": 1.2}},
        customdata=np.stack([s["part"].astype(str), s["operator"].astype(str), trial], axis=1),
        hovertemplate=f"%{{customdata[0]}} · 측정자 %{{customdata[1]}} · %{{customdata[2]}}회"
                      f"<br><b>%{{y:.4g}}</b> {unit}<extra></extra>"), **_kw(row, col))
    m = s.groupby("part")["value"].mean().reindex(parts)
    fig.add_trace(go.Scatter(x=list(range(len(parts))), y=m, mode="lines+markers", showlegend=False,
                             line={"color": DATA, "width": 1.4}, marker={"size": 7, "color": DATA},
                             customdata=np.array([str(p) for p in parts], dtype=object),
                             hovertemplate=f"%{{customdata}} 평균 <b>%{{y:.4g}}</b> {unit}<extra></extra>"),
                  **_kw(row, col))
    fig.update_xaxes(tickvals=list(range(len(parts))), ticktext=[str(p) for p in parts], title_text="부품",
                     **_kw(row, col))
    fig.update_yaxes(title_text=unit, **_kw(row, col))
    if row is None:
        style(fig, height=320)
    return fig


def by_operator_chart(s: pd.DataFrame, unit: str, fig: go.Figure | None = None, row: int | None = None,
                      col: int | None = None) -> go.Figure:
    """Box plot per operator with the operator means joined."""
    fig = fig if fig is not None else go.Figure()
    ops = sorted(s["operator"].unique())
    for o in ops:
        v = s.loc[s["operator"] == o, "value"]
        fig.add_trace(go.Box(y=v, x=[str(o)] * len(v), name=str(o), showlegend=False, boxpoints="outliers",
                             marker={"size": 6, "color": DATA, "symbol": "asterisk-open"},
                             line={"color": DATA, "width": 1.2}, fillcolor="rgba(31,90,166,0.10)",
                             hovertemplate=f"측정자 {o}<br>%{{y:.4g}} {unit}<extra></extra>"), **_kw(row, col))
    means = s.groupby("operator")["value"].mean().reindex(ops)
    fig.add_trace(go.Scatter(x=[str(o) for o in ops], y=means, mode="lines+markers", showlegend=False,
                             line={"color": INK, "width": 1.2}, marker={"size": 7, "color": INK},
                             hovertemplate="평균 <b>%{y:.4g}</b><extra></extra>"), **_kw(row, col))
    fig.update_xaxes(title_text="측정자", type="category", **_kw(row, col))
    fig.update_yaxes(title_text=unit, **_kw(row, col))
    if row is None:
        style(fig, height=320)
    return fig


def interaction_chart(s: pd.DataFrame, unit: str, fig: go.Figure | None = None, row: int | None = None,
                      col: int | None = None) -> go.Figure:
    fig = fig if fig is not None else go.Figure()
    ops, parts = sorted(s["operator"].unique()), sorted_parts(s)
    sty = operator_style(ops)
    for o in ops:
        m = s[s["operator"] == o].groupby("part")["value"].mean().reindex(parts)
        color, sym = sty[o]
        fig.add_trace(go.Scatter(
            x=[str(p) for p in parts], y=m, mode="lines+markers", name=f"측정자 {o}", legendgroup="ops",
            legendgrouptitle={"text": "측정자"}, line={"color": color, "width": 1.4},
            marker={"size": 7, "color": color, "symbol": sym},
            hovertemplate=f"%{{x}} · 측정자 {o}<br>평균 <b>%{{y:.4g}}</b> {unit}<extra></extra>"), **_kw(row, col))
    fig.update_xaxes(title_text="부품", **_kw(row, col))
    fig.update_yaxes(title_text="평균", **_kw(row, col))
    if row is None:
        style(fig, height=320, legend=True, legend_right=True)
    return fig


SIXPACK_TITLES = ["변동 성분", "부품별 측정값", "측정자별 R 관리도", "측정자별 측정값",
                  "측정자별 X̄ 관리도", "측정자 × 부품 교호작용"]


def sixpack(s: pd.DataFrame, g: crossed.GageRR, unit: str, height: int = 980) -> go.Figure:
    """The six-pack of a Gage R&R (ANOVA) report in one figure."""
    fig = make_subplots(rows=3, cols=2, subplot_titles=SIXPACK_TITLES, vertical_spacing=0.11,
                        horizontal_spacing=0.15)
    components_chart(g, fig, 1, 1)
    by_part_chart(s, unit, fig, 1, 2)
    range_chart(s, unit, fig, 2, 1)
    by_operator_chart(s, unit, fig, 2, 2)
    xbar_chart(s, unit, fig, 3, 1)
    interaction_chart(s, unit, fig, 3, 2)
    style(fig, height=height, legend=True, margin={"l": 64, "r": 140, "t": 46, "b": 46}, legend_right=True)
    fig.update_layout(barmode="group", legend={"y": 1.0, "x": 1.01, "tracegroupgap": 16})
    fig.update_xaxes(tickangle=-90, tickfont={"size": 9}, row=1, col=2)
    fig.update_xaxes(tickangle=-90, tickfont={"size": 9}, row=3, col=2)
    for ann in fig.layout.annotations[:6]:
        ann.update(font={"size": 13, "color": INK, "family": FONT}, yshift=12)
    return fig


# ----------------------------------------------------------------------------- crossed: across studies
def study_label(muscle: str, measure: str) -> str:
    return f"{muscle} {MEASURE_KO[measure]}"


def _zones_x(fig: go.Figure, top: float, labels: bool = True) -> None:
    for lo, hi, zone in [(0, 10, "good"), (10, 30, "marginal"), (30, top, "bad")]:
        fig.add_vrect(x0=lo, x1=hi, fillcolor=ZONE_FILL[zone], line_width=0, layer="below")
        if labels:
            fig.add_annotation(x=(lo + hi) / 2, y=1.0, yref="paper", text=f"{STATUS[zone][1]} {STATUS[zone][2]}",
                               showarrow=False, yanchor="bottom", yshift=3, font={"size": 11, "color": INK2})
    for x in (10, 30):
        fig.add_vline(x=x, line={"color": INK3, "width": 1}, layer="below")


def studies_bar(t: pd.DataFrame, value: str = "pct_sv_grr", height: int = 400) -> go.Figure:
    t = t.copy()
    t["label"] = [study_label(m, me) for m, me in zip(t["muscle"], t["measure"], strict=True)]
    t = t.iloc[::-1]
    top = max(100.0, float(t[value].max()) * 1.45)
    fig = go.Figure()
    _zones_x(fig, top, labels=False)  # the bar text already names each verdict
    lv = [level(v) for v in t[value]]
    fig.add_trace(go.Bar(
        y=t["label"], x=t[value], orientation="h", marker={"color": [STATUS[x][0] for x in lv]}, width=0.6,
        text=[f"{v:.1f}%  {STATUS[x][1]} {STATUS[x][2]}  · ndc {n}"
              for v, x, n in zip(t[value], lv, t["ndc"], strict=True)],
        textposition="outside", textfont={"size": 12, "color": INK}, cliponaxis=False,
        hovertemplate="%{y}<br>% 연구 변동 <b>%{x:.1f}%</b><extra></extra>"))
    style(fig, height=height, margin={"l": 104, "r": 16, "t": 16, "b": 50})
    fig.update_xaxes(range=[0, top], title_text="% 연구 변동 (Gage R&R)", ticksuffix="%",
                     tickvals=[0, 10, 30, 50, 75, 100])
    fig.update_yaxes(ticks="")
    return fig


def grr_split_chart(t: pd.DataFrame, height: int = 380) -> go.Figure:
    t = t.copy()
    t["label"] = [study_label(m, me) for m, me in zip(t["muscle"], t["measure"], strict=True)]
    t = t.iloc[::-1]
    repro = 100 * t["share_repro_in_grr"]
    fig = go.Figure()
    for name, vals, color in [("반복성", 100 - repro, BAR_CONTRIB), ("재현성", repro, BAR_SV)]:
        fig.add_trace(go.Bar(y=t["label"], x=vals, name=name, orientation="h", width=0.6,
                             marker={"color": color, "line": {"color": SURFACE, "width": 1.5}},
                             text=[f"{v:.0f}%" if v >= 9 else "" for v in vals], textposition="inside",
                             insidetextanchor="middle", textfont={"color": "#ffffff", "size": 11},
                             hovertemplate=f"%{{y}}<br>{name} <b>%{{x:.1f}}%</b><extra></extra>"))
    style(fig, height=height, legend=True, margin={"l": 104, "r": 16, "t": 34, "b": 50})
    fig.update_layout(barmode="stack", legend={"traceorder": "normal"})
    fig.update_xaxes(range=[0, 100], ticksuffix="%", title_text="Gage R&R 분산 중 비중")
    fig.update_yaxes(ticks="")
    return fig


def method_compare_chart(t: pd.DataFrame, height: int = 380) -> go.Figure:
    t = t.copy()
    t["label"] = [study_label(m, me) for m, me in zip(t["muscle"], t["measure"], strict=True)]
    t = t.iloc[::-1]
    fig = go.Figure()
    for _, r in t.iterrows():
        fig.add_trace(go.Scatter(x=[r["pct_sv_grr"], r["xbar_r_pct_grr"]], y=[r["label"]] * 2, mode="lines",
                                 line={"color": "#c9ced6", "width": 3}, showlegend=False, hoverinfo="skip"))
    for name, col, color, sym in [("ANOVA", "pct_sv_grr", OPS[0], "circle"),
                                  ("X̄-R (AIAG)", "xbar_r_pct_grr", OPS[1], "square")]:
        fig.add_trace(go.Scatter(x=t[col], y=t["label"], mode="markers", name=name,
                                 marker={"size": 10, "color": color, "symbol": sym},
                                 hovertemplate=f"%{{y}}<br>{name} <b>%{{x:.1f}}%</b><extra></extra>"))
    style(fig, height=height, legend=True, margin={"l": 104, "r": 16, "t": 34, "b": 50})
    fig.update_xaxes(title_text="% 연구 변동", ticksuffix="%", rangemode="tozero")
    fig.update_yaxes(ticks="")
    for x in (10, 30):
        fig.add_vline(x=x, line={"color": INK3, "width": 1}, layer="below")
    return fig


def protocols_chart(t: pd.DataFrame, height: int = 420) -> go.Figure:
    studies = t[["muscle", "measure"]].drop_duplicates().to_numpy().tolist()[::-1]
    labels = [study_label(m, me) for m, me in studies]
    protos = list(dict.fromkeys(t["protocol"]))
    top = max(85.0, float(t["pct_study_var"].max()) * 1.08)
    fig = go.Figure()
    _zones_x(fig, top, labels=False)
    for lab, (mu, me) in zip(labels, studies, strict=True):
        v = t[(t["muscle"] == mu) & (t["measure"] == me)]["pct_study_var"]
        fig.add_trace(go.Scatter(x=[v.min(), v.max()], y=[lab, lab], mode="lines",
                                 line={"color": "#c9ced6", "width": 3}, showlegend=False, hoverinfo="skip"))
    styles = [(INK3, "circle-open"), (OPS[0], "circle"), (OPS[1], "square")]
    for j, p in enumerate(protos):
        d = t[t["protocol"] == p].set_index(["muscle", "measure"])
        xs = [float(d.loc[(mu, me), "pct_study_var"]) for mu, me in studies]
        name = PROTOCOL_KO.get(p, p)
        color, sym = styles[j % 3]
        fig.add_trace(go.Scatter(x=xs, y=labels, mode="markers", name=name,
                                 marker={"size": 11, "color": color, "symbol": sym,
                                         "line": {"width": 2, "color": color}},
                                 hovertemplate=f"%{{y}}<br>{name} <b>%{{x:.1f}}%</b><extra></extra>"))
    style(fig, height=height, legend=True, margin={"l": 104, "r": 16, "t": 34, "b": 50})
    fig.update_xaxes(title_text="% 연구 변동 (기대값)", ticksuffix="%", range=[0, top])
    fig.update_yaxes(ticks="")
    return fig


# ----------------------------------------------------------------------------- NIST nested study
def variance_share_chart(comp: nested.Components, repeats: int = 6, height: int = 150) -> go.Figure:
    parts = [(f"반복성 ÷ {repeats}", comp.s1**2 / repeats, BAR_CONTRIB), ("일간", comp.s_days**2, BAR_SV),
             ("회차 간", comp.s_runs**2, BAR_TOL)]
    total = sum(v for _, v, _ in parts)
    fig = go.Figure()
    for name, v, color in parts:
        pct = 100 * v / total
        fig.add_trace(go.Bar(
            x=[pct], y=[""], orientation="h", name=name,
            marker={"color": color, "line": {"color": SURFACE, "width": 2}},
            text=[f"{name}  {pct:.0f}%" if pct >= 14 else f"{pct:.0f}%"], textposition="inside",
            insidetextanchor="middle", textfont={"color": "#ffffff", "size": 12},
            hovertemplate=f"{name}<br>분산 비중 <b>{pct:.1f}%</b> · SD {np.sqrt(v):.4f} Ω·cm<extra></extra>"))
    style(fig, height=height, legend=True, margin={"l": 8, "r": 8, "t": 34, "b": 30})
    fig.update_layout(barmode="stack", bargap=0.15, legend={"traceorder": "normal"})
    fig.update_xaxes(range=[0, 100], ticksuffix="%", mirror=False, showline=False, tickvals=[0, 20, 40, 60, 80, 100])
    fig.update_yaxes(visible=False)
    return fig


def sd_ladder_chart(comp: nested.Components, sd_part: float, height: int = 300) -> go.Figure:
    rows = [("반복성 (1회 측정)", comp.s1, BAR_CONTRIB), ("일간", comp.s_days, BAR_CONTRIB),
            ("회차 간", comp.s_runs, BAR_CONTRIB), ("측정 보고값 (6회 평균)", comp.reported, BAR_SV),
            ("웨이퍼 간 (부품)", sd_part, INK3)][::-1]
    fig = go.Figure(go.Bar(y=[r[0] for r in rows], x=[r[1] for r in rows], orientation="h",
                           marker={"color": [r[2] for r in rows]}, width=0.55, text=[f"{r[1]:.4f}" for r in rows],
                           textposition="outside", cliponaxis=False, textfont={"color": INK, "size": 12},
                           hovertemplate="%{y}<br>SD <b>%{x:.4f}</b> Ω·cm<extra></extra>"))
    style(fig, height=height, margin={"l": 150, "r": 60, "t": 16, "b": 50})
    fig.update_xaxes(type="log", title_text="표준편차 (Ω·cm, 로그 눈금)",
                     tickvals=[0.01, 0.03, 0.1, 0.3, 1, 3], ticktext=["0.01", "0.03", "0.1", "0.3", "1", "3"],
                     range=[np.log10(0.007), np.log10(max(sd_part, 1) * 3)])
    fig.update_yaxes(ticks="")
    return fig


def repeats_chart(s1: float, s_days: float, s_runs: float, current: int = 6, chosen: int | None = None,
                  n_max: int = 12, height: int = 320) -> go.Figure:
    n = np.arange(1, n_max + 1)
    sd = np.sqrt(s1**2 / n + s_days**2 + s_runs**2)
    floor = float(np.sqrt(s_days**2 + s_runs**2))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=n, y=sd, mode="lines+markers", line={"color": DATA, "width": 1.6},
                             marker={"size": 7, "color": DATA}, name="보고값 SD",
                             hovertemplate="n = %{x}<br>보고값 SD <b>%{y:.4f}</b> Ω·cm<extra></extra>"))
    _ref_line(fig, floor, f"일간+회차 바닥 {floor:.4f}")
    cur = float(np.sqrt(s1**2 / current + s_days**2 + s_runs**2))
    fig.add_annotation(x=current, y=cur, text=f"현행 n = {current}<br><b>{cur:.4f}</b>", showarrow=True, arrowhead=0,
                       arrowcolor=INK3, ax=34, ay=-40, font={"size": 11, "color": INK}, align="left")
    if chosen is not None and chosen != current:
        ch = float(np.sqrt(s1**2 / chosen + s_days**2 + s_runs**2))
        fig.add_trace(go.Scatter(x=[chosen], y=[ch], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker={"size": 15, "color": "rgba(0,0,0,0)", "line": {"color": LIMIT, "width": 2}}))
        fig.add_annotation(x=chosen, y=ch, text=f"선택 n = {chosen}<br><b>{ch:.4f}</b>", showarrow=True, arrowhead=0,
                           arrowcolor=INK3, ax=30, ay=36, font={"size": 11, "color": INK}, align="left")
    style(fig, height=height)
    fig.update_xaxes(title_text="하루 반복 측정 횟수 n", tickvals=list(n), range=[0.5, n_max + 0.5])
    fig.update_yaxes(title_text="보고값 SD (Ω·cm)", rangemode="tozero")
    return fig


def probe_bias_chart(bias: pd.DataFrame, highlight: int = 2362, height: int = 340) -> go.Figure:
    probes = sorted(bias["probe"].unique())
    fig = go.Figure()
    fig.add_hline(y=0, line={"color": CENTER, "width": 1.2})
    if highlight in probes:
        i = probes.index(highlight)
        fig.add_vrect(x0=i - 0.45, x1=i + 0.45, fillcolor=BAND, line_width=0, layer="below")
    for j, (col, name) in enumerate([("d1", "회차 1 (3월)"), ("d2", "회차 2 (4월)")]):
        xs, ys, cd = [], [], []
        for i, p in enumerate(probes):
            d = bias[bias["probe"] == p]
            xs += [i + (j - 0.5) * 0.24] * len(d)
            ys += d[col].tolist()
            cd += [[str(p), str(w)] for w in d["wafer"]]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name=name,
                                 marker={"size": 8, "color": OPS[j], "symbol": SYMBOLS[j]},
                                 customdata=cd, hovertemplate="프로브 %{customdata[0]} · 웨이퍼 %{customdata[1]}"
                                 f"<br>{name}<br>편향 <b>%{{y:+.4f}}</b> Ω·cm<extra></extra>"))
    means, errs = [], []
    for p in probes:
        d = bias[bias["probe"] == p]
        v = np.concatenate([d["d1"].to_numpy(), d["d2"].to_numpy()])
        means.append(v.mean())
        errs.append(2 * v.std(ddof=1) / np.sqrt(len(v)))
    fig.add_trace(go.Scatter(x=list(range(len(probes))), y=means, mode="markers", name="평균 ± 2SE",
                             marker={"size": 14, "color": INK, "symbol": "line-ew", "line": {"width": 3, "color": INK}},
                             error_y={"type": "data", "array": errs, "color": INK, "thickness": 1.5, "width": 0},
                             hovertemplate="평균 편향 <b>%{y:+.4f}</b> Ω·cm<extra></extra>"))
    style(fig, height=height, legend=True)
    fig.update_xaxes(tickvals=list(range(len(probes))), ticktext=[f"프로브 {p}" for p in probes])
    fig.update_yaxes(title_text="다섯 프로브 평균과의 차이 (Ω·cm)")
    return fig


def probe_repeatability_chart(rep: pd.DataFrame, height: int = 320) -> go.Figure:
    rep = rep.sort_values("pooled", ascending=False)
    labels = [f"프로브 {p}" for p in rep["probe"]]
    fig = go.Figure()
    for lab, a, b in zip(labels, rep["run1"], rep["run2"], strict=True):
        fig.add_trace(go.Scatter(x=[a, b], y=[lab, lab], mode="lines", line={"color": "#c9ced6", "width": 3},
                                 showlegend=False, hoverinfo="skip"))
    for j, (col, name) in enumerate([("run1", "회차 1"), ("run2", "회차 2")]):
        fig.add_trace(go.Scatter(x=rep[col], y=labels, mode="markers", name=name,
                                 marker={"size": 10, "color": OPS[j], "symbol": SYMBOLS[j]},
                                 hovertemplate=f"%{{y}} · {name}<br>반복성 SD <b>%{{x:.4f}}</b> Ω·cm<extra></extra>"))
    fig.add_trace(go.Scatter(x=rep["pooled"], y=labels, mode="markers", name="합동",
                             marker={"size": 13, "color": INK, "symbol": "line-ns",
                                     "line": {"width": 2.5, "color": INK}},
                             hovertemplate="%{y}<br>합동 SD <b>%{x:.4f}</b><extra></extra>"))
    style(fig, height=height, legend=True, margin={"l": 90, "r": 20, "t": 34, "b": 50})
    fig.update_xaxes(title_text="반복성 SD (Ω·cm)")
    fig.update_yaxes(ticks="")
    return fig


def check_standard_chart(chk: pd.DataFrame, c: spc.CheckStandardCharts, height: int = 520) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.13,
                        subplot_titles=["위치 관리도 (확인 표준값)", "정밀도 관리도 (6회 측정 SD)"])
    x = np.arange(1, len(chk) + 1)
    for row, col, lines, out in [
        (1, "value", [(c.ucl, "UCL", False), (c.center, "X̄", True), (c.lcl, "LCL", False)], c.out_location),
        (2, "sd", [(c.ucl_sd, "UCL", False), (c.s1, "s1", True)], c.out_precision),
    ]:
        y = chk[col].to_numpy()
        flag = np.zeros(len(y), dtype=bool)
        flag[np.array(out, dtype=int)] = True
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", showlegend=False, line={"color": DATA, "width": 1.2},
                                 marker={"size": 7, "color": np.where(flag, LIMIT, DATA),
                                         "symbol": np.where(flag, "square", "circle")},
                                 hovertemplate="%{x}번째<br><b>%{y:.4f}</b> Ω·cm<extra></extra>"), row=row, col=1)
        for yv, name, center in lines:
            _limit(fig, yv, name, row, 1, center=center)
    style(fig, height=height, margin={"l": 70, "r": 100, "t": 40, "b": 50})
    for ann in fig.layout.annotations[:2]:
        ann.update(font={"size": 13, "color": INK, "family": FONT}, yshift=8)
    fig.update_xaxes(title_text="관측치", row=2, col=1)
    fig.update_yaxes(title_text="Ω·cm", row=1, col=1)
    fig.update_yaxes(title_text="Ω·cm", rangemode="tozero", row=2, col=1)
    return fig


def uncertainty_chart(terms: pd.DataFrame, height: int = 220) -> go.Figure:
    ko = {"reproducibility (level 2)": "재현성 (level 2) × √(5/6)", "run-to-run (level 3)": "회차 간 (level 3)",
          "probe bias correction": "프로브 편향 보정 ÷ √10"}
    t = terms.copy()
    t["pct"] = 100 * t["contrib_var"] / t["contrib_var"].sum()
    t = t.iloc[::-1]
    fig = go.Figure(go.Bar(
        y=[ko.get(s, s) for s in t["source"]], x=t["pct"], orientation="h", width=0.55,
        marker={"color": BAR_CONTRIB}, text=[f"{v:.0f}%" for v in t["pct"]], textposition="outside",
        cliponaxis=False, textfont={"color": INK, "size": 12}, customdata=np.stack([t["sd"], t["df"]], axis=1),
        hovertemplate="%{y}<br>분산 비중 <b>%{x:.1f}%</b><br>SD %{customdata[0]:.4f} · 자유도 %{customdata[1]:.0f}"
                      "<extra></extra>"))
    style(fig, height=height, margin={"l": 190, "r": 50, "t": 10, "b": 46})
    fig.update_xaxes(range=[0, 100], ticksuffix="%", title_text="u² 중 비중")
    fig.update_yaxes(ticks="")
    return fig


# ----------------------------------------------------------------------------- attribute agreement
def agreement_chart(rows: pd.DataFrame, height: int = 300) -> go.Figure:
    """Assessment agreement: percent with 95% CI per appraiser, one panel per comparison."""
    kinds = list(dict.fromkeys(rows["kind"]))
    fig = make_subplots(rows=1, cols=len(kinds), subplot_titles=kinds, shared_yaxes=True, horizontal_spacing=0.06)
    for j, k in enumerate(kinds, start=1):
        d = rows[rows["kind"] == k]
        fig.add_trace(go.Scatter(
            x=d["appraiser"], y=d["percent"], mode="markers", showlegend=False,
            marker={"size": 9, "color": DATA, "symbol": "circle"},
            error_y={"type": "data", "symmetric": False, "array": d["hi"] - d["percent"],
                     "arrayminus": d["percent"] - d["lo"], "color": DATA, "thickness": 1.3, "width": 8},
            customdata=d[["lo", "hi"]].to_numpy(),
            hovertemplate="%{x}<br><b>%{y:.1f}%</b> (95% CI %{customdata[0]:.1f}~%{customdata[1]:.1f})"
                          "<extra></extra>"), row=1, col=j)
    style(fig, height=height, margin={"l": 84, "r": 20, "t": 52, "b": 54})
    for ann in fig.layout.annotations[:len(kinds)]:
        ann.update(font={"size": 13, "color": INK, "family": FONT}, yshift=10)
    fig.update_yaxes(range=[0, 105], ticksuffix="%")
    fig.update_yaxes(title_text="일치율 (95% CI)", row=1, col=1)
    fig.update_xaxes(title_text="검사원")
    return fig


# ----------------------------------------------------------------------------- report header and export
@dataclass(frozen=True)
class GageInfo:
    """Header fields of a Gage R&R report."""

    gage_name: str = ""
    date: str = ""
    reported_by: str = ""
    tolerance: str = ""
    misc: str = ""


def with_header(fig: go.Figure, title: str, finding: str = "", sub: str = "", source: str = "",
                info: GageInfo | None = None, width: int = 1100) -> go.Figure:
    """Report layout: centred title, gage info in two columns, optional finding/sub lines, source at the bottom."""
    fig = go.Figure(fig)
    m = fig.layout.margin
    lines: list[tuple[str, float, str, int]] = []
    if finding:
        lines.append((f"결과: {finding}", 13.5, INK, 22))
    if sub:
        lines.append((sub, 12, INK2, 20))
    head = 52 + (56 if info is not None else 0) + sum(h for *_, h in lines) + (8 if lines else 0)
    t0, b0 = (m.t or 16), (m.b or 48)
    src_h = 30 if source else 0
    t_new = t0 + head
    l0 = m.l if m.l is not None else 60
    fig.update_layout(margin={"l": l0, "r": m.r, "t": t_new, "b": b0 + src_h},
                      height=(fig.layout.height or 340) + head + src_h, width=width)
    fig.add_annotation(text=f"<b>{title}</b>", x=0.5, xref="paper", xanchor="center", y=1, yref="paper",
                       yanchor="top", yshift=t_new - 16, showarrow=False,
                       font={"size": 19, "color": INK, "family": FONT})
    y_px = 50
    if info is not None:
        left = [("게이지 이름", info.gage_name), ("연구 날짜", info.date)]
        right = [("작성자", info.reported_by), ("공차", info.tolerance), ("기타", info.misc)]
        for col_x, items in [(0.0, left), (0.55, right)]:
            fig.add_annotation(text="<br>".join(f"{k}: {v}" for k, v in items), x=col_x, xref="paper",
                               xanchor="left", y=1, yref="paper", yanchor="top", yshift=t_new - y_px,
                               xshift=-(l0 - 24) if col_x == 0 else 0, showarrow=False, align="left",
                               font={"size": 11.5, "color": INK})
        y_px += 56
    for text, size, color, h in lines:
        fig.add_annotation(text=text, x=0, xref="paper", xanchor="left", y=1, yref="paper", yanchor="top",
                           yshift=t_new - y_px, xshift=-(l0 - 24), showarrow=False, align="left",
                           font={"size": size, "color": color, "family": FONT})
        y_px += h
    if source:
        fig.add_annotation(text=source, x=0, xref="paper", xanchor="left", y=0, yref="paper", yanchor="top",
                           yshift=-(b0 + 6), xshift=-(l0 - 24), showarrow=False, align="left",
                           font={"size": 10, "color": INK2})
    return fig


def export(fig: go.Figure, path: Path, title: str, finding: str = "", sub: str = "", source: str = "",
           width: int = 1100, scale: float = 2.0, info: GageInfo | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(to_png(with_header(fig, title, finding, sub, source, info, width), width, scale))


def to_png(fig: go.Figure, width: int = 1100, scale: float = 2.0) -> bytes:
    install_fonts()
    return bytes(go.Figure(fig).update_layout(width=width).to_image(format="png", scale=scale))
