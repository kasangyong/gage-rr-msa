"""Plotly figures shared by the dashboard (interactive) and the report PNGs (static export).

Visual rules: one y-axis per plot, solid hairline grid, thin marks. Operators/raters always take
categorical slots 1-3 (validated all-pairs for colour-vision deficiency), so no other series in the
same figure uses those hues; metric bars are greys. Status colours appear only on verdicts and are
always paired with an icon and a word.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from msa import constants, crossed, nested, spc

# ----------------------------------------------------------------------------- tokens
INK, INK2, INK3 = "#191919", "#666666", "#9c9c9c"
GRID, AXIS, SURFACE = "#e7e7e7", "#c2c2c2", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GREY_DARK, GREY_MID, GREY_LIGHT = "#4d5562", "#9aa1ac", "#d5d9df"
LIMIT = "#8a8f98"
GOOD, WARNING, CRITICAL = "#0aac23", "#fbb315", "#dc3c3d"
ZONE_FILL = {"good": "rgba(10,172,35,0.07)", "marginal": "rgba(251,179,21,0.10)", "bad": "rgba(220,60,61,0.07)"}
STATUS = {"good": (GOOD, "✓", "양호"), "marginal": (WARNING, "!", "조건부"), "bad": (CRITICAL, "✕", "부적합")}
FONT = "Pretendard Variable, Pretendard, 'Malgun Gothic', 'Apple SD Gothic Neo', 'Segoe UI', sans-serif"

SOURCE_NIST = ('데이터: NIST/SEMATECH e-Handbook of Statistical Methods, 2.6.1 "Gauge study of resistivity probes" '
               "(MPC61.DAT, MPC62.DAT)")
SOURCE_PLOS = "데이터: Cleary CJ 외 (2022) PLOS ONE 17(5): e0267641, S2 File · CC BY 4.0"

MUSCLES = ["VL", "RF", "FDI"]
MUSCLE_KO = {"VL": "외측광근(VL)", "RF": "대퇴직근(RF)", "FDI": "제1배측골간근(FDI)"}
MEASURES = ["thickness", "area", "echo"]
MEASURE_KO = {"thickness": "근두께", "area": "단면적", "echo": "에코 강도"}
UNIT = {"thickness": "cm", "area": "cm²", "echo": "AU"}
PROTOCOL_KO = {"single": "1회 측정", "1 rater, mean of 3 trials": "평가자 1명 × 3회 평균",
               "mean of 3 raters x 1 trial": "평가자 3명 × 1회 평균"}


def level(pct: float) -> str:
    """AIAG practice for %Study Var / %Tolerance: < 10 good, 10-30 marginal, > 30 bad."""
    if pct < 10:
        return "good"
    return "marginal" if pct <= 30 else "bad"


def operator_colors(ops: Sequence[object]) -> dict[object, str]:
    """Colour follows the operator's position in the sorted list; more than 3 operators fold to greys
    because only slots 1-3 pass the all-pairs check (palette.md)."""
    out: dict[object, str] = {}
    for i, o in enumerate(ops):
        out[o] = SERIES[i] if i < 3 else [GREY_DARK, GREY_MID, "#6e7681", "#b4b9c2"][(i - 3) % 4]
    return out


def _part_key(p: object) -> tuple[int, str]:
    digits = "".join(ch for ch in str(p) if ch.isdigit())
    return (int(digits) if digits else 0, str(p))


def sorted_parts(s: pd.DataFrame) -> list[object]:
    return sorted(s["part"].unique(), key=_part_key)


# ----------------------------------------------------------------------------- layout
AXIS_STYLE = {"showgrid": True, "gridcolor": GRID, "gridwidth": 1, "zeroline": False, "linecolor": AXIS,
              "linewidth": 1, "ticks": "", "tickfont": {"size": 11, "color": INK2},
              "title": {"font": {"size": 12, "color": INK2}, "standoff": 8}}


def style(fig: go.Figure, height: int = 340, legend: bool = False, margin: dict[str, int] | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        font={"family": FONT, "size": 12, "color": INK2},
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        margin=margin or {"l": 60, "r": 24, "t": 36 if legend else 16, "b": 48},
        showlegend=legend,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "xanchor": "left", "x": 0,
                "font": {"size": 12, "color": INK2}, "bgcolor": "rgba(0,0,0,0)", "itemclick": "toggleothers"},
        hoverlabel={"bgcolor": "#ffffff", "bordercolor": AXIS, "font": {"family": FONT, "size": 12, "color": INK}},
        hovermode="closest",
        bargap=0.32,
        bargroupgap=0.08,
    )
    fig.update_xaxes(**{**AXIS_STYLE, "showgrid": False, "showline": True})
    fig.update_yaxes(**{**AXIS_STYLE, "showline": False})
    return fig


def _hline(fig: go.Figure, y: float, label: str, color: str = LIMIT, width: float = 1) -> None:
    """Reference line with its label just above it, inside the right edge."""
    fig.add_hline(y=y, line={"color": color, "width": width}, layer="below")
    if label:
        fig.add_annotation(x=1.0, xref="x domain", y=y, yref="y", text=label, showarrow=False, xanchor="right",
                           yanchor="bottom", font={"size": 10, "color": INK2}, bgcolor="rgba(255,255,255,0.75)",
                           borderpad=1)


def _axis_no(fig: go.Figure, row: int | None, col: int | None) -> str:
    """Suffix of the subplot's axis names ('' for the first)."""
    ref = fig.get_subplot(row, col)
    name = ref.xaxis.plotly_name  # 'xaxis', 'xaxis2', ...
    suffix = name.replace("xaxis", "")
    return suffix


def _yref(fig: go.Figure, row: int, col: int) -> tuple[str, str]:
    s = _axis_no(fig, row, col)
    return f"x{s} domain", f"y{s}"


# ----------------------------------------------------------------------------- verdict gauge
def verdict_gauge(pct: float, label: str = "%Study Var", height: int = 96) -> go.Figure:
    """Horizontal band gauge: 0-10 good, 10-30 marginal, > 30 bad, with a marker at the value."""
    top = max(50.0, float(np.ceil(pct / 10) * 10 + 10))
    fig = go.Figure()
    for lo, hi, lv in [(0, 10, "good"), (10, 30, "marginal"), (30, top, "bad")]:
        color, icon, word = STATUS[lv]
        here = lo <= pct < hi or (hi == top and pct >= lo)
        fig.add_shape(type="rect", x0=lo, x1=hi, y0=0.25, y1=0.75, fillcolor=color, opacity=0.85 if here else 0.18,
                      line_width=0, layer="below")
        fig.add_annotation(x=(lo + min(hi, top)) / 2, y=0.0, text=f"{icon} {word}", showarrow=False,
                           font={"size": 10, "color": INK2}, yanchor="top")
    fig.add_shape(type="line", x0=pct, x1=pct, y0=0.12, y1=0.88, line={"color": INK, "width": 3})
    fig.add_trace(go.Scatter(x=[pct], y=[0.95], mode="markers+text", marker={"symbol": "triangle-down", "size": 13,
                             "color": INK}, text=[f"<b>{pct:.1f}%</b>"], textposition="top center",
                             textfont={"size": 13, "color": INK}, hovertemplate=f"{label} %{{x:.2f}}%<extra></extra>",
                             cliponaxis=False))
    style(fig, height=height, margin={"l": 8, "r": 8, "t": 30, "b": 22})
    fig.update_xaxes(range=[0, top], showline=False, showgrid=False, tickvals=[0, 10, 30, top],
                     ticksuffix="%", tickfont={"size": 10})
    fig.update_yaxes(range=[-0.35, 1.05], visible=False)
    return fig


# ----------------------------------------------------------------------------- crossed six-pack
def control_limits(s: pd.DataFrame) -> dict[str, float]:
    """Xbar-R limits with subgroups = cells (operator x part) of r replicates. Constants from d2/d3."""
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


def _components_traces(g: crossed.GageRR, tolerance: bool) -> list[go.Bar]:
    names = ["Total Gage R&R", "Repeatability", "Reproducibility", "Part-To-Part"]
    ko = ["측정 시스템<br>(Gage R&R)", "반복성<br>(장비)", "재현성<br>(평가자)", "부품 간"]
    metrics = [("%기여", g.varcomp.loc[names, "pct_contribution"], GREY_LIGHT),
               ("%Study Var", g.evaluation.loc[names, "pct_study_var"], GREY_DARK)]
    if tolerance and "pct_tolerance" in g.evaluation:
        metrics.append(("%Tolerance", g.evaluation.loc[names, "pct_tolerance"], GREY_MID))
    return [go.Bar(x=ko, y=vals.to_numpy(), name=n, marker={"color": c, "cornerradius": 3},
                   hovertemplate=f"%{{x}}<br>{n} <b>%{{y:.1f}}%</b><extra></extra>")
            for n, vals, c in metrics]


def components_chart(g: crossed.GageRR, height: int = 330) -> go.Figure:
    fig = go.Figure(_components_traces(g, tolerance=True))
    style(fig, height=height, legend=True)
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="%", rangemode="tozero")
    for y, t in [(10, "10%"), (30, "30%")]:
        _hline(fig, y, t, color=AXIS)
    return fig


def _subgroup_x(parts: list[object], ops: list[object]) -> dict[tuple[object, object], int]:
    gap = 1
    out, pos = {}, 0
    for o in ops:
        for p in parts:
            out[(o, p)] = pos
            pos += 1
        pos += gap
    return out


def _op_ticks(parts: list[object], ops: list[object]) -> tuple[list[float], list[str]]:
    n = len(parts)
    return [i * (n + 1) + (n - 1) / 2 for i in range(len(ops))], [f"평가자 {o}" for o in ops]


def range_chart(s: pd.DataFrame, unit: str, fig: go.Figure | None = None, row: int | None = None,
                col: int | None = None, show_legend: bool = True) -> go.Figure:
    fig = fig if fig is not None else go.Figure()
    kw = {"row": row, "col": col} if row else {}
    ops, parts = sorted(s["operator"].unique()), sorted_parts(s)
    colors = operator_colors(ops)
    lim = control_limits(s)
    cells, xmap = _cells(s), _subgroup_x(parts, ops)
    for o in ops:
        c = cells[cells["operator"] == o].set_index("part").reindex(parts)
        x = [xmap[(o, p)] for p in parts]
        out = c["range"] > lim["ucl_r"]
        fig.add_trace(go.Scatter(
            x=x, y=c["range"], mode="lines+markers", name=f"평가자 {o}", legendgroup=f"op{o}", showlegend=show_legend,
            line={"color": colors[o], "width": 1.6}, marker={"size": 7, "color": colors[o],
                                                            "line": {"color": SURFACE, "width": 1.5}},
            customdata=np.array(parts, dtype=object),
            hovertemplate=f"평가자 {o} · %{{customdata}}<br>범위 <b>%{{y:.4g}}</b> {unit}<extra></extra>",
        ), **kw)
        if out.any():
            fig.add_trace(go.Scatter(
                x=np.array(x)[out.to_numpy()], y=c["range"][out], mode="markers", showlegend=False, hoverinfo="skip",
                marker={"size": 13, "color": "rgba(0,0,0,0)", "line": {"color": CRITICAL, "width": 2}}), **kw)
    _limit_lines(fig, [(lim["ucl_r"], "UCL"), (lim["r_bar"], "R̄"), (lim["lcl_r"], "LCL")], row, col)
    tv, tt = _op_ticks(parts, ops)
    fig.update_xaxes(tickvals=tv, ticktext=tt, **kw)
    fig.update_yaxes(title_text=f"범위 ({unit})", rangemode="tozero", **kw)
    return fig


def xbar_chart(s: pd.DataFrame, unit: str, fig: go.Figure | None = None, row: int | None = None,
               col: int | None = None, show_legend: bool = False) -> go.Figure:
    fig = fig if fig is not None else go.Figure()
    kw = {"row": row, "col": col} if row else {}
    ops, parts = sorted(s["operator"].unique()), sorted_parts(s)
    colors = operator_colors(ops)
    lim = control_limits(s)
    cells, xmap = _cells(s), _subgroup_x(parts, ops)
    # band inside the limits: points outside it mean the gauge can tell parts apart
    fig.add_hrect(y0=lim["lcl_x"], y1=lim["ucl_x"], fillcolor="#eef0f3", line_width=0, layer="below", **kw)
    for o in ops:
        c = cells[cells["operator"] == o].set_index("part").reindex(parts)
        fig.add_trace(go.Scatter(
            x=[xmap[(o, p)] for p in parts], y=c["mean"], mode="lines+markers", name=f"평가자 {o}",
            legendgroup=f"op{o}", showlegend=show_legend, line={"color": colors[o], "width": 1.6},
            marker={"size": 7, "color": colors[o], "line": {"color": SURFACE, "width": 1.5}},
            customdata=np.array(parts, dtype=object),
            hovertemplate=f"평가자 {o} · %{{customdata}}<br>평균 <b>%{{y:.4g}}</b> {unit}<extra></extra>",
        ), **kw)
    _limit_lines(fig, [(lim["ucl_x"], "UCL"), (lim["xbb"], "X̿"), (lim["lcl_x"], "LCL")], row, col)
    tv, tt = _op_ticks(parts, ops)
    fig.update_xaxes(tickvals=tv, ticktext=tt, **kw)
    fig.update_yaxes(title_text=f"평균 ({unit})", **kw)
    return fig


def pct_outside_xbar(s: pd.DataFrame) -> float:
    lim, cells = control_limits(s), _cells(s)
    return float(100 * ((cells["mean"] > lim["ucl_x"]) | (cells["mean"] < lim["lcl_x"])).mean())


def pct_outside_r(s: pd.DataFrame) -> float:
    lim, cells = control_limits(s), _cells(s)
    return float(100 * (cells["range"] > lim["ucl_r"]).mean())


def _limit_lines(fig: go.Figure, lines: list[tuple[float, str]], row: int | None, col: int | None) -> None:
    for y, name in lines:
        center = name in ("R̄", "X̿")
        kw = {"row": row, "col": col} if row else {}
        fig.add_hline(y=y, line={"color": INK3 if center else LIMIT, "width": 1}, layer="below", **kw)
        xref, yref = _yref(fig, row, col or 1) if row else ("x domain", "y")
        fig.add_annotation(x=1.0, xref=xref, y=y, yref=yref, text=f"{name} {y:.4g}", showarrow=False,
                           xanchor="left", xshift=4, yanchor="middle", font={"size": 10, "color": INK2})


def by_part_chart(s: pd.DataFrame, unit: str, fig: go.Figure | None = None, row: int | None = None,
                  col: int | None = None, show_legend: bool = False) -> go.Figure:
    fig = fig if fig is not None else go.Figure()
    kw = {"row": row, "col": col} if row else {}
    ops, parts = sorted(s["operator"].unique()), sorted_parts(s)
    colors = operator_colors(ops)
    pidx = {p: i for i, p in enumerate(parts)}
    width = 0.42
    for j, o in enumerate(ops):
        d = s[s["operator"] == o]
        off = (j - (len(ops) - 1) / 2) * (width / max(len(ops) - 1, 1))
        fig.add_trace(go.Scatter(
            x=d["part"].map(pidx) + off, y=d["value"], mode="markers", name=f"평가자 {o}", legendgroup=f"op{o}",
            showlegend=show_legend, marker={"size": 6, "color": colors[o], "opacity": 0.75},
            customdata=np.stack([d["part"].astype(str), d["trial"].astype(str)], axis=1),
            hovertemplate=f"%{{customdata[0]}} · 평가자 {o} · %{{customdata[1]}}회<br><b>%{{y:.4g}}</b> {unit}"
                          "<extra></extra>",
        ), **kw)
    m = s.groupby("part")["value"].mean().reindex(parts)
    fig.add_trace(go.Scatter(
        x=list(range(len(parts))), y=m, mode="lines+markers", name="부품 평균", showlegend=show_legend,
        line={"color": INK, "width": 1.6}, marker={"size": 6, "color": INK, "symbol": "diamond"},
        customdata=np.array(parts, dtype=object),
        hovertemplate=f"%{{customdata}} 평균 <b>%{{y:.4g}}</b> {unit}<extra></extra>"), **kw)
    fig.update_xaxes(tickvals=list(range(len(parts))), ticktext=[str(p) for p in parts], **kw)
    fig.update_yaxes(title_text=unit, **kw)
    return fig


def by_operator_chart(s: pd.DataFrame, unit: str, fig: go.Figure | None = None, row: int | None = None,
                      col: int | None = None) -> go.Figure:
    fig = fig if fig is not None else go.Figure()
    kw = {"row": row, "col": col} if row else {}
    ops = sorted(s["operator"].unique())
    colors = operator_colors(ops)
    for o in ops:
        v = s.loc[s["operator"] == o, "value"]
        fig.add_trace(go.Box(
            y=v, name=f"평가자 {o}", legendgroup=f"op{o}", showlegend=False, boxpoints="all", jitter=0.45,
            pointpos=0, marker={"size": 4, "color": colors[o], "opacity": 0.45},
            line={"color": colors[o], "width": 1.5}, fillcolor="rgba(255,255,255,0)", boxmean=False,
            hovertemplate=f"평가자 {o}<br>%{{y:.4g}} {unit}<extra></extra>"), **kw)
    means = s.groupby("operator")["value"].mean().reindex(ops)
    fig.add_trace(go.Scatter(x=[f"평가자 {o}" for o in ops], y=means, mode="lines", showlegend=False,
                             line={"color": INK, "width": 1.2}, hoverinfo="skip"), **kw)
    fig.update_yaxes(title_text=unit, **kw)
    return fig


def interaction_chart(s: pd.DataFrame, unit: str, fig: go.Figure | None = None, row: int | None = None,
                      col: int | None = None, show_legend: bool = False) -> go.Figure:
    fig = fig if fig is not None else go.Figure()
    kw = {"row": row, "col": col} if row else {}
    ops, parts = sorted(s["operator"].unique()), sorted_parts(s)
    colors = operator_colors(ops)
    for o in ops:
        m = s[s["operator"] == o].groupby("part")["value"].mean().reindex(parts)
        fig.add_trace(go.Scatter(
            x=[str(p) for p in parts], y=m, mode="lines+markers", name=f"평가자 {o}", legendgroup=f"op{o}",
            showlegend=show_legend, line={"color": colors[o], "width": 1.8},
            marker={"size": 7, "color": colors[o], "line": {"color": SURFACE, "width": 1.5}},
            hovertemplate=f"%{{x}} · 평가자 {o}<br>평균 <b>%{{y:.4g}}</b> {unit}<extra></extra>"), **kw)
    fig.update_yaxes(title_text=f"평균 ({unit})", **kw)
    return fig


def sixpack(s: pd.DataFrame, g: crossed.GageRR, unit: str, height: int = 1020) -> go.Figure:
    """Minitab-style Gage R&R report in one figure (used for the static PNG)."""
    ox, orr = pct_outside_xbar(s), pct_outside_r(s)
    titles = ["변동 성분", "부품(영상)별 측정값",
              f"R 관리도: 반복 측정 범위 · 한계 밖 {orr:.0f}%", "평가자별 측정값",
              f"X̄ 관리도: 부품 평균 · 한계 밖 {ox:.0f}% (클수록 좋음)", "평가자 × 부품 교호작용"]
    fig = make_subplots(rows=3, cols=2, subplot_titles=titles, vertical_spacing=0.11, horizontal_spacing=0.14)
    for tr in _components_traces(g, tolerance=False):
        fig.add_trace(tr, row=1, col=1)
    by_part_chart(s, unit, fig, 1, 2)
    range_chart(s, unit, fig, 2, 1, show_legend=True)
    by_operator_chart(s, unit, fig, 2, 2)
    xbar_chart(s, unit, fig, 3, 1)
    interaction_chart(s, unit, fig, 3, 2)
    style(fig, height=height, legend=True, margin={"l": 64, "r": 24, "t": 64, "b": 40})
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="%", row=1, col=1)
    fig.update_xaxes(tickangle=-90, tickfont={"size": 9}, row=1, col=2)
    fig.update_xaxes(tickangle=-90, tickfont={"size": 9}, row=3, col=2)
    _left_titles(fig, 6)
    fig.update_layout(legend={"y": 1.03, "yanchor": "bottom"})
    return fig


def _left_titles(fig: go.Figure, n: int) -> None:
    """make_subplots centres subplot titles; put them flush left over each plot, in ink."""
    for i, ann in enumerate(fig.layout.annotations[:n]):
        ax = fig.layout["xaxis" if i == 0 else f"xaxis{i + 1}"]
        ann.update(x=ax.domain[0], xanchor="left", font={"size": 13, "color": INK, "family": FONT})


# ----------------------------------------------------------------------------- crossed: overview across studies
def study_label(muscle: str, measure: str) -> str:
    return f"{muscle} {MEASURE_KO[measure]}"


def studies_bar(t: pd.DataFrame, value: str = "pct_sv_grr", height: int = 400) -> go.Figure:
    """%Study Var of each study on verdict zones; bar colour = verdict, label carries icon and word."""
    t = t.copy()
    t["label"] = [study_label(m, me) for m, me in zip(t["muscle"], t["measure"], strict=True)]
    t = t.iloc[::-1]
    top = max(100.0, float(t[value].max()) * 1.45)
    fig = go.Figure()
    for lo, hi, zone in [(0, 10, "good"), (10, 30, "marginal"), (30, top, "bad")]:
        fig.add_vrect(x0=lo, x1=hi, fillcolor=ZONE_FILL[zone], line_width=0, layer="below")
        fig.add_annotation(x=(lo + hi) / 2, y=1.0, yref="paper",
                           text=f"{STATUS[zone][1]} {STATUS[zone][2]}", showarrow=False, yanchor="bottom",
                           font={"size": 11, "color": INK2})
    lv = [level(v) for v in t[value]]
    fig.add_trace(go.Bar(
        y=t["label"], x=t[value], orientation="h", marker={"color": [STATUS[x][0] for x in lv], "cornerradius": 3},
        text=[f"{v:.1f}%  {STATUS[x][1]} {STATUS[x][2]}  · ndc {n}"
              for v, x, n in zip(t[value], lv, t["ndc"], strict=True)],
        textposition="outside", textfont={"size": 12, "color": INK}, cliponaxis=False, width=0.62,
        hovertemplate="%{y}<br>%Study Var <b>%{x:.1f}%</b><extra></extra>"))
    style(fig, height=height, margin={"l": 110, "r": 30, "t": 30, "b": 48})
    fig.update_xaxes(range=[0, top], title_text="%Study Var (측정 시스템 SD ÷ 전체 SD × 100)", ticksuffix="%",
                     showgrid=True, showline=False, tickvals=[0, 10, 30, 50, 75, 100])
    fig.update_layout(margin={"l": 110, "r": 16, "t": 30, "b": 48})
    fig.update_yaxes(showgrid=False, tickfont={"size": 12, "color": INK})
    return fig


def grr_split_chart(t: pd.DataFrame, height: int = 380) -> go.Figure:
    """Share of the Gage R&R variance from repeatability vs reproducibility, per study (100% bars)."""
    t = t.copy()
    t["label"] = [study_label(m, me) for m, me in zip(t["muscle"], t["measure"], strict=True)]
    t = t.iloc[::-1]
    repro = 100 * t["share_repro_in_grr"]
    rep = 100 - repro
    fig = go.Figure()
    for name, vals, color, pos in [("반복성 (같은 사람이 다시 잼)", rep, SERIES[0], "inside"),
                                   ("재현성 (사람이 바뀜)", repro, SERIES[1], "inside")]:
        fig.add_trace(go.Bar(
            y=t["label"], x=vals, name=name, orientation="h", marker={"color": color, "line": {"color": SURFACE,
                                                                                          "width": 2}},
            text=[f"{v:.0f}%" if v >= 9 else "" for v in vals], textposition=pos, insidetextanchor="middle",
            textfont={"color": "#ffffff", "size": 11}, width=0.62,
            hovertemplate=f"%{{y}}<br>{name} <b>%{{x:.1f}}%</b><extra></extra>"))
    style(fig, height=height, legend=True, margin={"l": 110, "r": 20, "t": 36, "b": 48})
    fig.update_layout(barmode="stack")
    fig.update_xaxes(range=[0, 100], ticksuffix="%", title_text="Gage R&R 분산 중 비중", showgrid=True, showline=False)
    fig.update_yaxes(showgrid=False, tickfont={"size": 12, "color": INK})
    return fig


def method_compare_chart(t: pd.DataFrame, height: int = 380) -> go.Figure:
    """%Gage R&R by ANOVA vs Xbar-R per study (dumbbell)."""
    t = t.copy()
    t["label"] = [study_label(m, me) for m, me in zip(t["muscle"], t["measure"], strict=True)]
    t = t.iloc[::-1]
    fig = go.Figure()
    for _, r in t.iterrows():
        fig.add_trace(go.Scatter(x=[r["pct_sv_grr"], r["xbar_r_pct_grr"]], y=[r["label"]] * 2, mode="lines",
                                 line={"color": GREY_LIGHT, "width": 3}, showlegend=False, hoverinfo="skip"))
    for name, col, color, sym in [("ANOVA", "pct_sv_grr", GREY_DARK, "circle"),
                                  ("X̄-R (AIAG)", "xbar_r_pct_grr", GREY_MID, "diamond")]:
        fig.add_trace(go.Scatter(x=t[col], y=t["label"], mode="markers", name=name,
                                 marker={"size": 11, "color": color, "symbol": sym, "line": {"color": SURFACE,
                                                                                              "width": 1.5}},
                                 hovertemplate=f"%{{y}}<br>{name} <b>%{{x:.1f}}%</b><extra></extra>"))
    style(fig, height=height, legend=True, margin={"l": 110, "r": 20, "t": 36, "b": 48})
    fig.update_xaxes(title_text="%Study Var", ticksuffix="%", showgrid=True, showline=False, rangemode="tozero")
    fig.update_yaxes(showgrid=False, tickfont={"size": 12, "color": INK})
    for x in (10, 30):
        fig.add_vline(x=x, line={"color": AXIS, "width": 1}, layer="below")
    return fig


def protocols_chart(t: pd.DataFrame, height: int = 420) -> go.Figure:
    """Expected %Study Var under averaging protocols, one row per study (dot plot)."""
    studies = t[["muscle", "measure"]].drop_duplicates().to_numpy().tolist()[::-1]
    labels = [study_label(m, me) for m, me in studies]
    protos = list(dict.fromkeys(t["protocol"]))
    colors = [GREY_MID, SERIES[0], SERIES[1]]
    syms = ["circle-open", "circle", "diamond"]
    fig = go.Figure()
    for lab, (mu, me) in zip(labels, studies, strict=True):
        v = t[(t["muscle"] == mu) & (t["measure"] == me)]["pct_study_var"]
        fig.add_trace(go.Scatter(x=[v.min(), v.max()], y=[lab, lab], mode="lines", line={"color": GRID, "width": 6},
                                 showlegend=False, hoverinfo="skip"))
    for j, p in enumerate(protos):
        d = t[t["protocol"] == p].set_index(["muscle", "measure"])
        xs = [float(d.loc[(mu, me), "pct_study_var"]) for mu, me in studies]
        name = PROTOCOL_KO.get(p, p)
        fig.add_trace(go.Scatter(x=xs, y=labels, mode="markers", name=name,
                                 marker={"size": 12, "color": colors[j % 3], "symbol": syms[j % 3],
                                         "line": {"width": 2 if j == 0 else 1.5,
                                                  "color": colors[j % 3] if j == 0 else SURFACE}},
                                 hovertemplate=f"%{{y}}<br>{name} <b>%{{x:.1f}}%</b><extra></extra>"))
    for lo, hi, lv in [(0, 10, "good"), (10, 30, "marginal"), (30, 100, "bad")]:
        fig.add_vrect(x0=lo, x1=hi, fillcolor=ZONE_FILL[lv], line_width=0, layer="below")
    style(fig, height=height, legend=True, margin={"l": 110, "r": 20, "t": 36, "b": 48})
    fig.update_xaxes(title_text="%Study Var (기대값)", ticksuffix="%", showgrid=True, showline=False,
                     range=[0, max(85.0, float(t["pct_study_var"].max()) * 1.08)])
    fig.update_yaxes(showgrid=False, tickfont={"size": 12, "color": INK})
    return fig


# ----------------------------------------------------------------------------- NIST nested study
def variance_share_chart(comp: nested.Components, repeats: int = 6, height: int = 150) -> go.Figure:
    """Tall segmented bar: shares of the reported-value variance."""
    parts = [(f"반복성 ÷ {repeats}", comp.s1**2 / repeats, SERIES[0]), ("일간", comp.s_days**2, SERIES[1]),
             ("회차 간", comp.s_runs**2, SERIES[2])]
    total = sum(v for _, v, _ in parts)
    fig = go.Figure()
    for name, v, color in parts:
        pct = 100 * v / total
        fig.add_trace(go.Bar(
            x=[pct], y=[""], orientation="h", name=name, marker={"color": color, "line": {"color": SURFACE,
                                                                                          "width": 2}},
            text=[f"{name}  {pct:.0f}%" if pct >= 14 else f"{pct:.0f}%"], textposition="inside",
            insidetextanchor="middle", textfont={"color": "#ffffff", "size": 12},
            hovertemplate=f"{name}<br>분산 비중 <b>{pct:.1f}%</b> · SD {np.sqrt(v):.4f} Ω·cm<extra></extra>"))
    style(fig, height=height, legend=True, margin={"l": 8, "r": 8, "t": 34, "b": 30})
    fig.update_layout(barmode="stack", bargap=0.15, legend={"traceorder": "normal"})
    fig.update_xaxes(range=[0, 100], ticksuffix="%", showline=False, showgrid=False)
    fig.update_yaxes(visible=False)
    return fig


def sd_ladder_chart(comp: nested.Components, sd_part: float, height: int = 300) -> go.Figure:
    """SDs of each source on a log axis, from repeatability to wafer-to-wafer."""
    rows = [("반복성 (1회 측정)", comp.s1, GREY_MID), ("일간", comp.s_days, GREY_MID),
            ("회차 간", comp.s_runs, GREY_MID), ("측정 보고값 (6회 평균)", comp.reported, INK),
            ("웨이퍼 간 (부품)", sd_part, SERIES[0])]
    rows = rows[::-1]
    fig = go.Figure()
    fig.add_trace(go.Bar(y=[r[0] for r in rows], x=[r[1] for r in rows], orientation="h",
                         marker={"color": [r[2] for r in rows], "cornerradius": 3}, width=0.55,
                         text=[f"{r[1]:.4f}" for r in rows], textposition="outside", cliponaxis=False,
                         textfont={"color": INK, "size": 12},
                         hovertemplate="%{y}<br>SD <b>%{x:.4f}</b> Ω·cm<extra></extra>"))
    style(fig, height=height, margin={"l": 150, "r": 60, "t": 16, "b": 48})
    fig.update_xaxes(type="log", title_text="표준편차 (Ω·cm, 로그 축)", showgrid=True, showline=False,
                     tickvals=[0.01, 0.03, 0.1, 0.3, 1, 3], ticktext=["0.01", "0.03", "0.1", "0.3", "1", "3"],
                     range=[np.log10(0.007), np.log10(max(sd_part, 1) * 3)])
    fig.update_yaxes(showgrid=False, tickfont={"size": 12, "color": INK})
    return fig


def repeats_chart(s1: float, s_days: float, s_runs: float, current: int = 6, chosen: int | None = None,
                  n_max: int = 12, height: int = 320) -> go.Figure:
    n = np.arange(1, n_max + 1)
    sd = np.sqrt(s1**2 / n + s_days**2 + s_runs**2)
    floor = float(np.sqrt(s_days**2 + s_runs**2))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=n, y=sd, mode="lines+markers", line={"color": SERIES[0], "width": 2},
                             marker={"size": 7, "color": SERIES[0], "line": {"color": SURFACE, "width": 1.5}},
                             name="보고값 SD",
                             hovertemplate="n = %{x}<br>보고값 SD <b>%{y:.4f}</b> Ω·cm<extra></extra>"))
    _hline(fig, floor, f"일간+회차 바닥 {floor:.4f}", color=INK3)
    cur = float(np.sqrt(s1**2 / current + s_days**2 + s_runs**2))
    fig.add_annotation(x=current, y=cur, text=f"현행 n = {current}<br><b>{cur:.4f}</b>", showarrow=True, arrowhead=0,
                       arrowcolor=INK3, ax=34, ay=-40, font={"size": 11, "color": INK}, align="left")
    if chosen is not None and chosen != current:
        ch = float(np.sqrt(s1**2 / chosen + s_days**2 + s_runs**2))
        fig.add_trace(go.Scatter(x=[chosen], y=[ch], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker={"size": 15, "color": "rgba(0,0,0,0)", "line": {"color": INK, "width": 2}}))
        fig.add_annotation(x=chosen, y=ch, text=f"선택 n = {chosen}<br><b>{ch:.4f}</b>", showarrow=True, arrowhead=0,
                           arrowcolor=INK3, ax=30, ay=36, font={"size": 11, "color": INK}, align="left")
    style(fig, height=height)
    fig.update_xaxes(title_text="하루 반복 측정 횟수 n", tickvals=list(n), range=[0.5, n_max + 0.5])
    fig.update_yaxes(title_text="보고값 SD (Ω·cm)", rangemode="tozero")
    return fig


def probe_bias_chart(bias: pd.DataFrame, highlight: int = 2362, height: int = 340) -> go.Figure:
    probes = sorted(bias["probe"].unique())
    fig = go.Figure()
    fig.add_hline(y=0, line={"color": AXIS, "width": 1})
    for j, (col, name) in enumerate([("d1", "회차 1 (3월)"), ("d2", "회차 2 (4월)")]):
        xs, ys, cd = [], [], []
        for i, p in enumerate(probes):
            d = bias[bias["probe"] == p]
            xs += [i + (j - 0.5) * 0.24] * len(d)
            ys += d[col].tolist()
            cd += [[str(p), str(w)] for w in d["wafer"]]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name=name,
                                 marker={"size": 8, "color": SERIES[j], "line": {"color": SURFACE, "width": 1.5}},
                                 customdata=cd, hovertemplate="프로브 %{customdata[0]} · 웨이퍼 %{customdata[1]}"
                                 f"<br>{name}<br>편향 <b>%{{y:+.4f}}</b> Ω·cm<extra></extra>"))
    means, errs = [], []
    for p in probes:
        d = bias[bias["probe"] == p]
        v = np.concatenate([d["d1"].to_numpy(), d["d2"].to_numpy()])
        means.append(v.mean())
        errs.append(2 * v.std(ddof=1) / np.sqrt(len(v)))
    fig.add_trace(go.Scatter(x=list(range(len(probes))), y=means, mode="markers", name="평균 ± 2SE",
                             marker={"size": 13, "color": INK, "symbol": "line-ew", "line": {"width": 3, "color": INK}},
                             error_y={"type": "data", "array": errs, "color": INK, "thickness": 1.5, "width": 0},
                             hovertemplate="평균 편향 <b>%{y:+.4f}</b> Ω·cm<extra></extra>"))
    if highlight in probes:
        i = probes.index(highlight)
        fig.add_vrect(x0=i - 0.45, x1=i + 0.45, fillcolor="#eef0f3", line_width=0, layer="below")
    style(fig, height=height, legend=True)
    fig.update_xaxes(tickvals=list(range(len(probes))), ticktext=[f"프로브 {p}" for p in probes])
    fig.update_yaxes(title_text="다섯 프로브 평균과의 차이 (Ω·cm)")
    return fig


def probe_repeatability_chart(rep: pd.DataFrame, height: int = 320) -> go.Figure:
    rep = rep.sort_values("pooled", ascending=False)
    labels = [f"프로브 {p}" for p in rep["probe"]]
    fig = go.Figure()
    for lab, a, b in zip(labels, rep["run1"], rep["run2"], strict=True):
        fig.add_trace(go.Scatter(x=[a, b], y=[lab, lab], mode="lines", line={"color": GREY_LIGHT, "width": 3},
                                 showlegend=False, hoverinfo="skip"))
    for j, (col, name) in enumerate([("run1", "회차 1"), ("run2", "회차 2")]):
        fig.add_trace(go.Scatter(x=rep[col], y=labels, mode="markers", name=name,
                                 marker={"size": 11, "color": SERIES[j], "line": {"color": SURFACE, "width": 1.5}},
                                 hovertemplate=f"%{{y}} · {name}<br>반복성 SD <b>%{{x:.4f}}</b> Ω·cm<extra></extra>"))
    fig.add_trace(go.Scatter(x=rep["pooled"], y=labels, mode="markers", name="합동",
                             marker={"size": 12, "color": INK, "symbol": "line-ns",
                                     "line": {"width": 2.5, "color": INK}},
                             hovertemplate="%{y}<br>합동 SD <b>%{x:.4f}</b><extra></extra>"))
    style(fig, height=height, legend=True, margin={"l": 90, "r": 20, "t": 36, "b": 48})
    fig.update_xaxes(title_text="반복성 SD (Ω·cm)", showgrid=True, showline=False)
    fig.update_yaxes(showgrid=False, tickfont={"size": 12, "color": INK})
    return fig


def check_standard_chart(chk: pd.DataFrame, c: spc.CheckStandardCharts, height: int = 520) -> go.Figure:
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                        subplot_titles=[f"위치: 확인 표준값 · 한계 = 중심 ± {c.k:g}·s2",
                                        "정밀도: 6회 측정 SD · UCL = s1·√F"])
    x = np.arange(1, len(chk) + 1)
    for row, col, lines, out, unit_label in [
        (1, "value", [(c.ucl, "UCL"), (c.center, "중심"), (c.lcl, "LCL")], c.out_location, "값"),
        (2, "sd", [(c.ucl_sd, "UCL"), (c.s1, "s1")], c.out_precision, "SD"),
    ]:
        y = chk[col].to_numpy()
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", showlegend=False,
                                 line={"color": GREY_DARK, "width": 1.4},
                                 marker={"size": 7, "color": GREY_DARK, "line": {"color": SURFACE, "width": 1.5}},
                                 hovertemplate=f"{{x}}번째<br>{unit_label} <b>%{{y:.4f}}</b> Ω·cm<extra></extra>"
                                 .replace("{x}", "%{x}")), row=row, col=1)
        if out:
            idx = np.array(out)
            fig.add_trace(go.Scatter(x=x[idx], y=y[idx], mode="markers", showlegend=False,
                                     marker={"size": 10, "color": CRITICAL, "symbol": "diamond",
                                             "line": {"color": SURFACE, "width": 1.5}},
                                     hovertemplate="%{x}번째 · 한계 밖<br><b>%{y:.4f}</b><extra></extra>"),
                          row=row, col=1)
        for yv, name in lines:
            fig.add_hline(y=yv, line={"color": LIMIT if name in ("UCL", "LCL") else INK3, "width": 1}, layer="below",
                          row=row, col=1)
            xref, yref = _yref(fig, row, 1)
            fig.add_annotation(x=1.0, xref=xref, y=yv, yref=yref, text=f"{name} {yv:.4f}", showarrow=False,
                               xanchor="left", xshift=4, yanchor="middle", font={"size": 10, "color": INK2})
    style(fig, height=height, margin={"l": 70, "r": 96, "t": 40, "b": 48})
    _left_titles(fig, 2)
    fig.update_xaxes(title_text="측정 순서", row=2, col=1)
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
        marker={"color": GREY_DARK, "cornerradius": 3}, text=[f"{v:.0f}%" for v in t["pct"]], textposition="outside",
        cliponaxis=False, textfont={"color": INK, "size": 12},
        customdata=np.stack([t["sd"], t["df"]], axis=1),
        hovertemplate="%{y}<br>분산 비중 <b>%{x:.1f}%</b><br>SD %{customdata[0]:.4f} · 자유도 %{customdata[1]:.0f}"
                      "<extra></extra>"))
    style(fig, height=height, margin={"l": 190, "r": 50, "t": 10, "b": 44})
    fig.update_xaxes(range=[0, 100], ticksuffix="%", title_text="u² 중 비중", showgrid=True, showline=False)
    fig.update_yaxes(showgrid=False, tickfont={"size": 12, "color": INK})
    return fig


# ----------------------------------------------------------------------------- attribute agreement
def agreement_chart(rows: pd.DataFrame, height: int = 300) -> go.Figure:
    """Percent agreement with 95% CI per appraiser. rows: appraiser, percent, lo, hi, kind."""
    fig = go.Figure()
    kinds = list(dict.fromkeys(rows["kind"]))
    for j, k in enumerate(kinds):
        d = rows[rows["kind"] == k]
        off = (j - (len(kinds) - 1) / 2) * 0.22
        x = np.arange(len(d)) + off
        fig.add_trace(go.Scatter(
            x=x, y=d["percent"], mode="markers", name=k,
            marker={"size": 11, "color": [GREY_DARK, GREY_MID][j % 2], "symbol": ["circle", "diamond"][j % 2]},
            error_y={"type": "data", "symmetric": False, "array": d["hi"] - d["percent"],
                     "arrayminus": d["percent"] - d["lo"], "color": INK3, "thickness": 1.5, "width": 6},
            customdata=d[["appraiser", "lo", "hi"]].to_numpy(),
            hovertemplate="%{customdata[0]} · " + k + "<br><b>%{y:.1f}%</b>"
                          " (95% CI %{customdata[1]:.1f}~%{customdata[2]:.1f})<extra></extra>"))
    labels = list(dict.fromkeys(rows["appraiser"]))
    style(fig, height=height, legend=True)
    fig.update_xaxes(tickvals=list(range(len(labels))), ticktext=labels)
    fig.update_yaxes(title_text="일치율 (%)", range=[0, 105], ticksuffix="%")
    return fig


# ----------------------------------------------------------------------------- static export
def export(fig: go.Figure, path: Path, title: str, finding: str = "", sub: str = "", source: str = "",
           width: int = 1100, scale: float = 2.0) -> None:
    """Write a report PNG with a headline block (title, finding, what is plotted) and a source line.

    The block is laid out in pixels above the plot: annotations sit at paper y = 1 shifted up into the
    top margin, and a visible legend moves to the line under the block."""
    fig = go.Figure(fig)
    m = fig.layout.margin
    lines: list[tuple[str, float, str, int]] = [(f"<b>{title}</b>", 22, INK, 34)]
    if finding:
        lines.append((f"결과: {finding}", 15, INK, 26))
    if sub:
        lines.append((sub, 12.5, INK2, 22))
    head = 18 + sum(h for *_, h in lines) + 8
    t0, b0 = (m.t or 16), (m.b or 48)
    legend = bool(fig.layout.showlegend)
    t_new = head + t0 + (10 if legend else 0)
    src_h = 34 if source else 0
    height = (fig.layout.height or 340) + head + (10 if legend else 0) + src_h
    fig.update_layout(margin={"l": m.l, "r": m.r, "t": t_new, "b": b0 + src_h}, height=height, width=width,
                      title=None)
    y_px = 18  # from the top of the image
    for text, size, color, h in lines:
        fig.add_annotation(text=text, x=0, xref="paper", xanchor="left", y=1, yref="paper", yanchor="top",
                           yshift=t_new - y_px, xshift=-((m.l or 60) - 28), showarrow=False, align="left",
                           font={"size": size, "color": color, "family": FONT})
        y_px += h
    if legend:
        fig.update_layout(legend={"yref": "container", "y": 1 - (head + 2) / height, "yanchor": "top",
                                  "xref": "paper", "x": 0, "xanchor": "left"})
    if source:
        fig.add_annotation(text=source, x=0, xref="paper", xanchor="left", y=0, yref="paper", yanchor="top",
                           yshift=-(b0 + 8), xshift=-((m.l or 60) - 28), showarrow=False, align="left",
                           font={"size": 10.5, "color": INK2})
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_image(str(path), scale=scale)
