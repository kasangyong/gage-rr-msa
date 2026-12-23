"""Page chrome for the Gage R&R dashboard, styled after Minitab output.

- white work area, square panels with thin grey frames, bold panel titles (graph windows)
- results tables drawn like the Minitab session window: rule above and below the header, right-aligned numbers,
  indented sub-sources, no cell grid
- verdict colours (green / yellow / red) only on the verdict cell or strip, always with the word
"""

from __future__ import annotations

import html
from collections.abc import Callable, Sequence

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from msa.charts import CRITICAL, DATA, GOOD, INK, INK2, WARNING

LINE = "#c5c9cf"
HEAD_BG = "#eef1f5"
VERDICT = {
    "good": {"label": "양호", "icon": "✓", "color": GOOD, "bg": "#e9f5ec", "fg": "#1e6b30"},
    "marginal": {"label": "조건부", "icon": "!", "color": WARNING, "bg": "#fff7dd", "fg": "#6b5000"},
    "bad": {"label": "부적합", "icon": "✕", "color": CRITICAL, "bg": "#fcebea", "fg": "#9b1f18"},
    "info": {"label": "참고", "icon": "i", "color": "#8c8c8c", "bg": "#f3f4f6", "fg": INK2},
}

CSS = f"""
<style>
@import url("https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable-dynamic-subset.min.css");
.stApp {{ background: #ffffff; }}
.block-container {{ padding-top: 3.4rem; padding-bottom: 4rem; max-width: 1400px; }}
h1, h2, h3 {{ color: {INK}; }}
.msa-path {{ font-size: 0.78rem; color: {INK2}; margin-bottom: 0.15rem; }}
.msa-title {{ font-size: 1.55rem; font-weight: 700; color: {INK}; margin: 0 0 0.3rem 0; line-height: 1.3; }}
.msa-lede {{ font-size: 0.92rem; color: {INK2}; margin-bottom: 0.9rem; max-width: 1000px; line-height: 1.6;
  padding-bottom: 0.8rem; border-bottom: 2px solid {INK}; }}
.msa-section {{ font-size: 1.02rem; font-weight: 700; color: {INK}; margin: 1.5rem 0 0.15rem 0;
  padding: 5px 10px; background: {HEAD_BG}; border: 1px solid {LINE}; border-left: 4px solid {DATA}; }}
.msa-section-sub {{ font-size: 0.84rem; color: {INK2}; margin: 0.3rem 0 0.6rem 0; line-height: 1.55; }}
.msa-card {{ background: #ffffff; border: 1px solid {LINE}; padding: 9px 12px 9px 12px; height: 100%; }}
.msa-card.lv {{ border-top-width: 4px; }}
.msa-kpi-label {{ font-size: 0.76rem; color: {INK2}; font-weight: 600; margin-bottom: 4px; }}
.msa-kpi-value {{ font-size: 1.55rem; font-weight: 700; color: {INK}; line-height: 1.15;
  font-variant-numeric: tabular-nums; }}
.msa-kpi-unit {{ font-size: 0.85rem; font-weight: 500; color: {INK2}; margin-left: 3px; }}
.msa-kpi-sub {{ font-size: 0.74rem; color: {INK2}; margin-top: 6px; line-height: 1.45; }}
.msa-badge {{ display: inline-block; font-size: 0.74rem; font-weight: 700; padding: 1px 7px; margin-top: 6px;
  border: 1px solid; }}
.msa-banner {{ border: 1px solid {LINE}; margin: 0.4rem 0 0.9rem 0; display: flex; align-items: stretch; }}
.msa-banner-flag {{ flex: 0 0 132px; display: flex; flex-direction: column; justify-content: center;
  align-items: center; color: #fff; font-weight: 700; font-size: 1.02rem; padding: 8px; text-align: center; }}
.msa-banner-flag.dark {{ color: {INK}; }}
.msa-banner-body {{ padding: 9px 14px; background: #ffffff; }}
.msa-banner-title {{ font-size: 1.0rem; font-weight: 700; color: {INK}; }}
.msa-banner-detail {{ font-size: 0.86rem; color: {INK2}; margin-top: 3px; line-height: 1.55; }}
.msa-note {{ font-size: 0.78rem; color: {INK2}; line-height: 1.55; }}
.msa-chart-title {{ font-size: 0.92rem; font-weight: 700; color: {INK}; margin: 0.1rem 0 0 0; text-align: center; }}
.msa-chart-sub {{ font-size: 0.78rem; color: {INK2}; margin-bottom: 0.15rem; line-height: 1.45; text-align: center; }}
.msa-insight {{ border: 1px solid {LINE}; border-left: 4px solid {DATA}; padding: 8px 12px; margin: 6px 0;
  font-size: 0.88rem; color: {INK}; line-height: 1.6; background: #fbfcfd; }}
.msa-brand {{ font-size: 1.0rem; font-weight: 700; color: {INK}; }}
.msa-brand-sub {{ font-size: 0.76rem; color: {INK2}; margin-top: 2px; line-height: 1.5; }}
.msa-session {{ margin: 0.2rem 0 0.9rem 0; overflow-x: auto; }}
.msa-session-title {{ font-size: 0.9rem; font-weight: 700; color: {INK}; margin-bottom: 4px; }}
.msa-session table {{ border-collapse: collapse; font-size: 0.84rem; font-variant-numeric: tabular-nums;
  color: {INK}; min-width: 420px; }}
.msa-session th {{ font-weight: 700; text-align: right; padding: 3px 14px; border-top: 1.5px solid {INK};
  border-bottom: 1px solid {INK}; white-space: nowrap; }}
.msa-session th:first-child, .msa-session td:first-child {{ text-align: left; padding-left: 4px; }}
.msa-session td {{ text-align: right; padding: 2px 14px; white-space: pre; }}
.msa-session table, .msa-session td, .msa-session th, .msa-session tr {{ border-left: none !important;
  border-right: none !important; background: transparent; }}
.msa-session td {{ border-top: none !important; border-bottom: none !important; }}
.msa-session th {{ border-top: 1.5px solid {INK} !important; border-bottom: 1px solid {INK} !important; }}
.msa-session tr:last-child td {{ border-bottom: 1.5px solid {INK} !important; }}
.msa-session tr.key td {{ font-weight: 700; }}
.msa-session td.lv {{ font-weight: 700; text-align: center; }}
.msa-session-foot {{ font-size: 0.84rem; color: {INK}; margin-top: 4px; font-weight: 600; }}
.msa-info td {{ font-size: 0.84rem; padding: 2px 16px 2px 0; color: {INK}; border: none; }}
.msa-info td.k {{ color: {INK2}; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 0 !important; }}
div[data-testid="stExpander"] details {{ border-radius: 0; border: 1px solid {LINE}; }}
section[data-testid="stSidebar"] {{ background: #f4f5f7; border-right: 1px solid {LINE}; }}
div[data-baseweb="tab-list"] {{ gap: 0; border-bottom: 1px solid {LINE}; }}
button[data-baseweb="tab"] {{ font-weight: 600; padding: 6px 14px; border: 1px solid transparent;
  border-bottom: none; }}
button[data-baseweb="tab"][aria-selected="true"] {{ background: {HEAD_BG}; border-color: {LINE}; }}
div[data-testid="stDownloadButton"] button, div[data-testid="stButton"] button {{ border-radius: 2px; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(text: object) -> str:
    return html.escape(str(text))


def header(path: str, title: str, lede: str) -> None:
    st.markdown(
        f'<div class="msa-path">{esc(path)}</div><div class="msa-title">{esc(title)}</div>'
        f'<div class="msa-lede">{esc(lede)}</div>',
        unsafe_allow_html=True,
    )


def section(title: str, sub: str = "") -> None:
    st.markdown(
        f'<div class="msa-section">{esc(title)}</div>'
        + (f'<div class="msa-section-sub">{esc(sub)}</div>' if sub else ""),
        unsafe_allow_html=True,
    )


def chart_title(title: str, sub: str = "") -> None:
    st.markdown(
        f'<div class="msa-chart-title">{esc(title)}</div>'
        + (f'<div class="msa-chart-sub">{esc(sub)}</div>' if sub else ""),
        unsafe_allow_html=True,
    )


def badge_html(level: str, text: str | None = None) -> str:
    v = VERDICT[level]
    return (f'<span class="msa-badge" style="background:{v["bg"]};color:{v["fg"]};border-color:{v["color"]}">'
            f'{v["icon"]} {esc(text or v["label"])}</span>')


def kpi(label: str, value: str, unit: str = "", sub: str = "", level: str | None = None,
        badge_text: str | None = None) -> None:
    top = f' lv" style="border-top-color:{VERDICT[level]["color"]}' if level and level != "info" else ""
    st.markdown(
        f'<div class="msa-card{top}"><div class="msa-kpi-label">{esc(label)}</div>'
        f'<div class="msa-kpi-value">{esc(value)}<span class="msa-kpi-unit">{esc(unit)}</span></div>'
        + (badge_html(level, badge_text) if level else "")
        + (f'<div class="msa-kpi-sub">{esc(sub)}</div>' if sub else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def banner(level: str, title: str, detail: str = "", flag: str | None = None) -> None:
    """Verdict strip: coloured flag cell with the verdict word, then the explanation."""
    v = VERDICT[level]
    dark = " dark" if level == "marginal" else ""
    st.markdown(
        f'<div class="msa-banner"><div class="msa-banner-flag{dark}" style="background:{v["color"]}">'
        f'{v["icon"]} {esc(flag or v["label"])}</div>'
        f'<div class="msa-banner-body"><div class="msa-banner-title">{esc(title)}</div>'
        + (f'<div class="msa-banner-detail">{esc(detail)}</div>' if detail else "")
        + "</div></div>",
        unsafe_allow_html=True,
    )


def insight(text: str) -> None:
    st.markdown(f'<div class="msa-insight">{esc(text)}</div>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="msa-note">{esc(text)}</div>', unsafe_allow_html=True)


Formatter = str | Callable[[object], str]


def session_table(df: pd.DataFrame, title: str = "", formats: dict[str, Formatter] | None = None,
                  index_name: str = "출처", foot: str = "", key_rows: Sequence[str] = (),
                  level_col: str | None = None) -> None:
    """Results table drawn like the Minitab session window. Index = row labels (leading spaces kept as indent).
    level_col: a column of 'good'/'marginal'/'bad' that colours the row's last visible cell; it is not shown."""
    formats = formats or {}
    cols = [c for c in df.columns if c != level_col]
    head = "".join(f"<th>{esc(c)}</th>" for c in [index_name, *cols])
    body = []
    for idx, row in df.iterrows():
        cells = [f"<td>{esc(idx)}</td>"]
        for c in cols:
            v = row[c]
            if v is None or (isinstance(v, float) and pd.isna(v)):
                text = ""
            elif c in formats:
                f = formats[c]
                text = f(v) if callable(f) else f.format(v)
            else:
                text = str(v)
            lvv = str(row[level_col]) if level_col else ""
            if level_col and c == cols[-1] and lvv in VERDICT:
                vv = VERDICT[lvv]
                cells.append(f'<td class="lv" style="background:{vv["bg"]};color:{vv["fg"]}">{esc(text)}</td>')
            else:
                cells.append(f"<td>{esc(text)}</td>")
        cls = ' class="key"' if str(idx).strip() in key_rows else ""
        body.append(f"<tr{cls}>{''.join(cells)}</tr>")
    st.markdown(
        '<div class="msa-session">'
        + (f'<div class="msa-session-title">{esc(title)}</div>' if title else "")
        + f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"
        + (f'<div class="msa-session-foot">{esc(foot)}</div>' if foot else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def info_table(items: Sequence[tuple[str, str]]) -> None:
    rows = "".join(f'<tr><td class="k">{esc(k)}</td><td>{esc(v)}</td></tr>' for k, v in items)
    st.markdown(f'<table class="msa-info">{rows}</table>', unsafe_allow_html=True)


CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
          "toImageButtonOptions": {"format": "png", "scale": 2}}


def plot(fig: go.Figure, key: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", config=CONFIG, key=key)
