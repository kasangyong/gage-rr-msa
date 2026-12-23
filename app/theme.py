"""Page chrome for the Gage R&R dashboard: CSS, header, KPI cards, verdict banner and badges.

Chart tokens live in msa.charts so the dashboard and the report PNGs share one look.
Status colours are reserved for verdicts and always carry an icon and a word.
"""

from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

from msa.charts import AXIS, GRID, INK, INK2, SERIES

BORDER = "rgba(11,11,11,0.10)"
VERDICT = {
    "good": {"label": "양호", "icon": "✓", "color": "#0aac23", "bg": "#eaf7ec", "fg": "#006c10"},
    "marginal": {"label": "조건부", "icon": "!", "color": "#fbb315", "bg": "#fff6de", "fg": "#7a5300"},
    "bad": {"label": "부적합", "icon": "✕", "color": "#dc3c3d", "bg": "#fdeceb", "fg": "#a11d1e"},
    "info": {"label": "참고", "icon": "i", "color": "#9c9c9c", "bg": "#f1f2f4", "fg": INK2},
}

CSS = f"""
<style>
@import url("https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/variable/pretendardvariable-dynamic-subset.min.css");
.stApp {{ background: #f6f7f9; }}
.block-container {{ padding-top: 2.4rem; padding-bottom: 4rem; max-width: 1360px; }}
h1, h2, h3 {{ letter-spacing: -0.015em; color: {INK}; }}
.msa-eyebrow {{ font-size: 0.76rem; font-weight: 700; letter-spacing: 0.09em; text-transform: uppercase;
  color: {SERIES[0]}; margin-bottom: 0.2rem; }}
.msa-title {{ font-size: 1.9rem; font-weight: 750; color: {INK}; margin: 0 0 0.35rem 0; line-height: 1.25;
  letter-spacing: -0.02em; }}
.msa-lede {{ font-size: 0.98rem; color: {INK2}; margin-bottom: 1.2rem; max-width: 960px; line-height: 1.65; }}
.msa-section {{ font-size: 1.14rem; font-weight: 700; color: {INK}; margin: 1.8rem 0 0.1rem 0;
  padding-top: 1.0rem; border-top: 1px solid {GRID}; letter-spacing: -0.01em; }}
.msa-section-sub {{ font-size: 0.88rem; color: {INK2}; margin-bottom: 0.7rem; line-height: 1.55; }}
.msa-card {{ background: #ffffff; border: 1px solid {BORDER}; border-radius: 12px; padding: 14px 16px 13px 16px;
  height: 100%; box-shadow: 0 1px 2px rgba(16,24,40,0.04); }}
.msa-kpi-label {{ font-size: 0.8rem; color: {INK2}; font-weight: 600; margin-bottom: 6px; }}
.msa-kpi-value {{ font-size: 1.8rem; font-weight: 750; color: {INK}; line-height: 1.1; letter-spacing: -0.02em; }}
.msa-kpi-unit {{ font-size: 0.92rem; font-weight: 500; color: {INK2}; margin-left: 3px; }}
.msa-kpi-sub {{ font-size: 0.78rem; color: {INK2}; margin-top: 8px; line-height: 1.5; }}
.msa-badge {{ display: inline-flex; align-items: center; gap: 6px; font-size: 0.78rem; font-weight: 650;
  padding: 2px 10px 2px 3px; border-radius: 999px; margin-top: 8px; }}
.msa-badge-dot {{ display: inline-flex; align-items: center; justify-content: center; width: 17px; height: 17px;
  border-radius: 50%; color: #fff; font-size: 0.68rem; font-weight: 800; }}
.msa-badge-dot.dark {{ color: #0b0b0b; }}
.msa-banner {{ border-radius: 12px; padding: 15px 18px; margin: 0.2rem 0 1.0rem 0; border: 1px solid {BORDER};
  display: flex; gap: 14px; align-items: flex-start; }}
.msa-banner-icon {{ flex: 0 0 34px; height: 34px; border-radius: 50%; display: flex; align-items: center;
  justify-content: center; color: #fff; font-weight: 800; font-size: 1.05rem; }}
.msa-banner-icon.dark {{ color: #0b0b0b; }}
.msa-banner-title {{ font-size: 1.08rem; font-weight: 700; color: {INK}; }}
.msa-banner-detail {{ font-size: 0.9rem; color: {INK2}; margin-top: 3px; line-height: 1.6; }}
.msa-note {{ font-size: 0.8rem; color: {INK2}; line-height: 1.6; }}
.msa-chart-title {{ font-size: 0.98rem; font-weight: 700; color: {INK}; margin: 0.2rem 0 0.05rem 0; }}
.msa-chart-sub {{ font-size: 0.82rem; color: {INK2}; margin-bottom: 0.2rem; line-height: 1.5; }}
.msa-insight {{ background: #ffffff; border: 1px solid {BORDER}; border-left: 3px solid {SERIES[0]};
  border-radius: 8px; padding: 10px 14px; margin: 6px 0; font-size: 0.9rem; color: {INK}; line-height: 1.6; }}
.msa-brand {{ font-size: 1.02rem; font-weight: 750; color: {INK}; letter-spacing: -0.01em; }}
.msa-brand-sub {{ font-size: 0.78rem; color: {INK2}; margin-top: 2px; line-height: 1.5; }}
div[data-testid="stExpander"] details {{ border-radius: 10px; border: 1px solid {BORDER}; background: #ffffff; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 12px; background: #ffffff; }}
section[data-testid="stSidebar"] {{ background: #ffffff; border-right: 1px solid {GRID}; }}
div[data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {AXIS}; }}
button[data-baseweb="tab"] {{ font-weight: 600; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(text: object) -> str:
    return html.escape(str(text))


def _dark(level: str) -> str:
    return " dark" if level == "marginal" else ""


def header(eyebrow: str, title: str, lede: str) -> None:
    st.markdown(
        f'<div class="msa-eyebrow">{esc(eyebrow)}</div><div class="msa-title">{esc(title)}</div>'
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
    return (
        f'<span class="msa-badge" style="background:{v["bg"]};color:{v["fg"]}">'
        f'<span class="msa-badge-dot{_dark(level)}" style="background:{v["color"]}">{v["icon"]}</span>'
        f'{esc(text or v["label"])}</span>'
    )


def kpi(label: str, value: str, unit: str = "", sub: str = "", level: str | None = None,
        badge_text: str | None = None) -> None:
    st.markdown(
        f'<div class="msa-card"><div class="msa-kpi-label">{esc(label)}</div>'
        f'<div class="msa-kpi-value">{esc(value)}<span class="msa-kpi-unit">{esc(unit)}</span></div>'
        + (badge_html(level, badge_text) if level else "")
        + (f'<div class="msa-kpi-sub">{esc(sub)}</div>' if sub else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def banner(level: str, title: str, detail: str = "") -> None:
    v = VERDICT[level]
    st.markdown(
        f'<div class="msa-banner" style="background:{v["bg"]}">'
        f'<div class="msa-banner-icon{_dark(level)}" style="background:{v["color"]}">{v["icon"]}</div>'
        f'<div><div class="msa-banner-title">{esc(title)}</div>'
        + (f'<div class="msa-banner-detail">{esc(detail)}</div>' if detail else "")
        + "</div></div>",
        unsafe_allow_html=True,
    )


def insight(text: str) -> None:
    st.markdown(f'<div class="msa-insight">{esc(text)}</div>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="msa-note">{esc(text)}</div>', unsafe_allow_html=True)


CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
          "toImageButtonOptions": {"format": "png", "scale": 2}}


def plot(fig: go.Figure, key: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", config=CONFIG, key=key)
