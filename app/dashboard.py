"""Gage R&R dashboard: NIST nested gauge study, crossed Gage R&R explorer, own-data upload, attribute agreement.

Run from the repository root:  streamlit run app/dashboard.py
All numbers are computed live from data/raw with the functions in src/msa (same code as the report scripts).
"""

from __future__ import annotations

import io as stdio
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # hosted runs without `pip install -e .`
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import theme as ui  # noqa: E402

from msa import attribute, charts, crossed, io, nested, report, spc  # noqa: E402

st.set_page_config(page_title="Gage R&R 측정 시스템 분석", page_icon="📏", layout="wide",
                   initial_sidebar_state="expanded")
ui.inject_css()

PROBE = 2362


def num(v: object) -> float:
    """Scalar from a pandas .loc/.at lookup as a float (pandas-stubs types these as a wide union)."""
    return float(np.asarray(v, dtype=float))

# Cleary et al. (2022) Table 2: ICC(2,k) and SEM per muscle and measure (also used in tests/test_crossed.py)
PAPER_TABLE2 = {
    ("VL", "thickness"): (0.993, 0.048), ("RF", "thickness"): (0.984, 0.056), ("FDI", "thickness"): (0.614, 0.075),
    ("VL", "area"): (0.987, 0.796), ("RF", "area"): (0.997, 0.306), ("FDI", "area"): (0.842, 0.223),
    ("VL", "echo"): (0.997, 0.937), ("RF", "echo"): (0.999, 0.694), ("FDI", "echo"): (0.962, 1.751),
}


# ============================================================================ data (cached)
@dataclass(frozen=True)
class Nist:
    df: pd.DataFrame
    bias: pd.DataFrame
    chk: pd.DataFrame
    l1: dict[str, nested.Pooled]
    l2: dict[str, nested.Pooled]
    l3: nested.Pooled
    comp: nested.Components
    gs: nested.GageSummary
    bsum: nested.BiasSummary
    unc: nested.Uncertainty
    rep: pd.DataFrame
    probes: pd.DataFrame
    charts: spc.CheckStandardCharts


@st.cache_data(show_spinner=False)
def nist_data() -> Nist:
    df = io.load_nist_gauge()
    bias_pub = io.load_nist_bias()
    chk = io.load_nist_check_standard()
    l1, l2, l3 = nested.level1(df, PROBE), nested.level2(df, PROBE), nested.level3(df, PROBE)
    comp = nested.components(l1["pooled"].sd, l2["pooled"].sd, l3.sd)
    gs = nested.gage_summary(df, PROBE, comp.reported, l3.sd)
    bsum = nested.bias_summary(bias_pub, PROBE)
    unc = nested.type_a_uncertainty(l2["pooled"], l3, bsum.sd)
    rep = nested.probe_repeatability_table(df)
    probes = []
    for p in sorted(df["probe"].unique()):
        a1, a2, a3 = nested.level1(df, p), nested.level2(df, p), nested.level3(df, p)
        b = nested.bias_summary(bias_pub, p)
        probes.append({"프로브": p, "반복성 s1": a1["pooled"].sd, "일간 포함 s2": a2["pooled"].sd,
                       "장기 s3": a3.sd, "평균 편향": b.mean, "편향 t": b.t, "편향 p": b.p})
    return Nist(df, bias_pub, chk, l1, l2, l3, comp, gs, bsum, unc, rep, pd.DataFrame(probes),
                spc.check_standard_charts(chk))


@st.cache_data(show_spinner=False)
def plos_data() -> pd.DataFrame:
    return io.load_plos_ultrasound()


@st.cache_data(show_spinner=False)
def plos_overview() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = plos_data()
    rows, prot = [], []
    for mu in charts.MUSCLES:
        for me in charts.MEASURES:
            s = io.plos_study(df, mu, me)
            g = crossed.gage_rr_anova(s)
            x = crossed.gage_rr_xbar_r(s)
            vc = g.varcomp["varcomp"]
            rows.append({"muscle": mu, "measure": me,
                         "pct_sv_grr": num(g.evaluation.loc["Total Gage R&R", "pct_study_var"]),
                         "ndc": g.ndc, "share_repro_in_grr": float(vc["Reproducibility"] / vc["Total Gage R&R"]),
                         "xbar_r_pct_grr": x.pct_grr, "interaction_removed": g.interaction_removed})
            for name, v in protocols(g, 3, 3).items():
                prot.append({"muscle": mu, "measure": me, "protocol": name,
                             "pct_study_var": 100 * np.sqrt(v / (v + float(vc["Part-To-Part"])))})
    return pd.DataFrame(rows), pd.DataFrame(prot)


def protocols(g: crossed.GageRR, n_ops: int, n_trials: int) -> dict[str, float]:
    """Measurement variance of a reported value under three averaging protocols (from the varcomps)."""
    vc = g.varcomp["varcomp"]
    v_rep, v_o, v_po = float(vc["Repeatability"]), float(vc["Operator"]), float(vc.get("Operator*Part", 0.0))
    return {"single": v_rep + v_o + v_po,
            f"1 rater, mean of {n_trials} trials": v_rep / n_trials + v_o + v_po,
            f"mean of {n_ops} raters x 1 trial": (v_rep + v_o + v_po) / n_ops}


# ============================================================================ crossed report (shared)
KO_SOURCE = {"Total Gage R&R": "총 Gage R&R", "Repeatability": "  반복성", "Reproducibility": "  재현성",
             "Operator": "    측정자", "Operator*Part": "    측정자*부품", "Part-To-Part": "부품 간",
             "Total Variation": "총 변동"}
KO_ANOVA = {"Part": "부품", "Operator": "측정자", "Part * Operator": "부품 * 측정자", "Repeatability": "반복성",
            "Total": "총계"}
KEY_ROWS = ("총 Gage R&R", "총 변동")


@st.cache_data(show_spinner=False)
def make_xlsx(s: pd.DataFrame, unit: str, title: str, info: tuple[str, ...], tol: float | None, alpha: float,
              mult: float) -> bytes:
    return report.aiag_workbook(report.Study(s, unit, title, charts.GageInfo(*info), tol, alpha, mult))


@st.cache_data(show_spinner=False)
def make_pdf(s: pd.DataFrame, unit: str, title: str, info: tuple[str, ...], tol: float | None, alpha: float,
             mult: float) -> tuple[bytes, bool]:
    """PDF bytes and whether the six-pack image could be drawn (needs Kaleido's headless Chromium)."""
    study = report.Study(s, unit, title, charts.GageInfo(*info), tol, alpha, mult)
    try:
        png: bytes | None = report.sixpack_png(study, header=False)
    except Exception:  # noqa: BLE001 - the tables-only PDF is still a usable report
        png = None
    return report.pdf_report(study, png), png is not None


def anova_session(t: pd.DataFrame, title: str) -> None:
    t = t.rename(index=KO_ANOVA).rename(columns={"df": "DF", "ss": "SS", "ms": "MS", "F": "F", "p": "P"})
    ui.session_table(t, title, {"DF": "{:.0f}", "SS": "{:.5g}", "MS": "{:.5g}", "F": "{:.4f}", "P": "{:.3f}"})


def crossed_report(s: pd.DataFrame, unit: str, title: str, key: str, gage_name: str = "") -> None:
    """Gage R&R (ANOVA) report for one balanced crossed study, in Minitab report order.
    s: part, operator, trial, value."""
    with st.container(border=True):
        c = list(st.columns([1.1, 1.1, 0.9, 1.1]))
        alpha = c[0].selectbox("교호작용 제거 기준 α", [0.05, 0.25], key=f"{key}_alpha",
                               help="부품 × 측정자 교호작용의 p값이 α보다 크면 교호작용 항을 반복성에 합칩니다 "
                                    "(Minitab 기본 0.05, AIAG는 0.25도 씀)")
        mult = c[1].selectbox("연구 변동 배수", [6.0, 5.15], key=f"{key}_mult",
                              format_func=lambda v: f"{v:g} × SD" + (" (현재 AIAG·Minitab)" if v == 6 else " (구 AIAG)"))
        tol_on = c[2].toggle("공차 입력", key=f"{key}_tol_on", help="규격 폭(USL − LSL)을 넣으면 %공차를 계산합니다")
        tol = c[3].number_input("공차 (USL − LSL)", min_value=0.0, value=0.0, step=0.01, format="%.4f",
                                key=f"{key}_tol", disabled=not tol_on)
        with st.expander("보고서 정보 (게이지 이름 · 연구 날짜 · 작성자 · 기타)"):
            c = list(st.columns(4))
            info = (c[0].text_input("게이지 이름", gage_name, key=f"{key}_gname"),
                    c[1].text_input("연구 날짜", "", key=f"{key}_gdate"),
                    c[2].text_input("작성자", "", key=f"{key}_gby"),
                    "",
                    c[3].text_input("기타", "", key=f"{key}_gmisc"))
    tolerance = tol if tol_on and tol > 0 else None
    info = (info[0], info[1], info[2], f"{tolerance:g} {unit}".strip() if tolerance else "미입력", info[4])
    study = report.Study(s, unit, title, charts.GageInfo(*info), tolerance, alpha, mult)
    g, x = study.anova(), study.xbar_r()
    ev, vc = g.evaluation, g.varcomp
    pct_sv = num(ev.loc["Total Gage R&R", "pct_study_var"])
    pct_c = num(vc.loc["Total Gage R&R", "pct_contribution"])
    lv = charts.level(pct_sv)
    v_grr = num(vc.loc["Total Gage R&R", "varcomp"])
    share_repro = num(vc.loc["Reproducibility", "varcomp"]) / v_grr if v_grr > 0 else 0.0
    p_int = num(g.anova_full.loc["Part * Operator", "p"])
    pt = num(ev.loc["Total Gage R&R", "pct_tolerance"]) if tolerance is not None else None

    verdict_text = {"good": "측정 시스템 양호", "marginal": "조건부 사용 가능", "bad": "측정 시스템 부적합"}[lv]
    driver = "재현성(측정자 간 차이)" if share_repro > 0.5 else "반복성(같은 사람이 다시 잴 때의 차이)"
    ui.banner(lv, f"{verdict_text} · %연구 변동 {pct_sv:.1f}% · 구별 범주 수 {g.ndc}"
              + (f" · %공차 {pt:.1f}%" if pt is not None else ""),
              f"{title}. 측정 분산의 {max(share_repro, 1 - share_repro) * 100:.0f}%가 {driver}에서 옵니다. "
              f"부품 × 측정자 교호작용 p = {p_int:.3f} ({'제거' if g.interaction_removed else '모형에 유지'}).",
              flag=verdict_text.replace("측정 시스템 ", ""))

    left, right = st.columns([1, 1.2])
    with left, st.container(border=True):
        ui.chart_title("측정 시스템이 적합한가?", "%연구 변동 = 측정 SD ÷ 총 SD. 10% 미만 양호, 30% 초과 부적합")
        st.plotly_chart(charts.verdict_bar(pct_sv), width="stretch", config={"displayModeBar": False},
                        key=f"{key}_vbar")
        k = list(st.columns(2))
        with k[0]:
            ui.kpi("%기여 (분산 비율)", f"{pct_c:.2f}", "%", "1% 미만 양호, 9% 초과 부적합",
                   "good" if pct_c < 1 else ("marginal" if pct_c <= 9 else "bad"))
        with k[1]:
            ui.kpi("구별 범주 수 (ndc)", f"{g.ndc}", "", "측정으로 구별되는 부품 등급 수. 5 이상 필요",
                   "good" if g.ndc >= 5 else "bad")
        k = list(st.columns(2))
        with k[0]:
            if pt is not None:
                ui.kpi("%공차", f"{pt:.1f}", "%", f"{mult:g}σ_GRR ÷ 공차 {tolerance:g}", charts.level(pt))
            else:
                ui.kpi("%공차", "—", "", "공차를 넣으면 계산합니다. 합부 판정용 게이지면 이 값이 기준", "info",
                       "공차 미입력")
        with k[1]:
            ui.kpi("재현성 : 반복성", f"{share_repro * 100:.0f} : {(1 - share_repro) * 100:.0f}", "",
                   "측정 분산 중 비중. 큰 쪽부터 개선", "info", "개선 우선순위")
    with right, st.container(border=True):
        ui.chart_title("변동 성분", "Gage R&R 막대가 부품 간 막대보다 훨씬 작아야 좋은 측정입니다")
        ui.plot(charts.style(charts.components_chart(g), height=380, legend=True), f"{key}_comp")

    tabs = st.tabs(["Gage R&R 보고서 (6종 그래프)", "세션 출력 (ANOVA 표)", "측정 절차 시뮬레이션", "ANOVA vs X̄-R",
                    "원자료", "보고서 내려받기"])
    with tabs[0], st.container(border=True):
        ui.plot(charts.sixpack(s, g, unit, height=1000), f"{key}_six")
        c = list(st.columns(3))
        with c[0]:
            ui.note(f"R 관리도: 같은 부품을 반복해서 잰 범위. UCL 밖 점(빨간 사각형, 이 연구 "
                    f"{charts.pct_outside_r(s):.0f}%)은 그 측정자의 그 측정이 불안정하다는 신호입니다.")
        with c[1]:
            ui.note(f"X̄ 관리도: 한계는 측정 잡음 폭입니다. 부품 평균이 한계 밖으로 많이 나갈수록(이 연구 "
                    f"{charts.pct_outside_xbar(s):.0f}%) 부품을 잘 구별합니다. 일반 관리도와 해석이 반대입니다.")
        with c[2]:
            ui.note("측정자별 측정값과 교호작용: 상자 위치가 다르면 측정자마다 기준이 다르고(재현성), 선이 엇갈리면 "
                    "측정자 차이가 부품마다 다릅니다(교호작용).")
    with tabs[1]:
        st.markdown(f"**Gage R&R 연구 - ANOVA 방법** · {title}")
        anova_session(g.anova_full, "교호작용이 있는 이원 분산 분석표")
        ui.note(f"교호작용 제거 기준 α = {alpha:g} · 교호작용 p = {p_int:.3f}")
        if g.anova_reduced is not None:
            anova_session(g.anova_reduced, "교호작용이 없는 이원 분산 분석표")
        t = vc.rename(index=KO_SOURCE).rename(columns={"varcomp": "분산 성분", "pct_contribution": "%기여 (분산 성분의)"})
        ui.session_table(t, "Gage R&R", {"분산 성분": "{:.7f}", "%기여 (분산 성분의)": "{:.2f}"}, key_rows=KEY_ROWS)
        e = ev.rename(index=KO_SOURCE)
        cols = {"sd": "표준 편차 (SD)", "study_var": f"연구 변동 ({mult:g} × SD)", "pct_study_var": "%연구 변동 (%SV)",
                "pct_tolerance": "%공차 (SV/Toler)"}
        e = e.rename(columns=cols)
        fmts: dict[str, ui.Formatter] = {v: "{:.5f}" for v in list(cols.values())[:2]}
        fmts.update({v: "{:.2f}" for v in list(cols.values())[2:]})
        ui.session_table(e, "Gage 평가", fmts, key_rows=KEY_ROWS, foot=f"구별 범주 수 = {g.ndc}")
        st.download_button("Gage 평가 CSV", vc.join(ev).rename(index=KO_SOURCE).to_csv().encode("utf-8-sig"),
                           f"{key}_gage_eval.csv", "text/csv", key=f"{key}_dl")
    with tabs[2]:
        n_ops, n_tr = s["operator"].nunique(), int(s.groupby(["part", "operator"]).size().iloc[0])
        c = list(st.columns(2))
        k_tr = c[0].slider("한 측정자가 반복하는 횟수", 1, max(10, n_tr), n_tr, key=f"{key}_ktr")
        m_op = c[1].slider("평균하는 측정자 수", 1, max(10, n_ops), n_ops, key=f"{key}_mop")
        vcs = vc["varcomp"]
        v_rep, v_o = float(vcs["Repeatability"]), float(vcs["Operator"])
        v_po, v_part = float(vcs.get("Operator*Part", 0.0)), float(vcs["Part-To-Part"])
        rows = []
        for name, v in [("1회 측정", v_rep + v_o + v_po),
                        (f"측정자 1명 × {k_tr}회 평균", v_rep / k_tr + v_o + v_po),
                        (f"측정자 {m_op}명 × 1회 평균", (v_rep + v_o + v_po) / m_op),
                        (f"측정자 {m_op}명 × {k_tr}회 평균", (v_rep / k_tr + v_o + v_po) / m_op)]:
            p = 100 * np.sqrt(v / (v + v_part))
            rows.append({"절차": name, "측정 SD": np.sqrt(v), "%연구 변동": p,
                         "ndc": int(np.floor(np.sqrt(2) * np.sqrt(v_part / v))) if v > 0 else 0,
                         "판정": f"{charts.STATUS[charts.level(p)][1]} {charts.STATUS[charts.level(p)][2]}",
                         "lv": charts.level(p)})
        ui.session_table(pd.DataFrame(rows).set_index("절차"), "보고값의 기대 측정 변동",
                         {"측정 SD": "{:.5f}", "%연구 변동": "{:.1f}"}, index_name="절차", level_col="lv")
        ui.note("측정자 분산(재현성)은 같은 사람이 여러 번 재도 줄지 않고, 여러 사람의 평균을 내야 줄어듭니다. "
                "분산 성분으로 계산한 기대값이며 실제로 다시 잰 결과가 아닙니다.")
    with tabs[3]:
        c = list(st.columns(3))
        with c[0]:
            ui.kpi("ANOVA %연구 변동", f"{pct_sv:.1f}", "%", f"ndc {g.ndc}", charts.level(pct_sv))
        with c[1]:
            ui.kpi("X̄-R %GRR (AIAG)", f"{x.pct_grr:.1f}", "%", f"ndc {x.ndc}", charts.level(x.pct_grr))
        with c[2]:
            ui.kpi("차이", f"{pct_sv - x.pct_grr:+.1f}", "%p", "X̄-R은 교호작용을 따로 잡지 못합니다", "info")
        xr = pd.DataFrame({"σ": [x.ev, x.av, x.grr, x.pv, x.tv],
                           "% 총 변동": [100 * x.ev / x.tv, 100 * x.av / x.tv, x.pct_grr, 100 * x.pv / x.tv, 100.0]},
                          index=["EV (반복성)", "AV (재현성)", "GRR", "PV (부품)", "TV (총 변동)"])
        ui.session_table(xr, "AIAG 평균-범위법", {"σ": "{:.5f}", "% 총 변동": "{:.1f}"}, index_name="항목",
                         key_rows=("GRR",),
                         foot=f"R̄ = {x.r_bar:.5g} · X̄ DIFF = {x.x_diff:.5g} · Rp = {x.r_part:.5g} · ndc = {x.ndc}")
        ui.note("K1 = 1/d2(r), K2 = 1/d2*(m,1), K3 = 1/d2*(n,1)을 수치 적분으로 구했습니다. 같은 계산이 Excel AIAG 양식에 "
                "수식으로 들어 있습니다.")
    with tabs[4]:
        wide = s.pivot_table(index="part", columns=["operator", "trial"], values="value", aggfunc="first")
        wide = wide.reindex(charts.sorted_parts(s))
        wide.columns = [f"측정자 {col[0]} · {col[1]}회" for col in wide.columns.to_list()]
        st.dataframe(wide.style.format("{:.4g}"), width="stretch")
    with tabs[5]:
        args = (s, unit, title, info, tolerance, alpha, mult)
        c = list(st.columns(2))
        with c[0], st.container(border=True):
            st.markdown("**Excel · AIAG 평균-범위법 양식**")
            ui.note("데이터 수집 시트(측정자 × 반복 행, 부품 열, 평균·범위), Gage R&R 보고서 시트(EV·AV·GRR·PV·TV, "
                    "%TV, %공차, ndc), ANOVA 결과 시트. 계산 칸은 모두 Excel 수식이라 값을 고치면 다시 계산됩니다.")
            st.download_button("Excel 양식 내려받기 (.xlsx)", make_xlsx(*args), f"gage_rr_aiag_{key}.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               key=f"{key}_xlsx", type="primary")
        with c[1], st.container(border=True):
            st.markdown("**PDF · Gage R&R 연구 보고서 (ANOVA)**")
            ui.note("1쪽: 보고서 정보, 판정, 6종 그래프. 2쪽: ANOVA 표, 분산 성분, Gage 평가, X̄-R 참고값, 해석. "
                    "그래프 이미지를 그리느라 처음 한 번은 수십 초 걸립니다.")
            if st.button("PDF 보고서 만들기", key=f"{key}_mkpdf"):
                with st.spinner("그래프를 그리고 PDF를 만드는 중입니다"):
                    st.session_state[f"{key}_pdf"] = (args, *make_pdf(*args))
            made = st.session_state.get(f"{key}_pdf")
            if made is not None and made[0][1:] == args[1:] and made[0][0].equals(s):
                if not made[2]:
                    ui.note("그래프 이미지를 만들지 못해 표만 담았습니다.")
                st.download_button("PDF 내려받기", made[1], f"gage_rr_report_{key}.pdf", "application/pdf",
                                   key=f"{key}_pdf_dl", type="primary")
            elif made is not None:
                ui.note("설정이 바뀌었습니다. 다시 만들어 주세요.")


# ============================================================================ pages
def page_overview() -> None:
    ui.header("측정 시스템 분석 › 개요", "측정 시스템 분석 대시보드",
              "측정값의 흔들림이 부품 사이의 실제 차이에 비해 얼마나 큰지 봅니다. 공개된 실측 데이터 두 개를 같은 코드로 "
              "분석했고, 직접 올린 데이터도 같은 방식으로 계산합니다.")
    d = nist_data()
    comp, gs, unc = d.comp, d.gs, d.unc
    ov, _ = plos_overview()

    ui.section("Gage R&R은 무엇을 보나", "전체 변동 = 부품 간 변동 + 측정 변동(반복성 + 재현성). 측정 변동의 몫이 작아야 합니다")
    c = list(st.columns(3))
    with c[0]:
        ui.kpi("반복성 (Repeatability)", "같은 사람 · 같은 장비", "", "같은 부품을 여러 번 쟀을 때의 차이. 장비 변동(EV)")
    with c[1]:
        ui.kpi("재현성 (Reproducibility)", "사람이 바뀔 때", "", "측정자마다 평균이 다르거나, 부품마다 다르게 읽는 차이(AV)")
    with c[2]:
        ui.kpi("판정 기준 (AIAG)", "10% · 30%", "", "%연구 변동 10% 미만 양호, 10~30% 조건부, 30% 초과 부적합. ndc 5 이상")

    ui.section("NIST 저항률 프로브 (내포 설계)", "프로브 2362, 하루 6회 측정 평균값 기준. 300행 · 웨이퍼 5개 · 6일 · 2회차")
    c = list(st.columns(4))
    sv = gs.pct_study_var
    with c[0]:
        ui.kpi("%연구 변동", f"{sv:.1f}", "%", "웨이퍼 5개 기준", charts.level(sv))
    with c[1]:
        ui.kpi("ndc", f"{gs.ndc}", "", "구별 범주 수", "good" if gs.ndc >= 5 else "bad")
    with c[2]:
        pt = 100 * 6 * comp.reported / 10.0
        ui.kpi("%공차 (가정 ±5%)", f"{pt:.1f}", "%", "규격 ±1%라면 11.5%", charts.level(pt))
    with c[3]:
        ui.kpi("확장 불확도 U (k≈2)", f"{unc.expanded:.3f}", "Ω·cm", f"편향 {d.bsum.mean:+.3f} → 보정 권고", "marginal",
               "편향 보정 필요")

    ui.section("초음파 영상 분석 (교차 설계)", "측정자 3명 × 영상 12~15장 × 3회. 근육 3종 × 측정값 3종 = 9개 연구")
    c = list(st.columns([1.35, 1]))
    with c[0]:
        ui.chart_title("연구별 %연구 변동", "막대 색과 글자 = 판정. 배경 구간 = AIAG 기준")
        ui.plot(charts.studies_bar(ov, height=420), "ov_studies")
    with c[1]:
        ui.chart_title("측정 변동은 어디서 오나", "Gage R&R 분산 중 반복성과 재현성 비중")
        ui.plot(charts.grr_split_chart(ov, height=420), "ov_split")
    n_repro = int((ov["share_repro_in_grr"] > 0.5).sum())
    ui.insight(f"FDI(손 근육)는 영상 사이 차이가 작은데 측정자 간 차이가 커서 세 측정값 모두 부적합입니다. 9개 중 {n_repro}개는 "
               "재현성이 반복성보다 크고, 9개 모두에서 '한 사람이 3번'보다 '세 사람이 1번씩' 재서 평균하는 편이 측정 변동이 "
               "작습니다.")
    ui.note(charts.SOURCE_NIST + " · " + charts.SOURCE_PLOS)


def page_nist() -> None:
    d = nist_data()
    l1, l2, l3, comp, gs = d.l1, d.l2, d.l3, d.comp, d.gs
    ui.header("측정 시스템 분석 › 내포 설계 게이지 연구 (NIST e-Handbook 2.6)", "실리콘 웨이퍼 저항률 프로브",
              "같은 웨이퍼를 하루 6번, 6일 동안, 두 달(회차)에 걸쳐 쟀습니다. 변동을 반복성 → 일간 → 회차 간 세 층으로 나눠 "
              "보고값(6회 평균)의 측정 SD를 구하고, 웨이퍼 간 차이와 규격에 견줘 판정합니다.")
    with st.container(border=True):
        c = list(st.columns([1.2, 1.2, 1]))
        n = c[0].slider("하루 반복 측정 횟수 n", 1, 12, 6, help="현행 절차는 6회 평균")
        spec = c[1].select_slider("가정 규격 (공칭 100 Ω·cm 기준)", ["±1%", "±2%", "±5%", "±10%"], value="±5%",
                                  help="실제 규격을 확인하지 못해 가정한 값입니다")
        c[2].markdown(f'<div class="msa-note" style="margin-top:6px">프로브 {PROBE} · 웨이퍼 5개 · 300행<br>'
                      f'공차 = 규격 폭 전체 (±5% → 10 Ω·cm)</div>', unsafe_allow_html=True)
    tol = 2 * 100 * float(spec.strip("±%")) / 100
    sd_n = float(np.sqrt(comp.s1**2 / n + comp.s_days**2 + comp.s_runs**2))
    var_part = gs.sd_part**2
    sv = 100 * sd_n / np.sqrt(sd_n**2 + var_part)
    pt = 100 * 6 * sd_n / tol
    ndc = int(np.floor(np.sqrt(2) * gs.sd_part / sd_n))
    lv = charts.level(max(sv, pt))
    ui.banner(lv, f"n = {n}회 평균일 때 측정 SD {sd_n:.4f} Ω·cm · %공차 {pt:.1f}% ({spec})",
              f"웨이퍼 간 SD {gs.sd_part:.3f}에 비해 측정 변동은 {sv:.1f}% 수준입니다. 판정은 %연구 변동와 %공차 중 "
              "나쁜 쪽을 따릅니다.")
    k = list(st.columns(5))
    with k[0]:
        ui.kpi("보고값 측정 SD", f"{sd_n:.4f}", "Ω·cm", f"현행 n=6: {comp.reported:.4f}")
    with k[1]:
        ui.kpi("%연구 변동", f"{sv:.2f}", "%", "웨이퍼 간 변동 기준", charts.level(sv))
    with k[2]:
        ui.kpi("%공차", f"{pt:.1f}", "%", f"6σ ÷ 공차 {tol:g} Ω·cm", charts.level(pt))
    with k[3]:
        ui.kpi("ndc", f"{ndc}", "", "웨이퍼 5개로 추정해 불확실성 큼", "good" if ndc >= 5 else "bad")
    with k[4]:
        ui.kpi("1회 측정 SD", f"{comp.single:.4f}", "Ω·cm", "반복성 + 일간 + 회차 간")

    ui.section("변동은 어디서 오나", "보고값 분산을 세 층으로 나눈 비중. 반복성은 n으로 나눈 몫만 남습니다")
    ui.plot(charts.variance_share_chart(nested.Components(comp.s1, comp.s_days, comp.s_runs), repeats=n), "n_share")
    c = list(st.columns(2))
    with c[0]:
        ui.chart_title("층별 표준편차", "로그 축. 측정 보고값 SD와 웨이퍼(부품) 간 SD의 거리가 판정을 결정합니다")
        ui.plot(charts.sd_ladder_chart(comp, gs.sd_part), "n_ladder")
    with c[1]:
        ui.chart_title("반복 횟수의 효과", "n을 늘려도 일간·회차 변동이 바닥이 되어 더 줄지 않습니다")
        ui.plot(charts.repeats_chart(comp.s1, comp.s_days, comp.s_runs, chosen=n), "n_repeats")
    with st.expander("층별 합동 SD 표 (NIST 공개값과 대조)"):
        t = pd.DataFrame([
            {"수준": "level 1 반복성 s1", "이 분석": l1["pooled"].sd, "자유도": l1["pooled"].df,
             "NIST 공개값": "0.0710 (mpc612) / 0.0729 (mpc632)"},
            {"수준": "level 2 일간 포함 s2", "이 분석": l2["pooled"].sd, "자유도": l2["pooled"].df, "NIST 공개값": "0.0362"},
            {"수준": "level 3 장기 s3", "이 분석": l3.sd, "자유도": l3.df, "NIST 공개값": "0.0197"},
            {"수준": "일간 성분 s_days", "이 분석": comp.s_days, "자유도": None, "NIST 공개값": ""},
            {"수준": "회차 간 성분 s_runs", "이 분석": comp.s_runs, "자유도": None, "NIST 공개값": ""},
        ])
        ui.session_table(t.set_index("수준"), "", {"이 분석": "{:.4f}", "자유도": "{:.0f}"}, index_name="수준")

    ui.section("프로브 비교", "같은 웨이퍼를 다섯 프로브로 잰 결과. 어느 프로브를 쓰고 어떻게 보정할지 정합니다")
    c = list(st.columns(2))
    with c[0]:
        ui.chart_title("프로브별 편향", "0 = 다섯 프로브 평균. 2362는 10개 값이 모두 0보다 작습니다")
        ui.plot(charts.probe_bias_chart(d.bias), "n_bias")
    with c[1]:
        ui.chart_title("프로브별 반복성", "점 = 회차별 합동 SD, 세로 막대 = 합동. 왼쪽일수록 정밀")
        ui.plot(charts.probe_repeatability_chart(d.rep), "n_rep")
    with st.expander("프로브별 수치"):
        ui.session_table(d.probes.set_index("프로브"), "", {"반복성 s1": "{:.4f}", "일간 포함 s2": "{:.4f}",
                         "장기 s3": "{:.4f}", "평균 편향": "{:+.4f}", "편향 t": "{:.2f}", "편향 p": "{:.2g}"},
                         index_name="프로브", key_rows=(str(PROBE),))

    ui.section("확인 표준 관리도", "확인 표준 웨이퍼 137을 25회 측정. 측정 시스템이 시간에 따라 안정한지 봅니다")
    ch = d.charts
    ui.plot(charts.check_standard_chart(d.chk, ch), "n_chk")
    ui.note(f"위치 한계 밖 {len(ch.out_location)}점, 정밀도 한계 밖 {len(ch.out_precision)}점. 두 차트 모두 약 95% 한계라 "
            "25점 중 1~2점은 우연히 벗어날 수 있고, 추세나 연속 이탈은 없습니다. NIST도 관리 상태로 판정했습니다.")

    ui.section("불확도 예산 (Type A)", "u² = (5/6)·s2² + s3² + s_probe²/10, 자유도는 Welch–Satterthwaite")
    unc, b = d.unc, d.bsum
    c = list(st.columns([1, 1, 1, 1.4]))
    with c[0]:
        ui.kpi("표준 불확도 u", f"{unc.u:.4f}", "Ω·cm")
    with c[1]:
        ui.kpi("유효 자유도 ν", f"{unc.nu:.0f}", "", f"k = t(0.975, ν) = {unc.k:.3f}")
    with c[2]:
        ui.kpi("확장 불확도 U", f"{unc.expanded:.4f}", "Ω·cm", "95% 수준")
    with c[3]:
        ui.kpi(f"프로브 {PROBE} 편향", f"{b.mean:+.4f}", "Ω·cm",
               f"U의 {abs(b.mean) / unc.expanded * 100:.0f}% 크기, t = {b.t:.1f}. 평균 편향을 보정하고 보정의 불확도를 예산에 넣습니다",
               "marginal", "보정 권고")
    ui.plot(charts.uncertainty_chart(unc.terms), "n_unc")
    ui.note(charts.SOURCE_NIST + ". 측정자는 회차와 겹쳐(교락) 이 데이터로 측정자 재현성을 따로 볼 수 없습니다.")


def page_crossed() -> None:
    ui.header("측정 시스템 분석 › 교차 Gage R&R (ANOVA 방법)", "초음파 영상 분석의 측정자 연구",
              "측정자 3명이 같은 초음파 영상에서 근육 두께·단면적·에코 강도를 3번씩 측정했습니다. 연구를 고르면 Minitab "
              "Gage R&R 보고서와 같은 순서로 판정, 변동 성분, 6종 그래프, ANOVA 표를 보여 줍니다.")
    ov, prot = plos_overview()
    with st.container(border=True):
        c = list(st.columns([1, 1, 2]))
        mu = c[0].selectbox("근육", charts.MUSCLES, index=2, format_func=lambda m: charts.MUSCLE_KO[m])
        me = c[1].selectbox("측정값", charts.MEASURES, format_func=lambda m: charts.MEASURE_KO[m])
        row = ov[(ov["muscle"] == mu) & (ov["measure"] == me)].iloc[0]
        c[2].markdown(
            '<div class="msa-note" style="margin-top:4px">9개 연구 한눈에 보기<br>'
            + " ".join(ui.badge_html(charts.level(sv_), f"{mu_} {charts.MEASURE_KO[me_]} {sv_:.0f}%")
                       for mu_, me_, sv_ in zip(ov["muscle"], ov["measure"], ov["pct_sv_grr"], strict=True))
            + "</div>", unsafe_allow_html=True)
    s = io.plos_study(plos_data(), mu, me)
    crossed_report(s, charts.UNIT[me], f"{charts.MUSCLE_KO[mu]} {charts.MEASURE_KO[me]}, 영상 "
                   f"{s['part'].nunique()}장 × 측정자 3명 × 3회", f"plos_{mu}_{me}")

    ui.section("ICC와 Gage R&R은 다른 질문에 답합니다",
               "논문은 ICC(2,k)가 대부분 0.98 이상이라는 근거로 신뢰할 수 있다고 결론지었습니다")
    mat = s.groupby(["part", "operator"])["value"].mean().unstack().to_numpy()
    icc = crossed.icc_2k(mat)
    paper_icc, paper_sem = PAPER_TABLE2[(mu, me)]
    c = list(st.columns(4))
    with c[0]:
        ui.kpi("ICC(2,k) · 논문", f"{paper_icc:.3f}", "", "측정자 3명 평균값의 일관성", "info")
    with c[1]:
        same = abs(icc.icc - paper_icc) < 2.5e-3
        ui.kpi("ICC(2,k) · 이 계산", f"{icc.icc:.3f}", "", "논문과 같음" if same else "논문과 다름 (계산식 미공개)", "info")
    with c[2]:
        ui.kpi("%연구 변동 (1회 측정)", f"{row.pct_sv_grr:.1f}", "%", "한 사람이 한 번 잰 값의 측정 변동",
               charts.level(row.pct_sv_grr))
    with c[3]:
        ui.kpi("SEM = √MS_E", f"{icc.sem:.4g}", charts.UNIT[me], f"논문 {paper_sem:g} · 9개 모두 일치", "info")
    ui.insight("ICC(2,k)는 3명 평균을 쓸 때의 신뢰도이고, 부품 차이가 클수록 높아집니다. 현장에서 한 사람이 한 번 재서 "
               "판정한다면 그 값의 변동은 %연구 변동가 보여 줍니다. VL·RF 근두께는 ICC가 0.98 이상인데도 %연구 변동가 "
               "18~20%(조건부)입니다. 평균 방식에 따른 차이는 '측정 절차 시뮬레이션' 탭에서 바꿔 볼 수 있습니다.")

    ui.section("9개 연구 비교")
    c = list(st.columns(2))
    with c[0]:
        ui.chart_title("평균 방식별 기대 %연구 변동", "같은 분산 성분으로 계산. 빨간 사각형(3명 평균)이 파란 원(1명 3회)보다 왼쪽이면 사람을 늘리는 편이 낫습니다")
        ui.plot(charts.protocols_chart(prot, height=440), "c_prot")
    with c[1]:
        ui.chart_title("ANOVA vs X̄-R", "교호작용이 유의한 데이터에서 X̄-R은 측정 변동을 작게 잡습니다")
        ui.plot(charts.method_compare_chart(ov, height=440), "c_method")
    ui.note(charts.SOURCE_PLOS + ". 부품 = 이미 찍어 둔 영상이라 촬영할 때의 변동은 들어 있지 않습니다.")


TEMPLATE = pd.DataFrame(
    [{"part": f"P{p}", "operator": o, "trial": t, "value": round(10 + 0.5 * p + 0.05 * (o == "B") + 0.02 * t, 3)}
     for p in range(1, 11) for o in ["A", "B", "C"] for t in (1, 2)])


def read_upload(raw: bytes) -> pd.DataFrame | None:
    """CSV in UTF-8 or CP949. Shows a message and returns None when the file cannot be read."""
    for enc in ("utf-8-sig", "cp949"):
        try:
            df = pd.read_csv(stdio.BytesIO(raw), encoding=enc)
        except UnicodeDecodeError:
            continue
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as e:
            ui.banner("bad", "CSV를 읽지 못했습니다", f"쉼표로 구분된 표 형식인지 확인해 주세요. ({type(e).__name__})")
            return None
        if df.shape[1] < 2 or df.empty:
            ui.banner("bad", "열이나 행이 부족합니다", f"읽은 크기: {df.shape[0]}행 × {df.shape[1]}열")
            return None
        return df
    ui.banner("bad", "글자 인코딩을 알 수 없습니다", "UTF-8 또는 CP949(엑셀 기본 저장)로 저장해 주세요.")
    return None


def page_upload() -> None:
    ui.header("도구 › 내 데이터 분석", "내 데이터로 Gage R&R",
              "부품 × 측정자 × 반복이 모두 채워진 교차 설계 CSV를 올리면 같은 보고서를 만듭니다. 계산은 이 앱 안에서만 "
              "이뤄지고 파일은 저장하지 않습니다.")
    c = list(st.columns([1.4, 1]))
    with c[0]:
        up = st.file_uploader("CSV 파일 (UTF-8 또는 CP949)", type=["csv"])
    with c[1]:
        st.markdown("**필요한 열**")
        ui.note("부품 열 · 측정자 열 · 측정값 열 (반복 번호 열은 있으면 사용). 열 이름은 올린 뒤 고릅니다. "
                "모든 부품 × 측정자 칸의 반복 수가 같아야 합니다.")
        st.download_button("양식 CSV 내려받기 (형식 예시용 가상 값)", TEMPLATE.to_csv(index=False).encode("utf-8-sig"),
                           "gage_rr_template.csv", "text/csv")
    if up is None:
        ui.banner("info", "파일을 올리면 분석을 시작합니다",
                  "공차를 알면 보고서 상단의 '공차 입력'을 켜서 %공차도 함께 보세요. 합부 판정용 게이지라면 "
                  "%공차가 기준입니다.")
        return
    df = read_upload(up.getvalue())
    if df is None:
        return
    cols = list(df.columns)

    def guess(names: list[str], fallback: int) -> int:
        for i, col in enumerate(cols):
            if str(col).strip().lower() in names:
                return i
        return min(fallback, len(cols) - 1)

    with st.container(border=True):
        c = list(st.columns(5))
        pc = c[0].selectbox("부품 열", cols, index=guess(["part", "부품", "sample", "시료"], 0))
        oc = c[1].selectbox("측정자 열", cols, index=guess(["operator", "측정자", "appraiser", "측정자"], 1))
        vc_ = c[2].selectbox("측정값 열", cols, index=guess(["value", "측정값", "measurement", "y"], len(cols) - 1))
        tc = c[3].selectbox("반복 열", ["(없음)", *cols], index=1 + guess(["trial", "반복", "replicate"], 2)
                            if any(str(x).lower() in ("trial", "반복", "replicate") for x in cols) else 0)
        unit = c[4].text_input("단위", "")
    s = pd.DataFrame({"part": df[pc].astype(str), "operator": df[oc].astype(str),
                      "value": pd.to_numeric(df[vc_], errors="coerce")})
    s["trial"] = df[tc].astype(str) if tc != "(없음)" else s.groupby(["part", "operator"]).cumcount().add(1).astype(str)
    bad = int(s["value"].isna().sum())
    if bad:
        ui.banner("bad", f"측정값이 숫자가 아닌 행 {bad}개", "해당 행을 고치거나 지운 뒤 다시 올려 주세요.")
        return
    counts = s.groupby(["part", "operator"]).size()
    p, o = s["part"].nunique(), s["operator"].nunique()
    if len(counts) != p * o or counts.nunique() != 1 or counts.iloc[0] < 2 or o < 2 or p < 2:
        ui.banner("bad", "균형 교차 설계가 아닙니다",
                  f"부품 {p}개 × 측정자 {o}명 = {p * o}칸 중 {len(counts)}칸에 데이터가 있고, 칸별 반복 수는 "
                  f"{sorted(counts.unique().tolist())}입니다. 모든 칸에 같은 수(2 이상)의 반복이 필요합니다.")
        return
    st.caption(f"부품 {p}개 × 측정자 {o}명 × 반복 {int(counts.iloc[0])}회 = {len(s)}행")
    crossed_report(s, unit, f"올린 데이터 ({up.name})", "upload")


EXAMPLE_NOTE = "가상 예시 데이터: 형식과 계산을 보여 주기 위해 만든 값입니다. 실제 검사 결과가 아닙니다."


@st.cache_data(show_spinner=False)
def attribute_example() -> pd.DataFrame:
    rng = np.random.default_rng(20261223)
    truth = np.array(["합격"] * 12 + ["불합격"] * 8)
    rng.shuffle(truth)
    hard = set(rng.choice(20, 5, replace=False).tolist())
    rows = []
    for a, err in [("검사원 A", 0.05), ("검사원 B", 0.12), ("검사원 C", 0.25)]:
        for t in (1, 2):
            for i, std in enumerate(truth):
                e = err * (3 if i in hard else 1)
                flip = rng.random() < e
                resp = ("불합격" if std == "합격" else "합격") if flip else std
                rows.append({"sample": f"S{i + 1:02d}", "appraiser": a, "trial": t, "response": resp, "standard": std})
    return pd.DataFrame(rows)


def page_attribute() -> None:
    ui.header("도구 › 계수형 일치성 분석", "계수형 측정 시스템 (합격/불합격 판정)",
              "검사원이 같은 시료를 반복 판정할 때 자기 자신과, 서로, 그리고 기준값과 얼마나 일치하는지 봅니다. "
              "Fleiss kappa, 일치율과 정확 신뢰구간(Clopper–Pearson)을 Minitab과 같은 방식으로 계산합니다.")
    c = list(st.columns([1.4, 1]))
    with c[0]:
        up = st.file_uploader("CSV 파일: sample, appraiser, trial, response, (standard)", type=["csv"], key="attr_up")
    with c[1]:
        ui.note("공개 조건이 분명한 실데이터를 찾지 못해, 업로드가 없으면 가상 예시로 계산 방식을 보여 줍니다. "
                "kappa 계산은 Fleiss 공개 예제와 Minitab 출력으로 검증했습니다.")
    if up is not None:
        read = read_upload(up.getvalue())
        if read is None:
            return
        df = read
        need = {"sample", "appraiser", "trial", "response"}
        if not need <= set(df.columns):
            ui.banner("bad", "열 이름을 확인해 주세요", f"필요: {', '.join(sorted(need))} (+ 선택 standard)")
            return
        src = f"올린 데이터 ({up.name})"
    else:
        df = attribute_example()
        src = "가상 예시"
        ui.banner("info", EXAMPLE_NOTE, "시료 20개 × 검사원 3명 × 2회, 기준값 포함.")
    has_std = "standard" in df.columns
    res = attribute.attribute_agreement(df, standard="standard" if has_std else None)

    def kappa_level(k: float) -> str:
        return "good" if k > 0.75 else ("marginal" if k >= 0.4 else "bad")

    b_agree, b_kappa, _ = res.between
    k = list(st.columns(3))
    with k[0]:
        ui.kpi("검사원 간 Fleiss kappa", f"{b_kappa.kappa:.3f}", "", "0.75 초과 양호, 0.4 미만 부적합",
               kappa_level(b_kappa.kappa))
    with k[1]:
        ui.kpi("검사원 간 일치율", f"{b_agree.percent:.1f}", "%",
               f"{b_agree.matched}/{b_agree.inspected} 시료 · 95% CI {b_agree.ci[0]:.1f}~{b_agree.ci[1]:.1f}")
    if res.all_vs_standard is not None:
        a_agree, a_kappa, _ = res.all_vs_standard
        with k[2]:
            ui.kpi("전체 vs 기준 kappa", f"{a_kappa.kappa:.3f}", "",
                   f"모두 기준과 일치한 시료 {a_agree.percent:.1f}%", kappa_level(a_kappa.kappa))

    rows = []
    for a, (ag, kp, _) in res.within.items():
        rows.append({"appraiser": a, "kind": "자기 일치 (반복 간)", "percent": ag.percent, "lo": ag.ci[0], "hi": ag.ci[1],
                     "kappa": kp.kappa})
    for a, (ag, kp, _) in res.vs_standard.items():
        rows.append({"appraiser": a, "kind": "기준값 대비", "percent": ag.percent, "lo": ag.ci[0], "hi": ag.ci[1],
                     "kappa": kp.kappa})
    t = pd.DataFrame(rows)
    ui.section("검사원별 일치율", "점 = 일치율, 세로 막대 = 95% 정확 신뢰구간. 시료 수가 적으면 구간이 넓습니다")
    ui.plot(charts.agreement_chart(t), "attr_chart")
    show = t.rename(columns={"appraiser": "검사원", "kind": "구분", "percent": "일치율 %", "lo": "CI 하한",
                             "hi": "CI 상한", "kappa": "kappa"})
    show["lv"] = [kappa_level(v) for v in show["kappa"]]
    show["판정"] = [f"{ui.VERDICT[x]['icon']} {ui.VERDICT[x]['label']}" for x in show["lv"]]
    show.index = [f"{a} · {k}" for a, k in zip(show.pop("검사원"), show.pop("구분"), strict=True)]
    ui.session_table(show, "검사원별 일치성", {"일치율 %": "{:.1f}", "CI 하한": "{:.1f}", "CI 상한": "{:.1f}",
                     "kappa": "{:.3f}"}, index_name="검사원 · 구분", level_col="lv")
    ui.note(f"자료: {src}. 판정 기준은 AIAG 관행(kappa 0.75 초과 양호).")


def page_verify() -> None:
    ui.header("참고 › 계산 검증", "계산 검증",
              "이 대시보드의 숫자는 공개 출력과 대조하는 자동 테스트 63개를 통과한 코드로 계산합니다. 맞추지 못한 항목도 "
              "그대로 남겼습니다.")
    rows = [
        ("NIST 2.6.1 level 2 합동 SD", "0.0362", "0.0362", "good"),
        ("NIST 2.6.1 level 3 합동 SD", "0.0197", "0.0196", "good"),
        ("NIST 2.6.3 불확도 u · ν · U", "0.0388 · 42 · 0.078", "0.0388 · 42 · 0.078", "good"),
        ("NIST 프로브 편향표 (MPC61A)", "25행", "±0.0001 이내", "good"),
        ("Minitab 교차 Gage R&R 예제", "분산 성분 · %SV · %Tol · ndc", "일치", "good"),
        ("AIAG K1·K2·K3, d2·d3", "공개 표", "수치 적분으로 일치", "good"),
        ("Cleary 2022 Table 2 SEM", "9개", "9개 일치", "good"),
        ("Fleiss·Cohen kappa 공개 예제", "0.210 등", "일치", "good"),
        ("NIST level 1 반복성", "0.0710 (mpc612) / 0.0729 (mpc632)", "0.0729", "marginal"),
        ("Cleary 2022 Table 2 ICC", "9개", "5개 일치, 4개 다름", "marginal"),
    ]
    t = pd.DataFrame(rows, columns=["항목", "공개값", "이 구현", "lv"])
    t["상태"] = [f"{ui.VERDICT[x]['icon']} {'일치' if x == 'good' else '불일치 기록'}" for x in t["lv"]]
    ui.session_table(t.set_index("항목"), "공개값 대조", index_name="항목", level_col="lv")
    ui.section("맞추지 못한 것")
    ui.insight("NIST level 1: 같은 핸드북 안에서 분석 페이지(mpc612)는 0.0710, 불확도 예산(mpc632)은 0.0729입니다. "
               "이 구현은 0.0729이며, 0.0710이 나오는 계산은 찾지 못했습니다.")
    ui.insight("ICC: 9개 중 4개가 논문값과 다릅니다. SEM은 9개 모두 같아 데이터는 바르게 읽은 것으로 봅니다.")
    ui.insight("원본 파일 오류: 초음파 원본의 'Rater 2' 시트에서 RF11~15 다섯 행의 열 배치가 다릅니다. 같은 파일의 합본 "
               "시트를 써서 해결했고, 테스트로 그 차이를 고정했습니다.")


# ============================================================================ navigation
with st.sidebar:
    st.markdown('<div class="msa-brand">📏 Gage R&R</div><div class="msa-brand-sub">측정 시스템 분석 · MSA<br>'
                "NIST 내포 설계 · 교차 ANOVA · 계수형 kappa</div>", unsafe_allow_html=True)

pages = st.navigation({
    "분석": [st.Page(page_overview, title="개요", icon=":material/dashboard:", url_path="overview", default=True),
           st.Page(page_nist, title="NIST 내포 설계", icon=":material/stacked_line_chart:", url_path="nist"),
           st.Page(page_crossed, title="교차 Gage R&R", icon=":material/grid_on:", url_path="crossed")],
    "도구": [st.Page(page_upload, title="내 데이터 분석", icon=":material/upload_file:", url_path="upload"),
           st.Page(page_attribute, title="계수형 일치도", icon=":material/rule:", url_path="attribute")],
    "참고": [st.Page(page_verify, title="계산 검증", icon=":material/verified:", url_path="verify")],
})

with st.sidebar:
    st.divider()
    ui.note("판정 기준: AIAG MSA 4판 관행. %연구 변동 10% 미만 양호, 10~30% 조건부, 30% 초과 부적합, ndc 5 이상.")
    ui.note("코드: github.com/kasangyong/gage-rr-msa (MIT)")

pages.run()
