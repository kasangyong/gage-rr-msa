"""Crossed Gage R&R on Cleary et al. (2022): 3 muscles x 3 measures = 9 studies,
parts = images (15, 15, 12), operators = 3 raters, 3 trials.

Outputs: reports/tables/plos_*.csv, reports/tables/plos_summary.json, reports/figures/plos_*.png
Usage: python scripts/run_crossed_plos.py
"""

from __future__ import annotations

import json

import pandas as pd

from msa import charts, crossed, io

TABLES = io.ROOT / "reports" / "tables"
FIGS = io.ROOT / "reports" / "figures"
MUSCLES, MUSCLE_KO, MEASURES, MEASURE_KO, UNIT = (charts.MUSCLES, charts.MUSCLE_KO, charts.MEASURES,
                                                charts.MEASURE_KO, charts.UNIT)


study = io.plos_study


def summarize(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    rows = []
    detail: dict[str, dict[str, object]] = {}
    for mu in MUSCLES:
        for me in MEASURES:
            s = study(df, mu, me)
            g = crossed.gage_rr_anova(s, alpha_remove=0.05)
            g25 = crossed.gage_rr_anova(s, alpha_remove=0.25)
            x = crossed.gage_rr_xbar_r(s)
            ev, vc = g.evaluation, g.varcomp
            row = {
                "muscle": mu, "measure": me, "parts": s["part"].nunique(),
                "p_interaction": float(g.anova_full.loc["Part * Operator", "p"]),
                "interaction_removed": g.interaction_removed,
                "sd_repeatability": float(ev.loc["Repeatability", "sd"]),
                "sd_reproducibility": float(ev.loc["Reproducibility", "sd"]),
                "sd_grr": float(ev.loc["Total Gage R&R", "sd"]),
                "sd_part": float(ev.loc["Part-To-Part", "sd"]),
                "pct_sv_grr": float(ev.loc["Total Gage R&R", "pct_study_var"]),
                "pct_sv_repeatability": float(ev.loc["Repeatability", "pct_study_var"]),
                "pct_sv_reproducibility": float(ev.loc["Reproducibility", "pct_study_var"]),
                "pct_contrib_grr": float(vc.loc["Total Gage R&R", "pct_contribution"]),
                "share_repro_in_grr": float(vc.loc["Reproducibility", "varcomp"] / vc.loc["Total Gage R&R", "varcomp"]),
                "ndc": g.ndc,
                "p_operator": float((g.anova_reduced if g.anova_reduced is not None else g.anova_full)
                                    .loc["Operator", "p"]),
                "pct_sv_grr_alpha025": float(g25.evaluation.loc["Total Gage R&R", "pct_study_var"]),
                "ndc_alpha025": g25.ndc,
                "interaction_removed_alpha025": g25.interaction_removed,
                "xbar_r_pct_grr": x.pct_grr,
                "xbar_r_ndc": x.ndc,
            }
            rows.append(row)
            key = f"{mu}_{me}"
            detail[key] = {
                "anova_full": g.anova_full.round(6).reset_index().to_dict(orient="records"),
                "anova_reduced": None if g.anova_reduced is None
                else g.anova_reduced.round(6).reset_index().to_dict(orient="records"),
                "varcomp": g.varcomp.round(8).reset_index().to_dict(orient="records"),
                "evaluation": g.evaluation.round(6).reset_index().to_dict(orient="records"),
                "xbar_r": {k: float(v) for k, v in x.__dict__.items()},
            }
    return pd.DataFrame(rows), detail


def fig_summary(t: pd.DataFrame) -> None:
    n_good = int((t["pct_sv_grr"] < 10).sum())
    n_bad = int((t["pct_sv_grr"] > 30).sum())
    charts.export(
        charts.studies_bar(t), FIGS / "plos_summary.png",
        "영상 분석 측정 시스템 평가: 9개 연구",
        f"9개 중 {n_good}개 양호(10% 미만), {n_bad}개 부적합(30% 초과). FDI는 세 측정값 모두 부적합",
        "평가자 3명 × 영상 12~15개 × 3회, ANOVA 방식. 배경 구간 = AIAG 관행 기준(10%, 30%)",
        "부품 = 이미 찍어 둔 초음파 영상. 촬영(탐촉자 위치·압력) 변동은 이 평가에 들어 있지 않다 · " + charts.SOURCE_PLOS,
    )


def fig_six_pack(s: pd.DataFrame, g: crossed.GageRR, title: str, unit: str, path_name: str) -> None:
    """Minitab Gage R&R six-pack layout: components, by part, R chart, by operator, Xbar chart, interaction."""
    ev = g.evaluation
    p_int = float(g.anova_full.loc["Part * Operator", "p"])
    charts.export(
        charts.sixpack(s, g, unit), FIGS / path_name,
        f"Gage R&R 6종 그래프: {title}",
        f"%Study Var {ev.loc['Total Gage R&R', 'pct_study_var']:.1f}% "
        f"(반복성 {ev.loc['Repeatability', 'pct_study_var']:.1f}%, "
        f"재현성 {ev.loc['Reproducibility', 'pct_study_var']:.1f}%), ndc {g.ndc}",
        f"ANOVA 방식, 교호작용 p = {p_int:.3f} ({'제거' if g.interaction_removed else '유지'}, 기준 α = {g.alpha_remove}). "
        "변동 성분 막대: 파랑 %기여, 빨강 %Study Var",
        charts.SOURCE_PLOS, width=1200,
    )


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df = io.load_plos_ultrasound()
    t, detail = summarize(df)
    t.to_csv(TABLES / "plos_gage_rr.csv", index=False)
    (TABLES / "plos_detail.json").write_text(json.dumps(detail, indent=1, ensure_ascii=False), encoding="utf-8")
    fig_summary(t)
    # six-pack for the worst study (rule fixed before looking: highest %Study Var) and the best
    worst = t.loc[t["pct_sv_grr"].idxmax()]
    best = t.loc[t["pct_sv_grr"].idxmin()]
    for r, name in [(worst, "plos_sixpack_worst.png"), (best, "plos_sixpack_best.png")]:
        s = study(df, r["muscle"], r["measure"])
        g = crossed.gage_rr_anova(s)
        fig_six_pack(s, g, f"{MUSCLE_KO[r['muscle']]} {MEASURE_KO[r['measure']]}", UNIT[r["measure"]], name)
    pd.set_option("display.width", 250)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
