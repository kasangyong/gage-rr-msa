"""Crossed Gage R&R on Cleary et al. (2022): 3 muscles x 3 measures = 9 studies,
parts = images (15, 15, 12), operators = 3 raters, 3 trials.

Outputs: reports/tables/plos_*.csv, reports/tables/plos_summary.json, reports/figures/plos_*.png
Usage: python scripts/run_crossed_plos.py
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from msa import crossed, io, plotting

TABLES = io.ROOT / "reports" / "tables"
FIGS = io.ROOT / "reports" / "figures"
MUSCLES = ["VL", "RF", "FDI"]
MUSCLE_KO = {"VL": "외측광근(VL)", "RF": "대퇴직근(RF)", "FDI": "제1배측골간근(FDI)"}
MEASURES = ["thickness", "area", "echo"]
MEASURE_KO = {"thickness": "근두께", "area": "단면적", "echo": "에코 강도"}
UNIT = {"thickness": "cm", "area": "cm²", "echo": "AU"}


def study(df: pd.DataFrame, muscle: str, measure: str) -> pd.DataFrame:
    s = df[(df["muscle"] == muscle) & (df["measure"] == measure)]
    return s.rename(columns={"image": "part", "rater": "operator"})[["part", "operator", "trial", "value"]]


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
    fig, ax = plt.subplots(figsize=(7.6, 4.0))
    labels, vals, colors = [], [], []
    for mu in MUSCLES:
        for me in MEASURES:
            r = t[(t["muscle"] == mu) & (t["measure"] == me)].iloc[0]
            labels.append(f"{mu} {MEASURE_KO[me]}")
            vals.append(r["pct_sv_grr"])
            colors.append(plotting.verdict_color(r["pct_sv_grr"]))
    y = np.arange(len(labels))[::-1]
    ax.barh(y, vals, color=colors, height=0.62)
    for yi, v, n in zip(y, vals, t["ndc"], strict=True):
        ax.text(v + 1, yi, f"{v:.1f}%  (ndc {n})", va="center", fontsize=9)
    ax.set_yticks(y, labels)
    for xline in (10, 30):
        ax.axvline(xline, color=plotting.NEUTRAL, ls="--", lw=1)
    ax.set_xlim(0, max(vals) * 1.35)
    ax.set_xlabel("%Study Var (측정 시스템 SD / 전체 SD × 100)")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    n_good = int((t["pct_sv_grr"] < 10).sum())
    n_bad = int((t["pct_sv_grr"] > 30).sum())
    plotting.headline(fig, "영상 분석 측정 시스템 평가: 9개 연구",
                      "평가자 3명 × 영상 12~15개 × 3회. 점선 10%·30% = AIAG 관행 기준. 초록 < 10%, 노랑 10~30%, 빨강 > 30%",
                      f"9개 중 {n_good}개가 10% 미만, {n_bad}개가 30% 초과")
    plotting.source(fig, plotting.SOURCE_PLOS,
                    "부품 = 이미 찍어 둔 초음파 영상. 촬영(탐촉자 위치·압력) 변동은 이 평가에 들어 있지 않다")
    plotting.save(fig, FIGS / "plos_summary.png")


def fig_six_pack(s: pd.DataFrame, g: crossed.GageRR, title: str, unit: str, path_name: str) -> None:
    """Minitab Gage R&R six-pack layout: components, R chart, Xbar chart, by part, by operator, interaction."""
    fig, axes = plt.subplots(3, 2, figsize=(9.6, 9.0))
    a = axes.ravel()
    ops = sorted(s["operator"].unique())
    parts = sorted(s["part"].unique(), key=lambda p: int("".join(ch for ch in p if ch.isdigit())))
    colors = {o: plotting.SERIES[i] for i, o in enumerate(ops)}

    # 1. components of variation (%Contribution and %Study Var)
    names = ["Total Gage R&R", "Repeatability", "Reproducibility", "Part-To-Part"]
    ko = ["측정 전체", "반복성", "재현성", "부품 간"]
    x = np.arange(len(names))
    a[0].bar(x - 0.18, g.varcomp.loc[names, "pct_contribution"], width=0.34, color=plotting.SERIES[0],
             label="%기여")
    a[0].bar(x + 0.18, g.evaluation.loc[names, "pct_study_var"], width=0.34, color=plotting.SERIES[1],
             label="%Study Var")
    a[0].set_xticks(x, ko)
    a[0].set_ylabel("%")
    a[0].legend(loc="upper left")
    a[0].set_title("변동 성분")

    # 2-3. R and Xbar charts by operator (subgroup = part within operator)
    cell = s.groupby(["operator", "part"])["value"].agg(["mean", lambda v: v.max() - v.min()])
    cell.columns = ["mean", "range"]
    r_bar = cell["range"].mean()
    r = s.groupby(["operator", "part"]).size().iloc[0]
    d4 = {2: 3.267, 3: 2.574}[int(r)]
    a2_ = {2: 1.880, 3: 1.023}[int(r)]
    xbb = s["value"].mean()
    pos = 0
    for o in ops:
        c = cell.loc[o].reindex(parts)
        idx = np.arange(pos, pos + len(parts))
        a[2].plot(idx, c["range"], marker="o", ms=3, color=colors[o])
        a[4].plot(idx, c["mean"], marker="o", ms=3, color=colors[o])
        pos += len(parts)
    a[2].axhline(r_bar, color=plotting.NEUTRAL, lw=1)
    a[2].axhline(d4 * r_bar, color=plotting.NEUTRAL, ls="--", lw=1)
    a[2].set_title("평가자별 R 관리도 (점 = 영상 1개의 3회 범위)")
    a[2].set_ylabel(f"범위 ({unit})")
    a[4].axhline(xbb, color=plotting.NEUTRAL, lw=1)
    for lim in (xbb + a2_ * r_bar, xbb - a2_ * r_bar):
        a[4].axhline(lim, color=plotting.NEUTRAL, ls="--", lw=1)
    a[4].set_title("평가자별 X̄ 관리도 (한계 밖이 많을수록 부품 구별이 잘 됨)")
    a[4].set_ylabel(f"평균 ({unit})")
    for ax_ in (a[2], a[4]):
        ax_.set_xticks([len(parts) * i + len(parts) / 2 for i in range(len(ops))], [f"평가자 {o}" for o in ops])

    # 4. by part
    pm = s.groupby("part")["value"]
    for i, p in enumerate(parts):
        v = s.loc[s["part"] == p, "value"]
        a[1].scatter(np.full(len(v), i), v, s=8, color=plotting.NEUTRAL, alpha=0.6)
    a[1].plot(range(len(parts)), pm.mean().reindex(parts), marker="o", ms=4, color=plotting.TEXT)
    a[1].set_xticks(range(len(parts)), parts, rotation=90, fontsize=7.5)
    a[1].set_title("영상별 측정값")
    a[1].set_ylabel(unit)

    # 5. by operator
    data = [s.loc[s["operator"] == o, "value"].to_numpy() for o in ops]
    bp = a[3].boxplot(data, patch_artist=True, widths=0.5)
    for patch, o in zip(bp["boxes"], ops, strict=True):
        patch.set_facecolor(colors[o])
        patch.set_alpha(0.5)
    a[3].set_xticks(range(1, len(ops) + 1), [f"평가자 {o}" for o in ops])
    a[3].set_title("평가자별 측정값")
    a[3].set_ylabel(unit)

    # 6. interaction
    for o in ops:
        m = s[s["operator"] == o].groupby("part")["value"].mean().reindex(parts)
        a[5].plot(range(len(parts)), m, marker="o", ms=3, color=colors[o], label=f"평가자 {o}")
    a[5].set_xticks(range(len(parts)), parts, rotation=90, fontsize=7.5)
    a[5].set_title("평가자 × 영상 교호작용")
    a[5].set_ylabel(f"평균 ({unit})")
    a[5].legend(loc="upper left", ncols=3, fontsize=8)

    fig.tight_layout(h_pad=2.0)
    ev = g.evaluation
    p_int = float(g.anova_full.loc["Part * Operator", "p"])
    plotting.headline(
        fig, f"Gage R&R 6종 그래프: {title}",
        f"ANOVA 방식, 교호작용 p = {p_int:.3f}"
        f" ({'제거' if g.interaction_removed else '유지'}, 기준 α = {g.alpha_remove})",
        f"%Study Var {ev.loc['Total Gage R&R', 'pct_study_var']:.1f}% "
        f"(반복성 {ev.loc['Repeatability', 'pct_study_var']:.1f}%, "
        f"재현성 {ev.loc['Reproducibility', 'pct_study_var']:.1f}%), ndc {g.ndc}",
    )
    plotting.source(fig, plotting.SOURCE_PLOS)
    plotting.save(fig, FIGS / path_name)


def main() -> None:
    plotting.setup()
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
