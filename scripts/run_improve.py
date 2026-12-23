"""Improve phase: what changes to the measurement procedure would buy.

NIST: SD of the reported value vs number of repeats n (sqrt(s1^2/n + s_days^2 + s_runs^2)),
      and the effect of the probe-2362 bias correction on the uncertainty.
PLOS: measurement SD under averaging protocols, from the ANOVA variance components:
      single reading            s2_rep + s2_O + s2_PO
      1 rater, mean of k trials s2_rep/k + s2_O + s2_PO
      mean of m raters x 1      (s2_rep + s2_O + s2_PO)/m
      Exploratory (chosen after seeing the six-pack): FDI studies without rater 2.

Outputs: reports/tables/improve_*.csv, reports/tables/improve_summary.json, reports/figures/improve_*.png
Usage: python scripts/run_improve.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from msa import charts, crossed, io, nested

TABLES = io.ROOT / "reports" / "tables"
FIGS = io.ROOT / "reports" / "figures"
PROBE = 2362
MEASURE_KO = {"thickness": "근두께", "area": "단면적", "echo": "에코 강도"}


def nist_repeats(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    l1, l2, l3 = nested.level1(df, PROBE), nested.level2(df, PROBE), nested.level3(df, PROBE)
    comp = nested.components(l1["pooled"].sd, l2["pooled"].sd, l3.sd)
    t = nested.level3_table(df, PROBE)
    var_part = float(t[["run1", "run2"]].mean(axis=1).var(ddof=1)) - l3.sd**2 / 2
    rows = []
    for n in range(1, 13):
        sd = float(np.sqrt(comp.s1**2 / n + comp.s_days**2 + comp.s_runs**2))
        rows.append({"n": n, "sd_reported": sd, "pct_tolerance_pm5": 100 * 6 * sd / 10.0,
                     "pct_study_var": 100 * sd / np.sqrt(sd**2 + var_part)})
    floor = float(np.sqrt(comp.s_days**2 + comp.s_runs**2))
    return pd.DataFrame(rows), {"floor_days_runs": floor, "s1": comp.s1, "s_days": comp.s_days,
                                "s_runs": comp.s_runs}


def fig_repeats(t: pd.DataFrame, info: dict[str, float]) -> None:
    sd6 = float(t.loc[t["n"] == 6, "sd_reported"].iloc[0])
    sd12 = float(t.loc[t["n"] == 12, "sd_reported"].iloc[0])
    charts.export(
        charts.repeats_chart(info["s1"], info["s_days"], info["s_runs"]), FIGS / "improve_nist_repeats.png",
        "반복 횟수를 늘리면 얼마나 좋아지나 (프로브 2362)",
        f"n을 6에서 12로 두 배 늘려도 SD는 {sd6:.4f} → {sd12:.4f}"
        f" ({100 * (1 - sd12 / sd6):.0f}% 감소). 일간·회차 변동이 바닥을 만든다",
        "보고값 SD = √(s1²/n + s_days² + s_runs²). 측정 성분은 Measure 단계 값",
        charts.SOURCE_NIST,
    )


def plos_protocols(df: pd.DataFrame, exclude_rater: int | None = None) -> pd.DataFrame:
    rows = []
    for mu in ["VL", "RF", "FDI"]:
        for me in ["thickness", "area", "echo"]:
            s = df[(df["muscle"] == mu) & (df["measure"] == me)]
            if exclude_rater is not None:
                s = s[s["rater"] != exclude_rater]
            s = s.rename(columns={"image": "part", "rater": "operator"})
            g = crossed.gage_rr_anova(s)
            vc = g.varcomp["varcomp"]
            v_rep = float(vc["Repeatability"])
            v_o = float(vc["Operator"])
            v_po = float(vc.get("Operator*Part", 0.0))
            v_part = float(vc["Part-To-Part"])
            n_raters = s["operator"].nunique()
            protocols = {
                "single": v_rep + v_o + v_po,
                "1 rater, mean of 3 trials": v_rep / 3 + v_o + v_po,
                f"mean of {n_raters} raters x 1 trial": (v_rep + v_o + v_po) / n_raters,
            }
            for name, v in protocols.items():
                rows.append({"muscle": mu, "measure": me, "protocol": name, "sd_meas": np.sqrt(v),
                             "pct_study_var": 100 * np.sqrt(v / (v + v_part)),
                             "ndc": int(np.floor(np.sqrt(2) * np.sqrt(v_part / v))),
                             "raters": n_raters})
    return pd.DataFrame(rows)


def fig_protocols(t: pd.DataFrame) -> None:
    charts.export(
        charts.protocols_chart(t), FIGS / "improve_plos_protocols.png",
        "측정 절차를 바꾸면: 평균 방식별 %Study Var",
        "9개 모두 3명이 1번씩 재서 평균하는 편이 한 사람이 3번 재는 것보다 낫다. 사람을 늘리면 재현성까지 줄기 때문",
        "같은 분산 성분으로 계산한 기대값. 실제로 다시 측정한 결과가 아니다. 배경 구간 = 10%, 30% 기준",
        charts.SOURCE_PLOS,
    )


def main() -> None:
    nist = io.load_nist_gauge()
    bias = io.load_nist_bias()
    rep, info = nist_repeats(nist)
    rep.to_csv(TABLES / "improve_nist_repeats.csv", index=False)
    fig_repeats(rep, info)

    l2, l3 = nested.level2(nist, PROBE)["pooled"], nested.level3(nist, PROBE)
    b = nested.bias_summary(bias, PROBE)
    with_corr = nested.type_a_uncertainty(l2, l3, b.sd)
    without = nested.type_a_uncertainty(l2, l3, None)

    plos = io.load_plos_ultrasound()
    prot = plos_protocols(plos)
    prot.to_csv(TABLES / "improve_plos_protocols.csv", index=False)
    fig_protocols(prot)
    expl = plos_protocols(plos, exclude_rater=2)
    expl = expl[expl["muscle"] == "FDI"]
    expl.to_csv(TABLES / "improve_plos_fdi_without_rater2_exploratory.csv", index=False)

    summary = {
        "nist_repeats": info,
        "nist_sd_n6": float(rep.loc[rep["n"] == 6, "sd_reported"].iloc[0]),
        "nist_sd_n12": float(rep.loc[rep["n"] == 12, "sd_reported"].iloc[0]),
        "nist_sd_n1": float(rep.loc[rep["n"] == 1, "sd_reported"].iloc[0]),
        "bias_2362": {"mean": b.mean, "sd": b.sd.sd, "t": b.t, "p": b.p},
        "uncertainty_with_bias_correction": {"u": with_corr.u, "U": with_corr.expanded, "nu": with_corr.nu},
        "uncertainty_without_correction_term": {"u": without.u, "U": without.expanded, "nu": without.nu},
        "bias_over_U": abs(b.mean) / with_corr.expanded,
    }
    (TABLES / "improve_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(rep.round(4).to_string(index=False))
    print(prot.round(2).to_string(index=False))
    print("EXPLORATORY FDI without rater 2")
    print(expl.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
