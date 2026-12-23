"""Measure phase, NIST resistivity gauge study (probe 2362 primary, all probes for comparison).

Outputs: reports/tables/nist_*.csv, reports/tables/nist_summary.json, reports/figures/nist_*.png
Usage: python scripts/run_measure_nist.py
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from msa import charts, io, nested, spc

PROBE = 2362
TABLES = io.ROOT / "reports" / "tables"
FIGS = io.ROOT / "reports" / "figures"
TOLERANCES = {"±5% (주 가정)": 10.0, "±1%": 2.0, "±10%": 20.0}


def level1_investigation(df: pd.DataFrame) -> pd.DataFrame:
    """Attempts to reproduce the mpc612 level-1 values (0.0658, 0.0758, pooled 0.0710)."""
    s = df[df["probe"] == PROBE].copy()
    s["dayidx"] = s.groupby(["run", "wafer"]).cumcount()

    def rms(x: pd.Series) -> float:
        return float(np.sqrt((x**2).mean()))

    rows = []

    def add(name: str, sub: pd.DataFrame, f) -> None:  # type: ignore[no-untyped-def]
        r = sub.groupby("run")["sd"].apply(f)
        rows.append({"method": name, "run1": r[1], "run2": r[2]})

    add("df 가중 합동(제곱평균의 제곱근), 전체 60행", s, rms)
    add("SD 단순 평균", s, lambda x: float(x.mean()))
    add("SD 중앙값", s, lambda x: float(x.median()))
    add("분산에 5/6을 곱함(자유도 6으로 나눈 경우)", s, lambda x: rms(x) * np.sqrt(5 / 6))
    for w in sorted(s["wafer"].unique()):
        add(f"웨이퍼 {w} 제외", s[s["wafer"] != w], rms)
    for k in range(6):
        add(f"회차 안 {k + 1}번째 날 제외", s[s["dayidx"] != k], rms)
    out = pd.DataFrame(rows)
    out["pooled_equal_weight"] = np.sqrt((out["run1"] ** 2 + out["run2"] ** 2) / 2)
    out["abs_err_run1"] = (out["run1"] - 0.0658).abs()
    out["abs_err_run2"] = (out["run2"] - 0.0758).abs()
    return out


def fig_components(comp: nested.Components, gs: nested.GageSummary) -> None:
    charts.export(
        charts.sd_ladder_chart(comp, gs.sd_part), FIGS / "nist_components.png",
        "측정 변동의 구성 (프로브 2362)",
        f"보고값의 측정 SD {comp.reported:.4f}는 웨이퍼 간 SD {gs.sd_part:.2f}의 "
        f"{100 * comp.reported / gs.sd_part:.1f}% 수준이다",
        "보고값 = 하루 6회 측정 평균. 반복성은 6으로 나눈 몫만 보고값에 남는다. 가로축은 로그 눈금",
        charts.SOURCE_NIST,
    )


def fig_bias(bias: pd.DataFrame) -> None:
    charts.export(
        charts.probe_bias_chart(bias), FIGS / "nist_probe_bias.png", "프로브별 편향",
        "프로브 2362만 10개 값이 모두 0보다 작다(낮게 편향). 회차 2에서 더 크다",
        "점 하나 = 웨이퍼 1개 × 회차 1개. 0은 다섯 프로브 평균. 검은 막대 = 평균 ± 2 표준오차",
        charts.SOURCE_NIST,
    )


def fig_repeatability(rep: pd.DataFrame) -> None:
    best = rep.loc[rep["pooled"].idxmin()]
    charts.export(
        charts.probe_repeatability_chart(rep), FIGS / "nist_probe_repeatability.png", "프로브별 반복성",
        f"프로브 {int(best['probe'])}의 반복성이 가장 작다(합동 {best['pooled']:.4f}). 2062는 회차 2에서 크게 나빠진다",
        "점 = 회차별 합동 SD(웨이퍼 5개 × 6일, 자유도 150), 세로 막대 = 두 회차 합동",
        charts.SOURCE_NIST,
    )


def fig_check_standard(chk: pd.DataFrame, c: spc.CheckStandardCharts) -> None:
    charts.export(
        charts.check_standard_chart(chk, c), FIGS / "nist_check_standard.png", "확인 표준 137 관리도 (프로브 2362)",
        f"위치 {len(c.out_location)}점(둘 다 하한을 0.003 이내로), 정밀도 {len(c.out_precision)}점이 한계를 넘는다. "
        "추세·편향 신호는 없다(NIST도 관리 상태로 판정)",
        "NIST 2.6.2절 방식, 25회 측정. 두 차트 모두 약 95% 한계라 25점 중 1~2점은 우연히 벗어날 수 있다",
        charts.SOURCE_NIST,
    )


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df = io.load_nist_gauge()
    bias_pub = io.load_nist_bias()
    chk = io.load_nist_check_standard()

    l1 = nested.level1(df, PROBE)
    l2 = nested.level2(df, PROBE)
    l3 = nested.level3(df, PROBE)
    comp = nested.components(l1["pooled"].sd, l2["pooled"].sd, l3.sd)
    comp_nist = nested.components(0.0710, l2["pooled"].sd, l3.sd)
    bias = nested.probe_bias(df)
    bsum = nested.bias_summary(bias_pub, PROBE)
    unc = nested.type_a_uncertainty(l2["pooled"], l3, bsum.sd)
    unc_no_probe = nested.type_a_uncertainty(l2["pooled"], l3, None)
    gs_rep = nested.gage_summary(df, PROBE, comp.reported, l3.sd, tuple(TOLERANCES.values()))
    gs_single = nested.gage_summary(df, PROBE, comp.single, l3.sd, tuple(TOLERANCES.values()))
    rep = nested.probe_repeatability_table(df)
    chi2, p_bart = nested.bartlett_from_pooled((rep["pooled"] ** 2).to_numpy(), rep["df"].to_numpy())
    chi2_run, p_run = nested.bartlett_from_pooled(np.array([l1["run1"].sd ** 2, l1["run2"].sd ** 2]),
                                                  np.array([l1["run1"].df, l1["run2"].df]))
    charts = spc.check_standard_charts(chk)
    inv = level1_investigation(df)

    # all probes: level 2/3 and bias, for the probe comparison table
    probe_rows = []
    for p in sorted(df["probe"].unique()):
        a1, a2, a3 = nested.level1(df, p), nested.level2(df, p), nested.level3(df, p)
        b = nested.bias_summary(bias, p)
        probe_rows.append({"probe": p, "s1": a1["pooled"].sd, "s2": a2["pooled"].sd, "s3": a3.sd,
                           "bias_mean": b.mean, "bias_sd": b.sd.sd, "bias_t": b.t, "bias_p": b.p})
    probes = pd.DataFrame(probe_rows)

    nested.level2_table(df, PROBE).to_csv(TABLES / "nist_level2_probe2362.csv", index=False)
    nested.level3_table(df, PROBE).to_csv(TABLES / "nist_level3_probe2362.csv", index=False)
    probes.to_csv(TABLES / "nist_probes.csv", index=False)
    inv.to_csv(TABLES / "nist_level1_investigation.csv", index=False)
    unc.terms.to_csv(TABLES / "nist_uncertainty_terms.csv", index=False)

    summary = {
        "probe": PROBE,
        "level1": {k: {"sd": v.sd, "df": v.df} for k, v in l1.items()},
        "level1_published_mpc612": {"run1": 0.0658, "run2": 0.0758, "pooled": 0.0710},
        "level1_published_mpc632": 0.0729,
        "level2": {k: {"sd": v.sd, "df": v.df} for k, v in l2.items()},
        "level3": {"sd": l3.sd, "df": l3.df},
        "components": {"s1": comp.s1, "s_days": comp.s_days, "s_runs": comp.s_runs,
                       "single": comp.single, "reported": comp.reported},
        "components_with_nist_s1_0.0710": {"s_days": comp_nist.s_days, "s_runs": comp_nist.s_runs},
        "share_of_reported_variance": {
            "repeatability/6": comp.s1**2 / 6 / comp.reported**2,
            "days": comp.s_days**2 / comp.reported**2,
            "runs": comp.s_runs**2 / comp.reported**2,
        },
        "share_of_single_variance": {
            "repeatability": comp.s1**2 / comp.single**2,
            "days": comp.s_days**2 / comp.single**2,
            "runs": comp.s_runs**2 / comp.single**2,
        },
        "bias_2362": {"run1": bsum.mean_run1, "run2": bsum.mean_run2, "mean": bsum.mean, "sd": bsum.sd.sd,
                      "df": bsum.sd.df, "t": bsum.t, "p": bsum.p},
        "uncertainty": {"u": unc.u, "nu": unc.nu, "k": unc.k, "U": unc.expanded},
        "uncertainty_without_probe_term": {"u": unc_no_probe.u, "nu": unc_no_probe.nu, "U": unc_no_probe.expanded},
        "gage_reported": {"sd_meas": gs_rep.sd_meas, "sd_part": gs_rep.sd_part, "df_part": gs_rep.df_part,
                          "pct_study_var": gs_rep.pct_study_var, "pct_contribution": gs_rep.pct_contribution,
                          "ndc": gs_rep.ndc,
                          "pct_tolerance": {k: gs_rep.pct_tolerance[v] for k, v in TOLERANCES.items()}},
        "gage_single": {"sd_meas": gs_single.sd_meas, "pct_study_var": gs_single.pct_study_var,
                        "ndc": gs_single.ndc,
                        "pct_tolerance": {k: gs_single.pct_tolerance[v] for k, v in TOLERANCES.items()}},
        "bartlett_probes": {"chi2": chi2, "p": p_bart, "df": len(rep) - 1},
        "bartlett_runs_2362": {"chi2": chi2_run, "p": p_run},
        "check_standard": {"center": charts.center, "s2": charts.s2, "ucl": charts.ucl, "lcl": charts.lcl,
                           "s1": charts.s1, "ucl_sd": charts.ucl_sd, "out_location": charts.out_location,
                           "out_precision": charts.out_precision},
        "temp_range": [float(df["temp"].min()), float(df["temp"].max())],
    }
    (TABLES / "nist_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    fig_components(comp, gs_rep)
    fig_bias(bias)
    fig_repeatability(rep)
    fig_check_standard(chk, charts)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(probes.round(4).to_string(index=False))
    print(inv.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
