"""NIST resistivity gauge study (e-Handbook 2.6.1): pooled standard deviations, variance components,
probe bias and Type A uncertainty, following the handbook's 3-level nested scheme.

Level 1: repeatability, from the `sd` column (6 repeats per wafer per day).
Level 2: day-to-day, from the SD of 6 daily averages within a run.
Level 3: run-to-run, from the SD of the 2 run averages.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

REPEATS = 6  # measurements at the wafer center per day (J in the handbook)


@dataclass(frozen=True)
class Pooled:
    sd: float
    df: int


def _pool(variances: pd.Series | np.ndarray, dfs: pd.Series | np.ndarray) -> Pooled:
    """df-weighted pooled SD."""
    v = np.asarray(variances, dtype=float)
    d = np.asarray(dfs, dtype=float)
    return Pooled(float(np.sqrt((v * d).sum() / d.sum())), int(d.sum()))


def level1(df: pd.DataFrame, probe: int) -> dict[str, Pooled]:
    """Repeatability SD pooled within each run and over runs (df = 5 per row)."""
    sub = df[df["probe"] == probe]
    out = {}
    for run, g in sub.groupby("run"):
        out[f"run{run}"] = _pool(g["sd"] ** 2, np.full(len(g), REPEATS - 1))
    out["pooled"] = _pool(sub["sd"] ** 2, np.full(len(sub), REPEATS - 1))
    return out


def level1_equal_run_weight(df: pd.DataFrame, probe: int) -> Pooled:
    """Run SDs combined as sqrt((s_run1^2 + s_run2^2)/2), as in the handbook's Dataplot macro mpc617f.dp."""
    runs = level1(df, probe)
    s = [runs[k].sd for k in runs if k.startswith("run")]
    return Pooled(float(np.sqrt(np.mean(np.square(s)))), sum(runs[k].df for k in runs if k.startswith("run")))


def level2_table(df: pd.DataFrame, probe: int) -> pd.DataFrame:
    """Per run x wafer: mean and SD of the daily averages (df = days - 1)."""
    sub = df[df["probe"] == probe]
    t = sub.groupby(["run", "wafer"])["avg"].agg(["mean", "std", "count"]).reset_index()
    t["df"] = t["count"] - 1
    return t.drop(columns="count")


def level2(df: pd.DataFrame, probe: int) -> dict[str, Pooled]:
    t = level2_table(df, probe)
    out = {f"run{run}": _pool(g["std"] ** 2, g["df"]) for run, g in t.groupby("run")}
    out["pooled"] = _pool(t["std"] ** 2, t["df"])
    return out


def level3_table(df: pd.DataFrame, probe: int) -> pd.DataFrame:
    """Per wafer: run averages, their difference and SD (df = runs - 1)."""
    t = level2_table(df, probe).pivot(index="wafer", columns="run", values="mean")
    t.columns = [f"run{c}" for c in t.columns]
    t["diff"] = t["run1"] - t["run2"]
    t["std"] = t[["run1", "run2"]].std(axis=1, ddof=1)
    t["df"] = 1
    return t.reset_index()


def level3(df: pd.DataFrame, probe: int) -> Pooled:
    t = level3_table(df, probe)
    return _pool(t["std"] ** 2, t["df"])


@dataclass(frozen=True)
class Components:
    """Variance components in SD units (ohm.cm)."""

    s1: float  # repeatability (single measurement)
    s_days: float
    s_runs: float

    @property
    def single(self) -> float:
        """SD of a single measurement: repeatability + day + run."""
        return float(np.sqrt(self.s1**2 + self.s_days**2 + self.s_runs**2))

    @property
    def reported(self) -> float:
        """SD of a reported value (average of 6 repeats on one day): s1^2/6 + day + run."""
        return float(np.sqrt(self.s1**2 / REPEATS + self.s_days**2 + self.s_runs**2))


def components(s1: float, s2: float, s3: float, repeats: int = REPEATS, days: int = 6) -> Components:
    """Handbook mpc632: s_days^2 = s2^2 - s1^2/J, s_runs^2 = s3^2 - s2^2/K (negatives set to 0)."""
    s_days2 = max(s2**2 - s1**2 / repeats, 0.0)
    s_runs2 = max(s3**2 - s2**2 / days, 0.0)
    return Components(s1, float(np.sqrt(s_days2)), float(np.sqrt(s_runs2)))


@dataclass(frozen=True)
class Uncertainty:
    u: float
    nu: float
    k: float
    expanded: float
    terms: pd.DataFrame


def type_a_uncertainty(s2: Pooled, s3: Pooled, s_probe: Pooled | None, n_bias: int = 10,
                       repeats: int = REPEATS, alpha: float = 0.05) -> Uncertainty:
    """Handbook mpc632: u^2 = (J-1)/J * s2^2 + s3^2 + s_probe^2 / n_bias, Welch-Satterthwaite df,
    expanded U = t_{1-alpha/2, nu} * u."""
    rows = [("reproducibility (level 2)", np.sqrt((repeats - 1) / repeats), s2.sd, s2.df),
            ("run-to-run (level 3)", 1.0, s3.sd, s3.df)]
    if s_probe is not None:
        rows.append(("probe bias correction", np.sqrt(1 / n_bias), s_probe.sd, s_probe.df))
    terms = pd.DataFrame(rows, columns=["source", "a", "sd", "df"])
    terms["contrib_var"] = (terms["a"] * terms["sd"]) ** 2
    u2 = float(terms["contrib_var"].sum())
    nu = u2**2 / float((terms["contrib_var"] ** 2 / terms["df"]).sum())
    k = float(stats.t.ppf(1 - alpha / 2, round(nu)))
    return Uncertainty(float(np.sqrt(u2)), float(nu), k, k * float(np.sqrt(u2)), terms)


def probe_bias(df: pd.DataFrame) -> pd.DataFrame:
    """Difference of each probe's run average from the all-probe average, by wafer and run (= MPC61A)."""
    m = df.groupby(["wafer", "probe", "run"])["avg"].mean().unstack("run")
    wafer_mean = m.groupby(level="wafer").transform("mean")
    d = (m - wafer_mean).reset_index()
    d.columns = ["wafer", "probe", "d1", "d2"]
    return d


@dataclass(frozen=True)
class BiasSummary:
    mean_run1: float
    mean_run2: float
    mean: float
    sd: Pooled
    t: float
    p: float


def bias_summary(bias: pd.DataFrame, probe: int) -> BiasSummary:
    """Average bias of one probe over wafers and runs. The t statistic treats the 10 values as
    independent, which they are not fully (same wafer in both runs); report it as indicative."""
    b = bias[bias["probe"] == probe]
    vals = np.concatenate([b["d1"].to_numpy(), b["d2"].to_numpy()])
    sd = float(vals.std(ddof=1))
    t = float(vals.mean() / (sd / np.sqrt(len(vals))))
    p = float(2 * stats.t.sf(abs(t), len(vals) - 1))
    return BiasSummary(float(b["d1"].mean()), float(b["d2"].mean()), float(vals.mean()),
                       Pooled(sd, len(vals) - 1), t, p)


def bartlett_from_pooled(variances: np.ndarray, dfs: np.ndarray) -> tuple[float, float]:
    """Bartlett's test for equal variances from pooled variances and their df."""
    v = np.asarray(variances, dtype=float)
    d = np.asarray(dfs, dtype=float)
    k = len(v)
    sp2 = (d * v).sum() / d.sum()
    num = d.sum() * np.log(sp2) - (d * np.log(v)).sum()
    c = 1 + (np.sum(1 / d) - 1 / d.sum()) / (3 * (k - 1))
    chi2 = float(num / c)
    return chi2, float(stats.chi2.sf(chi2, k - 1))


def probe_repeatability_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for probe in sorted(df["probe"].unique()):
        l1 = level1(df, probe)
        rows.append({"probe": probe, "run1": l1["run1"].sd, "run2": l1["run2"].sd,
                     "pooled": l1["pooled"].sd, "df": l1["pooled"].df})
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class GageSummary:
    """Gage R&R style summary with wafers as parts."""

    sd_meas: float
    sd_part: float
    df_part: int
    pct_study_var: float
    pct_contribution: float
    ndc: int
    pct_tolerance: dict[float, float]


def gage_summary(df: pd.DataFrame, probe: int, s_meas: float, s3: float,
                 tolerances: tuple[float, ...] = (10.0, 2.0, 20.0)) -> GageSummary:
    """Part SD from wafer means: var(wafer mean of 2 runs) = sigma_part^2 + s3^2/2."""
    t = level3_table(df, probe)
    wafer_means = t[["run1", "run2"]].mean(axis=1)
    var_part = max(float(wafer_means.var(ddof=1)) - s3**2 / 2, 0.0)
    sd_part = float(np.sqrt(var_part))
    total = float(np.sqrt(s_meas**2 + var_part))
    ndc = int(np.floor(np.sqrt(2) * sd_part / s_meas))
    return GageSummary(
        sd_meas=s_meas,
        sd_part=sd_part,
        df_part=len(wafer_means) - 1,
        pct_study_var=100 * s_meas / total,
        pct_contribution=100 * s_meas**2 / total**2,
        ndc=ndc,
        pct_tolerance={tol: 100 * 6 * s_meas / tol for tol in tolerances},
    )
