"""Crossed Gage R&R (parts x operators x replicates), ANOVA and Xbar-R methods, plus ICC(2,k).

ANOVA formulas (checked against the Minitab "Example of Crossed Gage R&R Study" output):
    with interaction:  F_P = MS_P/MS_PO, F_O = MS_O/MS_PO, F_PO = MS_PO/MS_E
                       s2_rep = MS_E, s2_PO = (MS_PO - MS_E)/r,
                       s2_O = (MS_O - MS_PO)/(p r), s2_P = (MS_P - MS_PO)/(o r)
    without:           MS_E' = (SS_PO + SS_E)/(df_PO + df_E),
                       s2_O = (MS_O - MS_E')/(p r), s2_P = (MS_P - MS_E')/(o r)
    negative estimates are set to 0; ndc = floor(sqrt(2) * s_P / s_GRR).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from msa import constants


@dataclass(frozen=True)
class MeanSquares:
    p: int
    o: int
    r: int
    ss_part: float
    ss_oper: float
    ss_inter: float
    ss_error: float

    @property
    def df_part(self) -> int:
        return self.p - 1

    @property
    def df_oper(self) -> int:
        return self.o - 1

    @property
    def df_inter(self) -> int:
        return (self.p - 1) * (self.o - 1)

    @property
    def df_error(self) -> int:
        return self.p * self.o * (self.r - 1)


def sums_of_squares(df: pd.DataFrame, part: str, oper: str, value: str) -> MeanSquares:
    """Two-way crossed SS for a balanced design. Raises if unbalanced or with missing cells."""
    counts = df.groupby([part, oper], observed=True)[value].count()
    p, o = df[part].nunique(), df[oper].nunique()
    if len(counts) != p * o or counts.nunique() != 1:
        raise ValueError("design must be balanced: every part x operator cell with the same replicate count")
    r = int(counts.iloc[0])
    y = df[value].to_numpy(dtype=float)
    grand = y.mean()
    part_means = df.groupby(part, observed=True)[value].mean()
    oper_means = df.groupby(oper, observed=True)[value].mean()
    cell_means = df.groupby([part, oper], observed=True)[value].mean()
    ss_total = float(((y - grand) ** 2).sum())
    ss_part = float(o * r * ((part_means - grand) ** 2).sum())
    ss_oper = float(p * r * ((oper_means - grand) ** 2).sum())
    ss_cells = float(r * ((cell_means - grand) ** 2).sum())
    ss_inter = ss_cells - ss_part - ss_oper
    ss_error = ss_total - ss_cells
    return MeanSquares(p, o, r, ss_part, ss_oper, ss_inter, ss_error)


@dataclass(frozen=True)
class GageRR:
    anova_full: pd.DataFrame
    anova_reduced: pd.DataFrame | None
    interaction_removed: bool
    varcomp: pd.DataFrame
    evaluation: pd.DataFrame
    ndc: int
    alpha_remove: float


def _anova_table(rows: list[tuple[str, int, float]], f_denoms: dict[str, str]) -> pd.DataFrame:
    df = {name: d for name, d, _ in rows}
    ss = {name: s for name, _, s in rows}
    ms = {name: ss[name] / df[name] for name in df}
    f_val = {src: ms[src] / ms[den] for src, den in f_denoms.items()}
    p_val = {src: float(stats.f.sf(f_val[src], df[src], df[den])) for src, den in f_denoms.items()}
    names = [name for name, _, _ in rows]
    t = pd.DataFrame({
        "df": [df[n] for n in names],
        "ss": [ss[n] for n in names],
        "ms": [ms[n] for n in names],
        "F": [f_val.get(n, np.nan) for n in names],
        "p": [p_val.get(n, np.nan) for n in names],
    }, index=names)
    total = pd.DataFrame({"df": [sum(df.values())], "ss": [sum(ss.values())]}, index=["Total"])
    return pd.concat([t, total])


def gage_rr_from_ms(ms: MeanSquares, alpha_remove: float = 0.05, tolerance: float | None = None,
                    study_var_mult: float = 6.0) -> GageRR:
    ms_part, ms_oper = ms.ss_part / ms.df_part, ms.ss_oper / ms.df_oper
    ms_po, ms_e = ms.ss_inter / ms.df_inter, ms.ss_error / ms.df_error
    full = _anova_table(
        [("Part", ms.df_part, ms.ss_part), ("Operator", ms.df_oper, ms.ss_oper),
         ("Part * Operator", ms.df_inter, ms.ss_inter), ("Repeatability", ms.df_error, ms.ss_error)],
        {"Part": "Part * Operator", "Operator": "Part * Operator", "Part * Operator": "Repeatability"},
    )
    p_inter = float(stats.f.sf(ms_po / ms_e, ms.df_inter, ms.df_error))
    removed = p_inter > alpha_remove
    p, o, r = ms.p, ms.o, ms.r
    reduced = None
    if removed:
        reduced = _anova_table(
            [("Part", ms.df_part, ms.ss_part), ("Operator", ms.df_oper, ms.ss_oper),
             ("Repeatability", ms.df_inter + ms.df_error, ms.ss_inter + ms.ss_error)],
            {"Part": "Repeatability", "Operator": "Repeatability"},
        )
        mse = (ms.ss_inter + ms.ss_error) / (ms.df_inter + ms.df_error)
        v_rep, v_po = mse, 0.0
        v_oper = (ms_oper - mse) / (p * r)
        v_part = (ms_part - mse) / (o * r)
    else:
        v_rep = ms_e
        v_po = (ms_po - ms_e) / r
        v_oper = (ms_oper - ms_po) / (p * r)
        v_part = (ms_part - ms_po) / (o * r)
    v_rep, v_po, v_oper, v_part = (max(v, 0.0) for v in (v_rep, v_po, v_oper, v_part))
    v_repro = v_oper + v_po
    v_grr = v_rep + v_repro
    v_total = v_grr + v_part
    names = ["Total Gage R&R", "Repeatability", "Reproducibility", "Operator"]
    vals = [v_grr, v_rep, v_repro, v_oper]
    if not removed:
        names.append("Operator*Part")
        vals.append(v_po)
    names += ["Part-To-Part", "Total Variation"]
    vals += [v_part, v_total]
    varcomp = pd.DataFrame({"varcomp": vals}, index=names)
    varcomp["pct_contribution"] = 100 * varcomp["varcomp"] / v_total
    ev = pd.DataFrame(index=names)
    ev["sd"] = np.sqrt(varcomp["varcomp"])
    ev["study_var"] = study_var_mult * ev["sd"]
    ev["pct_study_var"] = 100 * ev["sd"] / np.sqrt(v_total)
    if tolerance is not None:
        ev["pct_tolerance"] = 100 * ev["study_var"] / tolerance
    ndc = int(np.floor(np.sqrt(2) * np.sqrt(v_part) / np.sqrt(v_grr))) if v_grr > 0 else 0
    return GageRR(full, reduced, removed, varcomp, ev, ndc, alpha_remove)


def gage_rr_anova(df: pd.DataFrame, part: str = "part", oper: str = "operator", value: str = "value",
                  alpha_remove: float = 0.05, tolerance: float | None = None) -> GageRR:
    return gage_rr_from_ms(sums_of_squares(df, part, oper, value), alpha_remove, tolerance)


@dataclass(frozen=True)
class XbarR:
    ev: float
    av: float
    grr: float
    pv: float
    tv: float
    pct_grr: float
    ndc: int
    r_bar: float
    x_diff: float
    r_part: float


def gage_rr_xbar_r(df: pd.DataFrame, part: str = "part", oper: str = "operator", value: str = "value") -> XbarR:
    """AIAG average-and-range method with K1 = 1/d2(r), K2 = 1/d2*(o,1), K3 = 1/d2*(p,1)."""
    ms = sums_of_squares(df, part, oper, value)  # balance check
    p, o, r = ms.p, ms.o, ms.r
    ranges = df.groupby([oper, part], observed=True)[value].agg(lambda s: s.max() - s.min())
    r_bar = float(ranges.mean())
    oper_means = df.groupby(oper, observed=True)[value].mean()
    x_diff = float(oper_means.max() - oper_means.min())
    part_means = df.groupby(part, observed=True)[value].mean()
    r_part = float(part_means.max() - part_means.min())
    ev = r_bar * constants.k1(r)
    av2 = (x_diff * constants.k2(o)) ** 2 - ev**2 / (p * r)
    av = float(np.sqrt(max(av2, 0.0)))
    grr = float(np.sqrt(ev**2 + av**2))
    pv = r_part * constants.k3(p)
    tv = float(np.sqrt(grr**2 + pv**2))
    ndc = int(np.floor(np.sqrt(2) * pv / grr)) if grr > 0 else 0
    return XbarR(ev, av, grr, pv, tv, 100 * grr / tv, ndc, r_bar, x_diff, r_part)


@dataclass(frozen=True)
class ICC:
    icc: float
    sem: float
    ms_rows: float
    ms_cols: float
    ms_error: float


def icc_2k(matrix: np.ndarray) -> ICC:
    """Shrout-Fleiss ICC(2,k) for an n subjects x k raters matrix:
    (MS_R - MS_E) / (MS_R + (MS_C - MS_E)/n). SEM = sqrt(MS_E) (the paper's definition)."""
    x = np.asarray(matrix, dtype=float)
    n, k = x.shape
    grand = x.mean()
    ss_rows = k * ((x.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((x.mean(axis=0) - grand) ** 2).sum()
    ss_total = ((x - grand) ** 2).sum()
    ss_err = ss_total - ss_rows - ss_cols
    msr = ss_rows / (n - 1)
    msc = ss_cols / (k - 1)
    mse = ss_err / ((n - 1) * (k - 1))
    icc = (msr - mse) / (msr + (msc - mse) / n)
    return ICC(float(icc), float(np.sqrt(mse)), float(msr), float(msc), float(mse))
