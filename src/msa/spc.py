"""Check standard control charts (NIST e-Handbook 2.6.2 / 2.2.3).

Location chart: centre = mean of check standard values, limits = centre +/- k * s2,
    s2 = SD of the check standard values (level-2 SD).
Precision chart: UCL = s1 * sqrt(F_{1-alpha}(J-1, K(J-1))), s1 = pooled short-term SD.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class CheckStandardCharts:
    center: float
    s2: float
    df2: int
    k: float
    ucl: float
    lcl: float
    s1: float
    df1: int
    f_crit: float
    ucl_sd: float
    out_location: list[int]
    out_precision: list[int]


def check_standard_charts(df: pd.DataFrame, value: str = "value", sd: str = "sd", dof: str = "df",
                          k: float = 2.0, alpha: float = 0.05) -> CheckStandardCharts:
    y = df[value].to_numpy(dtype=float)
    center = float(y.mean())
    s2 = float(y.std(ddof=1))
    d = df[dof].to_numpy(dtype=float)
    s1 = float(np.sqrt((d * df[sd].to_numpy(dtype=float) ** 2).sum() / d.sum()))
    df1 = int(d.sum())
    nu1 = int(d[0])
    f_crit = float(stats.f.ppf(1 - alpha, nu1, df1))
    ucl_sd = s1 * float(np.sqrt(f_crit))
    ucl, lcl = center + k * s2, center - k * s2
    out_loc = [i for i, v in enumerate(y) if v > ucl or v < lcl]
    out_prec = [i for i, v in enumerate(df[sd].to_numpy(dtype=float)) if v > ucl_sd]
    return CheckStandardCharts(center, s2, len(y) - 1, k, ucl, lcl, s1, df1, f_crit, ucl_sd, out_loc, out_prec)


def imr_limits(x: np.ndarray) -> dict[str, float]:
    """Individuals and moving range chart limits (d2(2) = 1.128, D4(2) = 3.267)."""
    x = np.asarray(x, dtype=float)
    mr = np.abs(np.diff(x))
    mr_bar = float(mr.mean())
    sigma = mr_bar / 1.128
    c = float(x.mean())
    return {"center": c, "ucl": c + 3 * sigma, "lcl": c - 3 * sigma, "mr_bar": mr_bar, "mr_ucl": 3.267 * mr_bar,
            "sigma": sigma}
