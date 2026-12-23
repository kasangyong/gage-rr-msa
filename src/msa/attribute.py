"""Attribute agreement analysis: Fleiss' kappa (overall and per category), Cohen's kappa, and the
Minitab-style tables (within appraisers, each appraiser vs standard, between appraisers,
all appraisers vs standard) with exact binomial intervals for percent agreement.

Structure checked against the Minitab "Example of Attribute Agreement Analysis" output:
    per-category SE under H0 = sqrt(2 / (n m (m-1)));
    'vs standard' kappa = mean of per-trial kappas, SE = sqrt(sum SE_t^2) / T;
    percent-agreement CI = Clopper-Pearson, one-sided bound when all or none matched.
No real attribute data set is analysed in this project (see docs/design).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class Kappa:
    kappa: float
    se: float

    @property
    def z(self) -> float:
        return self.kappa / self.se if self.se > 0 else float("nan")

    @property
    def p_value(self) -> float:
        """One-sided P(vs > 0)."""
        return float(stats.norm.sf(self.z))


def cohen_kappa(table: np.ndarray) -> float:
    t = np.asarray(table, dtype=float)
    n = t.sum()
    po = np.trace(t) / n
    pe = float((t.sum(axis=0) * t.sum(axis=1)).sum() / n**2)
    return float((po - pe) / (1 - pe))


def fleiss_kappa(counts: np.ndarray) -> tuple[Kappa, pd.Series]:
    """counts: n subjects x k categories, each row summing to m ratings.
    Returns the overall kappa and per-category kappas (Series of Kappa), SE under H0 (Fleiss et al. 1979)."""
    x = np.asarray(counts, dtype=float)
    n, _ = x.shape
    m = x.sum(axis=1)
    if not np.allclose(m, m[0]):
        raise ValueError("every subject needs the same number of ratings")
    m0 = float(m[0])
    p = x.sum(axis=0) / (n * m0)
    q = 1 - p
    pq = p * q
    denom = n * m0 * (m0 - 1)
    per_cat = {}
    for j in range(x.shape[1]):
        if pq[j] == 0:
            per_cat[j] = Kappa(float("nan"), float("nan"))
            continue
        kj = 1 - float((x[:, j] * (m0 - x[:, j])).sum()) / (denom * pq[j])
        per_cat[j] = Kappa(kj, float(np.sqrt(2 / denom)))
    spq = float(pq.sum())
    kappa = 1 - float((n * m0**2 - (x**2).sum()) / (denom * spq))
    se = float(np.sqrt(2) / (spq * np.sqrt(denom)) * np.sqrt(spq**2 - float((pq * (q - p)).sum())))
    return Kappa(kappa, se), pd.Series(per_cat)


def _counts(ratings: pd.DataFrame, categories: list) -> np.ndarray:
    """ratings: rows = subjects, columns = individual ratings."""
    return np.stack([(ratings == c).sum(axis=1).to_numpy() for c in categories], axis=1)


def _combine(kappas: list[tuple[Kappa, pd.Series]]) -> tuple[Kappa, pd.Series]:
    """Average of kappas, SE = sqrt(sum SE^2)/T (Minitab 'vs standard' combination)."""
    t = len(kappas)
    overall = Kappa(float(np.mean([k.kappa for k, _ in kappas])),
                    float(np.sqrt(sum(k.se**2 for k, _ in kappas)) / t))
    cats = kappas[0][1].index
    per = pd.Series({c: Kappa(float(np.mean([s[c].kappa for _, s in kappas])),
                              float(np.sqrt(sum(s[c].se ** 2 for _, s in kappas)) / t)) for c in cats})
    return overall, per


def clopper_pearson(x: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Exact binomial CI; when x = n or x = 0 the open side uses a one-sided bound (as Minitab prints)."""
    alpha = 1 - conf
    if x == n:
        return float(alpha ** (1 / n)), 1.0
    if x == 0:
        return 0.0, float(1 - alpha ** (1 / n))
    lo = float(stats.beta.ppf(alpha / 2, x, n - x + 1))
    hi = float(stats.beta.ppf(1 - alpha / 2, x + 1, n - x))
    return lo, hi


@dataclass(frozen=True)
class Agreement:
    inspected: int
    matched: int
    percent: float
    ci: tuple[float, float]


def _agreement(matched: pd.Series) -> Agreement:
    n, x = int(len(matched)), int(matched.sum())
    lo, hi = clopper_pearson(x, n)
    return Agreement(n, x, 100 * x / n, (100 * lo, 100 * hi))


@dataclass(frozen=True)
class AttributeStudy:
    within: dict[str, tuple[Agreement, Kappa, pd.Series]]
    vs_standard: dict[str, tuple[Agreement, Kappa, pd.Series]]
    between: tuple[Agreement, Kappa, pd.Series]
    all_vs_standard: tuple[Agreement, Kappa, pd.Series] | None


def attribute_agreement(df: pd.DataFrame, sample: str = "sample", appraiser: str = "appraiser",
                        trial: str = "trial", response: str = "response",
                        standard: str | None = "standard") -> AttributeStudy:
    """Long data: one row per sample x appraiser x trial."""
    cats = sorted(df[response].unique().tolist() + ([] if standard is None else df[standard].unique().tolist()))
    cats = sorted(set(cats))
    wide = df.pivot_table(index=sample, columns=[appraiser, trial], values=response, aggfunc="first")
    std = df.groupby(sample)[standard].first() if standard is not None else None
    within, vs_std = {}, {}
    pair_kappas = []
    for a in wide.columns.get_level_values(0).unique():
        sub = wide[a]
        k = fleiss_kappa(_counts(sub, cats))
        within[a] = (_agreement(sub.nunique(axis=1) == 1), k[0], k[1].set_axis(cats))
        if std is not None:
            per_trial = []
            for t in sub.columns:
                pair = pd.DataFrame({"r": sub[t], "s": std})
                per_trial.append(fleiss_kappa(_counts(pair, cats)))
            pair_kappas.extend(per_trial)
            ov, per = _combine(per_trial)
            matched = sub.eq(std, axis=0).all(axis=1)
            vs_std[a] = (_agreement(matched), ov, per.set_axis(cats))
    kb = fleiss_kappa(_counts(wide, cats))
    between = (_agreement(wide.nunique(axis=1) == 1), kb[0], kb[1].set_axis(cats))
    all_vs = None
    if std is not None:
        ov, per = _combine(pair_kappas)
        all_vs = (_agreement(wide.eq(std, axis=0).all(axis=1)), ov, per.set_axis(cats))
    return AttributeStudy(within, vs_std, between, all_vs)
