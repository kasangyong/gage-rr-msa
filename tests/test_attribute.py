from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from statsmodels.stats.inter_rater import fleiss_kappa as sm_fleiss

from msa import attribute

# Wikipedia "Fleiss' kappa" worked example: 10 subjects, 14 raters, 5 categories, kappa = 0.210
WIKI = np.array([
    [0, 0, 0, 0, 14], [0, 2, 6, 4, 2], [0, 0, 3, 5, 6], [0, 3, 9, 2, 0], [2, 2, 8, 1, 1],
    [7, 7, 0, 0, 0], [3, 2, 6, 3, 0], [2, 5, 3, 2, 2], [6, 5, 2, 1, 0], [0, 2, 2, 3, 7],
])


def test_fleiss_wikipedia_example() -> None:
    k, per = attribute.fleiss_kappa(WIKI)
    assert k.kappa == pytest.approx(0.210, abs=5e-4)
    assert k.kappa == pytest.approx(sm_fleiss(WIKI), abs=1e-12)
    assert len(per) == 5


def test_cohen_wikipedia_examples() -> None:
    assert attribute.cohen_kappa(np.array([[20, 5], [10, 15]])) == pytest.approx(0.4)
    assert attribute.cohen_kappa(np.array([[45, 15], [25, 15]])) == pytest.approx(0.1304, abs=1e-4)
    assert attribute.cohen_kappa(np.array([[25, 35], [5, 35]])) == pytest.approx(0.2593, abs=1e-4)


def test_fleiss_two_raters_equals_cohen_when_marginals_equal() -> None:
    # Fleiss with m = 2 equals Scott's pi; equals Cohen when both raters have the same marginals
    a = [0, 0, 1, 1, 0, 1, 0, 1]
    b = [0, 0, 1, 1, 1, 0, 0, 1]
    counts = np.array([[int(x == 0) + int(y == 0), int(x == 1) + int(y == 1)] for x, y in zip(a, b, strict=True)])
    k, _ = attribute.fleiss_kappa(counts)
    table = pd.crosstab(pd.Series(a), pd.Series(b)).to_numpy()
    assert k.kappa == pytest.approx(attribute.cohen_kappa(table))


@pytest.mark.parametrize(("x", "n", "lo", "hi"), [(50, 50, 94.18, 100.00), (48, 50, 86.29, 99.51),
                                                  (43, 50, 73.26, 94.18), (45, 50, 78.19, 96.67),
                                                  (37, 50, 59.66, 85.37), (41, 50, 68.56, 91.42)])
def test_clopper_pearson_matches_minitab(x: int, n: int, lo: float, hi: float) -> None:
    a, b = attribute.clopper_pearson(x, n)
    assert 100 * a == pytest.approx(lo, abs=0.01)
    assert 100 * b == pytest.approx(hi, abs=0.01)


def _toy_study() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    std = rng.integers(1, 6, size=50)
    rows = []
    for a in ["A", "B", "C", "D"]:
        for t in (1, 2):
            noise = rng.random(50) < 0.1
            resp = np.where(noise, np.clip(std + rng.choice([-1, 1], 50), 1, 5), std)
            rows += [{"sample": i, "appraiser": a, "trial": t, "response": int(r), "standard": int(s)}
                     for i, (r, s) in enumerate(zip(resp, std, strict=True))]
    return pd.DataFrame(rows)


def test_minitab_se_structure() -> None:
    """Per-category SE values in the Minitab example depend only on n, m and the number of trials."""
    s = attribute.attribute_agreement(_toy_study())
    within_se = s.within["A"][2].iloc[0].se
    vs_std_se = s.vs_standard["A"][2].iloc[0].se
    between_se = s.between[2].iloc[0].se
    assert s.all_vs_standard is not None
    all_vs_se = s.all_vs_standard[2].iloc[0].se
    assert within_se == pytest.approx(0.141421, abs=1e-6)
    assert vs_std_se == pytest.approx(0.100000, abs=1e-6)
    assert between_se == pytest.approx(0.0267261, abs=1e-7)
    assert all_vs_se == pytest.approx(0.0500000, abs=1e-7)


def test_perfect_agreement() -> None:
    df = _toy_study()
    df["response"] = df["standard"]
    s = attribute.attribute_agreement(df)
    assert s.between[0].matched == 50
    assert s.between[1].kappa == pytest.approx(1.0)
    assert s.all_vs_standard is not None and s.all_vs_standard[1].kappa == pytest.approx(1.0)
