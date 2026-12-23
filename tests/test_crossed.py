from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

from msa import constants, crossed

# Minitab "Example of Crossed Gage R&R Study" (10 parts, 3 operators, 3 replicates, tolerance 8)
MINITAB = crossed.MeanSquares(p=10, o=3, r=3, ss_part=88.3619, ss_oper=3.1673, ss_inter=0.3590, ss_error=2.7589)


def test_minitab_example_anova_and_removal() -> None:
    g = crossed.gage_rr_from_ms(MINITAB, alpha_remove=0.05, tolerance=8)
    full = g.anova_full
    assert full.at["Part", "F"] == pytest.approx(492.291, rel=2e-3)
    assert full.at["Operator", "F"] == pytest.approx(79.406, rel=2e-3)
    assert full.at["Part * Operator", "p"] == pytest.approx(0.974, abs=1e-3)
    assert g.interaction_removed
    assert g.anova_reduced is not None
    assert g.anova_reduced.at["Repeatability", "ms"] == pytest.approx(0.03997, abs=1e-5)
    assert g.anova_reduced.at["Part", "F"] == pytest.approx(245.614, rel=2e-3)


def test_minitab_example_variance_components() -> None:
    g = crossed.gage_rr_from_ms(MINITAB, alpha_remove=0.05, tolerance=8)
    vc = g.varcomp["varcomp"]
    assert vc["Total Gage R&R"] == pytest.approx(0.09143, abs=2e-5)
    assert vc["Repeatability"] == pytest.approx(0.03997, abs=2e-5)
    assert vc["Operator"] == pytest.approx(0.05146, abs=2e-5)
    assert vc["Part-To-Part"] == pytest.approx(1.08645, abs=2e-5)
    pc = g.varcomp["pct_contribution"]
    assert pc["Total Gage R&R"] == pytest.approx(7.76, abs=0.01)
    ev = g.evaluation
    assert ev.at["Total Gage R&R", "sd"] == pytest.approx(0.30237, abs=2e-5)
    assert ev.at["Total Gage R&R", "pct_study_var"] == pytest.approx(27.86, abs=0.01)
    assert ev.at["Total Gage R&R", "pct_tolerance"] == pytest.approx(22.68, abs=0.01)
    assert ev.at["Part-To-Part", "pct_study_var"] == pytest.approx(96.04, abs=0.01)
    assert g.ndc == 4


def test_interaction_kept_when_alpha_is_large() -> None:
    g = crossed.gage_rr_from_ms(MINITAB, alpha_remove=0.99)
    assert not g.interaction_removed
    assert "Operator*Part" in g.varcomp.index
    assert g.varcomp.at["Operator*Part", "varcomp"] == 0.0  # MS_PO < MS_E -> negative -> 0


@pytest.mark.parametrize(("n", "d2", "d3"), [(2, 1.128, 0.853), (3, 1.693, 0.888), (5, 2.326, 0.864),
                                              (10, 3.078, 0.797)])
def test_d2_d3_table(n: int, d2: float, d3: float) -> None:
    assert constants.d2(n) == pytest.approx(d2, abs=5e-4)
    assert constants.d3(n) == pytest.approx(d3, abs=5e-4)


def test_aiag_k_constants() -> None:
    assert constants.k1(2) == pytest.approx(0.8862, abs=1e-4)
    assert constants.k1(3) == pytest.approx(0.5908, abs=1e-4)
    assert constants.k2(2) == pytest.approx(0.7071, abs=1e-4)
    assert constants.k2(3) == pytest.approx(0.5231, abs=1e-4)
    assert constants.k3(5) == pytest.approx(0.4030, abs=1e-4)
    assert constants.k3(10) == pytest.approx(0.3146, abs=1e-4)


def _study(plos: pd.DataFrame, muscle: str, measure: str) -> pd.DataFrame:
    s = plos.query("muscle == @muscle and measure == @measure")
    return s.rename(columns={"image": "part", "rater": "operator"})


def test_sums_of_squares_match_statsmodels(plos: pd.DataFrame) -> None:
    s = _study(plos, "VL", "thickness")
    ms = crossed.sums_of_squares(s, "part", "operator", "value")
    fit = smf.ols("value ~ C(part) * C(operator)", data=s).fit()
    tab = anova_lm(fit, typ=2)
    assert ms.ss_part == pytest.approx(tab.loc["C(part)", "sum_sq"], rel=1e-9)
    assert ms.ss_oper == pytest.approx(tab.loc["C(operator)", "sum_sq"], rel=1e-9)
    assert ms.ss_inter == pytest.approx(tab.loc["C(part):C(operator)", "sum_sq"], rel=1e-9)
    assert ms.ss_error == pytest.approx(tab.loc["Residual", "sum_sq"], rel=1e-9)


def test_unbalanced_raises(plos: pd.DataFrame) -> None:
    s = _study(plos, "VL", "thickness").iloc[1:]
    with pytest.raises(ValueError):
        crossed.sums_of_squares(s, "part", "operator", "value")


# Cleary et al. (2022) Table 2: inter-rater ICC(2,k) and SEM computed from rater means of 3 trials
PAPER_TABLE2 = {
    ("VL", "thickness"): (0.993, 0.048), ("RF", "thickness"): (0.984, 0.056), ("FDI", "thickness"): (0.614, 0.075),
    ("VL", "area"): (0.987, 0.796), ("RF", "area"): (0.997, 0.306), ("FDI", "area"): (0.842, 0.223),
    ("VL", "echo"): (0.997, 0.937), ("RF", "echo"): (0.999, 0.694), ("FDI", "echo"): (0.962, 1.751),
}


# ICC(2,k) reproduces the paper for these 5 studies; for RF thickness (0.991 vs 0.984), FDI thickness
# (0.684 vs 0.614), VL area (0.991 vs 0.987) and VL echo (0.999 vs 0.997) it does not, and neither do
# ICC(3,k), ICC(1,k) or trial-1-only variants. The paper used a custom Excel sheet whose formula is not
# given. SEM = sqrt(MS_E) matches all 9, which is the check that the data are loaded correctly.
ICC_REPRODUCED = {("RF", "area"), ("FDI", "area"), ("RF", "echo"), ("FDI", "echo"), ("VL", "thickness")}


def _rater_means(plos: pd.DataFrame, muscle: str, measure: str) -> np.ndarray:
    s = plos.query("muscle == @muscle and measure == @measure")
    return s.groupby(["image", "rater"])["value"].mean().unstack("rater").to_numpy()


@pytest.mark.parametrize(("key", "expected"), list(PAPER_TABLE2.items()))
def test_sem_matches_paper(plos: pd.DataFrame, key: tuple[str, str], expected: tuple[float, float]) -> None:
    res = crossed.icc_2k(_rater_means(plos, *key))
    assert res.sem == pytest.approx(expected[1], abs=5e-4)


@pytest.mark.parametrize("key", sorted(ICC_REPRODUCED))
def test_icc_matches_paper(plos: pd.DataFrame, key: tuple[str, str]) -> None:
    res = crossed.icc_2k(_rater_means(plos, *key))
    assert res.icc == pytest.approx(PAPER_TABLE2[key][0], abs=2.5e-3)


def test_xbar_r_on_perfect_data() -> None:
    rows = [{"part": p, "operator": o, "value": float(p)} for p in range(5) for o in range(3) for _ in range(2)]
    x = crossed.gage_rr_xbar_r(pd.DataFrame(rows))
    assert x.ev == 0 and x.av == 0
    assert x.pv == pytest.approx(4 * constants.k3(5))


def test_xbar_r_close_to_anova_on_plos(plos: pd.DataFrame) -> None:
    s = _study(plos, "RF", "area")
    a = crossed.gage_rr_anova(s)
    x = crossed.gage_rr_xbar_r(s)
    assert np.isfinite(x.pct_grr)
    # the two methods estimate the same quantity; on 15 parts they should agree within a factor of 2
    assert 0.5 < x.grr / a.evaluation.at["Total Gage R&R", "sd"] < 2.0
