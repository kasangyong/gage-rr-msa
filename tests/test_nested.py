"""NIST e-Handbook published values (mpc612, mpc632) for probe 2362.

Published tables have 4 decimals; values that sit on a rounding boundary (e.g. 99.30595 printed as
99.3060) need a tolerance slightly above half a unit in the last place, so RND = 6e-5 is used."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from msa import nested

PROBE = 2362
RND = 6e-5


def test_level2_table_matches_mpc612(nist: pd.DataFrame) -> None:
    t = nested.level2_table(nist, PROBE).set_index(["run", "wafer"])
    published = {  # (run, wafer): (average, stddev)
        (1, 138): (95.0928, 0.0359), (1, 139): (99.3060, 0.0472), (1, 140): (96.0357, 0.0273),
        (1, 141): (101.0602, 0.0232), (1, 142): (94.2148, 0.0274),
        (2, 138): (95.1243, 0.0453), (2, 139): (99.3098, 0.0215), (2, 140): (96.0765, 0.0276),
        (2, 141): (101.0790, 0.0537), (2, 142): (94.2438, 0.0370),
    }
    for key, (avg, sd) in published.items():
        assert t.loc[key, "mean"] == pytest.approx(avg, abs=RND)
        assert t.loc[key, "std"] == pytest.approx(sd, abs=RND)
        assert t.loc[key, "df"] == 5


def test_level2_pooled(nist: pd.DataFrame) -> None:
    l2 = nested.level2(nist, PROBE)
    assert l2["run1"].sd == pytest.approx(0.0333, abs=5e-5) and l2["run1"].df == 25
    assert l2["run2"].sd == pytest.approx(0.0388, abs=5e-5) and l2["run2"].df == 25
    assert l2["pooled"].sd == pytest.approx(0.0362, abs=5e-5) and l2["pooled"].df == 50


def test_level3_matches_mpc612(nist: pd.DataFrame) -> None:
    t = nested.level3_table(nist, PROBE).set_index("wafer")
    published = {138: (-0.0315, 0.0223), 139: (-0.0038, 0.0027), 140: (-0.0408, 0.0289),
                 141: (-0.0188, 0.0133), 142: (-0.0290, 0.0205)}
    for wafer, (diff, sd) in published.items():
        assert t.loc[wafer, "diff"] == pytest.approx(diff, abs=RND)
        # the handbook computed the SD from the rounded difference (0.0315/sqrt(2) = 0.02227 -> 0.0223)
        assert t.loc[wafer, "std"] == pytest.approx(sd, abs=1e-4)
    l3 = nested.level3(nist, PROBE)
    # published 0.0197; the computed value is 0.01965, so the handbook rounded up a value at the boundary
    assert l3.sd == pytest.approx(0.0197, abs=1e-4) and l3.df == 5


def test_level1_matches_budget_value_not_mpc612(nist: pd.DataFrame) -> None:
    """mpc632 error budget lists repeatability 0.0729 (300 df); mpc612 prints 0.0710.
    Our pooled value matches 0.0729. The 0.0710 discrepancy is documented in docs/phases/measure.md."""
    l1 = nested.level1(nist, PROBE)
    assert l1["pooled"].sd == pytest.approx(0.0729, abs=5e-5)
    assert l1["pooled"].df == 300
    assert l1["run1"].df == 150 and l1["run2"].df == 150


def test_components_reproduce_mpc632() -> None:
    """mpc632 uses s1 = 0.0710, s2 = 0.0362, s3 = 0.0197 -> s_days 0.0217, s_runs 0.0130."""
    c = nested.components(0.0710, 0.0362, 0.0197)
    assert c.s_days == pytest.approx(0.0217, abs=1e-4)
    assert c.s_runs == pytest.approx(0.0130, abs=1e-4)


def test_uncertainty_reproduces_mpc632() -> None:
    u = nested.type_a_uncertainty(nested.Pooled(0.0362, 50), nested.Pooled(0.0197, 5), nested.Pooled(0.0162, 5))
    assert u.u == pytest.approx(0.0388, abs=1e-4)
    assert round(u.nu) == 42
    assert u.k == pytest.approx(2.018, abs=1e-3)
    assert u.expanded == pytest.approx(0.078, abs=5e-4)


def test_probe_bias_recomputed_equals_mpc61a(nist: pd.DataFrame, nist_bias: pd.DataFrame) -> None:
    # 8 of 50 cells differ by up to 8.7e-5: MPC61A seems to be computed from rounded averages
    mine = nested.probe_bias(nist).set_index(["wafer", "probe"]).sort_index()
    theirs = nist_bias.set_index(["wafer", "probe"]).sort_index()
    np.testing.assert_allclose(mine[["d1", "d2"]].to_numpy(), theirs[["d1", "d2"]].to_numpy(), atol=1e-4)


def test_probe_2362_bias_summary(nist_bias: pd.DataFrame) -> None:
    b = nested.bias_summary(nist_bias, PROBE)
    assert b.mean_run1 == pytest.approx(-0.0272, abs=1e-4)
    assert b.mean_run2 == pytest.approx(-0.0513, abs=1e-4)
    assert b.mean == pytest.approx(-0.0393, abs=1e-4)
    assert b.sd.sd == pytest.approx(0.0162, abs=1e-4)


def test_bartlett_equal_variances_gives_zero() -> None:
    chi2, p = nested.bartlett_from_pooled(np.array([0.01, 0.01, 0.01]), np.array([10, 20, 30]))
    assert chi2 == pytest.approx(0.0, abs=1e-12)
    assert p == pytest.approx(1.0)


def test_gage_summary_logic() -> None:
    df = pd.DataFrame({"probe": 1, "run": [1, 2] * 2, "wafer": [1, 1, 2, 2], "day": 1, "avg": [0.0, 0.0, 2.0, 2.0]})
    g = nested.gage_summary(df, 1, s_meas=0.1, s3=0.0, tolerances=(1.0,))
    # wafer means 0 and 2 -> var 2 -> sd_part sqrt(2)
    assert g.sd_part == pytest.approx(np.sqrt(2))
    assert g.ndc == int(np.floor(np.sqrt(2) * np.sqrt(2) / 0.1))
    assert g.pct_tolerance[1.0] == pytest.approx(60.0)
