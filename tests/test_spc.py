"""NIST e-Handbook mpc622: check standard 137, probe 2362."""

from __future__ import annotations

import pandas as pd
import pytest

from msa import spc


def test_check_standard_location_chart(nist_check: pd.DataFrame) -> None:
    c = spc.check_standard_charts(nist_check)
    assert c.center == pytest.approx(97.0698, abs=1e-4)
    assert c.s2 == pytest.approx(0.02680, abs=1e-5)
    assert c.df2 == 24
    assert c.ucl == pytest.approx(97.1234, abs=1e-4)
    assert c.lcl == pytest.approx(97.0162, abs=1e-4)


def test_check_standard_precision_chart(nist_check: pd.DataFrame) -> None:
    c = spc.check_standard_charts(nist_check)
    assert c.s1 == pytest.approx(0.06139, abs=1e-5)
    assert c.df1 == 125
    assert c.f_crit == pytest.approx(2.29, abs=0.01)
    # handbook prints UCL 0.09238; s1 * sqrt(F) with its own rounded values gives about 0.0929
    assert c.ucl_sd == pytest.approx(0.0929, abs=5e-4)


def test_imr_limits() -> None:
    lim = spc.imr_limits([1.0, 2.0, 1.0, 2.0])
    assert lim["mr_bar"] == 1.0
    assert lim["center"] == 1.5
