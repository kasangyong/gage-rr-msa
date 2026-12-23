from __future__ import annotations

import pandas as pd
import pytest

from msa import io


def _load(fn):  # type: ignore[no-untyped-def]
    try:
        return fn()
    except FileNotFoundError:
        pytest.skip("NIST raw data not present; run scripts/fetch_data.py")


@pytest.fixture(scope="session")
def nist() -> pd.DataFrame:
    return _load(io.load_nist_gauge)


@pytest.fixture(scope="session")
def nist_bias() -> pd.DataFrame:
    return _load(io.load_nist_bias)


@pytest.fixture(scope="session")
def nist_check() -> pd.DataFrame:
    return _load(io.load_nist_check_standard)


@pytest.fixture(scope="session")
def plos() -> pd.DataFrame:
    return io.load_plos_ultrasound()
