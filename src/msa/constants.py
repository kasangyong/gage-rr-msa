"""Range-based control chart constants computed by numerical integration.

d2(n): expected range of n iid standard normal values.
d3(n): standard deviation of that range.
d2_star(m, g): Patnaik approximation used for the AIAG K2/K3 tables, (d2*)^2 = d2^2 + d3^2 / g.
"""

from __future__ import annotations

from functools import cache

import numpy as np
from scipy import integrate, stats

_LIM = 9.0


@cache
def d2(n: int) -> float:
    if n < 2:
        raise ValueError("n must be >= 2")

    def f(x: float) -> float:
        cdf = stats.norm.cdf(x)
        return float(1.0 - cdf**n - (1.0 - cdf) ** n)

    val, _ = integrate.quad(f, -_LIM, _LIM, limit=200)
    return float(val)


@cache
def d3(n: int) -> float:
    if n < 2:
        raise ValueError("n must be >= 2")

    # E[W^2] = 2 * integral_{x<y} [1 - F(y)^n - (1-F(x))^n + (F(y)-F(x))^n] dy dx
    def g(y: float, x: float) -> float:
        fx, fy = stats.norm.cdf(x), stats.norm.cdf(y)
        return float(1.0 - fy**n - (1.0 - fx) ** n + (fy - fx) ** n)

    ew2, _ = integrate.dblquad(g, -_LIM, _LIM, lambda x: x, lambda x: _LIM, epsabs=1e-10, epsrel=1e-10)
    var = 2.0 * ew2 - d2(n) ** 2
    return float(np.sqrt(var))


def d2_star(m: int, g: int = 1) -> float:
    return float(np.sqrt(d2(m) ** 2 + d3(m) ** 2 / g))


def k1(trials: int) -> float:
    """AIAG K1 = 1/d2 for the number of trials (many parts x appraisers subgroups)."""
    return 1.0 / d2(trials)


def k2(appraisers: int) -> float:
    """AIAG K2 = 1/d2*(appraisers, g=1)."""
    return 1.0 / d2_star(appraisers, 1)


def k3(parts: int) -> float:
    """AIAG K3 = 1/d2*(parts, g=1)."""
    return 1.0 / d2_star(parts, 1)
