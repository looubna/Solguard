"""Margins of error for the report card.

  rate_interval      exact (Clopper-Pearson) 95 % interval of a rate k / n
  zero_upper         when 0 of n failed: the highest failure rate still possible (one-sided 95 %; about 3 / n,
                     the "rule of three")
  n_for_zero         how many cases with 0 failures are needed to claim a failure rate below p
  count_interval     exact 95 % interval of an event rate per hour (Poisson), e.g. false alarms per hour
  bootstrap          95 % interval of any statistic by re-drawing the units (people, shifts) at random
"""
import numpy as np
from scipy import stats

CONF = 0.95


def rate_interval(k: int, n: int, conf: float = CONF) -> tuple[float, float]:
    """Exact two-sided interval of k successes in n (Clopper-Pearson)."""
    if n <= 0:
        return (float('nan'), float('nan'))
    a = 1 - conf
    lo = 0.0 if k == 0 else float(stats.beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def wilson(p: float, n: float, conf: float = CONF) -> tuple[float, float]:
    """Interval of a rate p over n cases (Wilson score); n may be an effective count (whole shifts or people when the
    stored result is a rate over linked cases)."""
    if n <= 0:
        return (float('nan'), float('nan'))
    z = float(stats.norm.ppf(1 - (1 - conf) / 2))
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, float(c - h)), min(1.0, float(c + h))


def zero_upper(n: int, conf: float = CONF) -> float:
    """0 failures in n: the failure rate is below this with the given confidence (one-sided exact; ~3 / n at 95 %)."""
    return float('nan') if n <= 0 else 1 - (1 - conf) ** (1 / n)


def upper(k: int, n: int, conf: float = CONF) -> float:
    """One-sided exact upper bound of a failure rate k / n (for safety numbers: how bad it could still be)."""
    if n <= 0:
        return float('nan')
    return 1.0 if k >= n else float(stats.beta.ppf(conf, k + 1, n - k))


def n_for_zero(p: float, conf: float = CONF) -> int:
    """Cases with 0 failures needed to claim a failure rate below p."""
    return int(np.ceil(np.log(1 - conf) / np.log(1 - p)))


def count_interval(events: int, hours: float, conf: float = CONF) -> tuple[float, float]:
    """Exact interval of a rate per hour from a count of events (Poisson)."""
    if hours <= 0:
        return (float('nan'), float('nan'))
    a = 1 - conf
    lo = 0.0 if events == 0 else stats.chi2.ppf(a / 2, 2 * events) / 2
    hi = stats.chi2.ppf(1 - a / 2, 2 * events + 2) / 2
    return float(lo / hours), float(hi / hours)


def bootstrap(units: list, stat, n_boot: int = 2000, seed: int = 0, conf: float = CONF) -> tuple[float, float]:
    """Interval of stat(list of units) by re-drawing whole units (people, shifts) with replacement."""
    rng = np.random.default_rng(seed)
    n = len(units)
    vals = [stat([units[i] for i in rng.integers(0, n, n)]) for _ in range(n_boot)]
    a = (1 - conf) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))
