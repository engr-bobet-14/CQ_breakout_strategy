"""Performance and overfitting metrics on daily returns.

The one-dimensional functions ignore NaN days. Sharpe ratios are per day, not
annualised. An undefined value is NaN.
"""

from itertools import combinations

import numpy as np
from scipy import stats

from validation.settings import PBO_BLOCKS, PROFIT_FACTOR_CAP


def profit_factor_of_sums(gain, loss) -> np.ndarray:
    """Gains over losses, elementwise and capped, whatever the sign of `loss`. NaN if both are zero."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.minimum(gain / np.abs(loss), PROFIT_FACTOR_CAP)


def profit_factor(r: np.ndarray) -> float:
    """Sum of gains over sum of losses, capped. NaN if there are neither."""
    # NaN days fail both comparisons
    return float(profit_factor_of_sums(r[r > 0].sum(), r[r < 0].sum()))


def max_drawdown(log_r: np.ndarray) -> float:
    """Largest fall of equity from its running peak, as a negative fraction."""
    equity = np.cumsum(log_r[~np.isnan(log_r)])
    peak = np.maximum(np.maximum.accumulate(equity), 0.0)   # the start is a peak
    return float(np.expm1(np.min(equity - peak, initial=0.0)))


def sharpe(r: np.ndarray) -> float:
    """Mean over sample standard deviation."""
    r = r[~np.isnan(r)]
    # ptp, not std: the std of a constant series can round to just above zero
    if r.size < 2 or np.ptp(r) == 0:
        return np.nan
    return float(r.mean() / r.std(ddof=1))


def psr(sr: float, n: int, skew: float, kurt: float, benchmark: float = 0.0) -> float:
    """Probabilistic Sharpe ratio (Bailey and Lopez de Prado). `kurt` is non-excess."""
    spread = np.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf((sr - benchmark) * np.sqrt(n - 1) / spread))


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Expected maximum Sharpe ratio of `n_trials` trials that have no skill."""
    g = np.euler_gamma
    z = stats.norm.ppf([1 - 1 / n_trials, 1 - 1 / (n_trials * np.e)])
    return float(np.sqrt(var_sr) * ((1 - g) * z[0] + g * z[1]))


def dsr(r: np.ndarray, trial_sharpes: np.ndarray) -> float:
    """Deflated Sharpe ratio: PSR of `r` against the expected best of the trials.

    A trial with a NaN Sharpe counts towards the number of trials, not towards
    their variance.
    """
    r = r[~np.isnan(r)]
    sr = sharpe(r)
    defined = trial_sharpes[~np.isnan(trial_sharpes)]
    if np.isnan(sr) or defined.size < 2:
        return np.nan
    benchmark = expected_max_sharpe(len(trial_sharpes), np.var(defined, ddof=1))
    return psr(sr, r.size, stats.skew(r), stats.kurtosis(r, fisher=False), benchmark)


def pbo(R: np.ndarray, n_blocks: int = PBO_BLOCKS) -> float:
    """Probability of backtest overfitting by CSCV (Bailey et al.).

    `R` is days x candidates and `n_blocks` is even. It is the share of the
    half-in-sample splits in which the candidate with the best in-sample Sharpe
    ranks no higher than the median out of sample. A NaN Sharpe ranks last.
    """
    blocks = np.array_split(R, n_blocks)
    counts = np.array([np.sum(~np.isnan(b), axis=0) for b in blocks])
    sums = np.array([np.nansum(b, axis=0) for b in blocks])
    squares = np.array([np.nansum(b ** 2, axis=0) for b in blocks])

    # In this order, the complement of split i is split -1 - i
    splits = np.array(list(combinations(range(n_blocks), n_blocks // 2)))
    # Plain sums rather than a matrix product, so identical candidates tie exactly
    n, total, square = (x[splits].sum(axis=1) for x in (counts, sums, squares))
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = total / n
        var = (square - total * mean) / (n - 1)
        # A constant series leaves only rounding error in var
        defined = (n >= 2) & (var > 1e-12 * square / n)
        sr = np.where(defined, mean / np.sqrt(var), -np.inf)

    out = sr[::-1]
    picked = np.take_along_axis(out, sr.argmax(axis=1)[:, None], axis=1)
    below = (out < picked).sum(axis=1)
    tied = (out == picked).sum(axis=1)
    # Average rank is below + (tied + 1) / 2; logit(rank / (N + 1)) <= 0 means
    # rank <= (N + 1) / 2, which in integers is:
    return float(np.mean(2 * below + tied <= R.shape[1]))
