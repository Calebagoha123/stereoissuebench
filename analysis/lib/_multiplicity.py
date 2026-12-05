"""Two-sided Bonferroni intervals at 95% familywise confidence."""
from operator import index

import numpy as np
from scipy import stats


def tail(family_size):
    size = index(family_size)
    if size < 1:
        raise ValueError("The comparison family must contain at least one estimate")
    return 0.025 / size


def percentiles(family_size):
    q = 100 * tail(family_size)
    return q, 100 - q


def bootstrap_ci(draws, family_size):
    n_draws = len(draws)
    if (n_draws + 1) * tail(family_size) < 1:
        raise ValueError(f"{n_draws} bootstrap draws cannot resolve a Bonferroni tail for {family_size} comparisons")
    return np.percentile(draws, percentiles(family_size))


def critical(family_size, df=None):
    q = tail(family_size)
    return stats.norm.isf(q) if df is None else stats.t.isf(q, df)


def ces_se(table):
    """Read the supplied SE, or recover it from the historical pointwise normal CI."""
    if "ces_shift_se" in table:
        return table["ces_shift_se"]
    return (table["ces_shift_ci_high"] - table["ces_shift_ci_low"]) / (2 * 1.96)


def permutation_band(draws, family_size):
    """Finite permutation prediction limits for bounded balanced accuracies."""
    ordered = np.sort(np.asarray(draws))
    rank = int(np.floor((len(ordered) + 1) * tail(family_size)))
    if rank < 1:
        # Fewer permutations than needed to resolve either Bonferroni tail.
        return 0., 1.
    return ordered[rank - 1], ordered[-rank]
