"""Comparisons of re-evaluated scores: paired over common-seed slices, or unpaired."""

import numpy as np
import pandas as pd
from scipy import stats


def paired_difference(a: pd.Series, b: pd.Series) -> dict:
    """Mean of a minus b over slices played on the same seeds, with a paired t-test."""
    joined = pd.concat({"a": a, "b": b}, axis=1, join="inner")
    test = stats.ttest_rel(joined["a"], joined["b"])
    low, high = test.confidence_interval(0.95)
    difference = joined["a"] - joined["b"]
    return {
        "difference": difference.mean(),
        "se": difference.sem(),
        "ci_low": low,
        "ci_high": high,
        "p": test.pvalue,
        "slices": len(joined),
        "paired": True,
    }


def unpaired_difference(a: float, se_a: float, b: float, se_b: float) -> dict:
    """a minus b for two scores on different seeds: standard errors in quadrature."""
    se = float(np.hypot(se_a, se_b))
    z = stats.norm.ppf(0.975)
    difference = a - b
    p = 2 * stats.norm.sf(abs(difference) / se)
    low, high = difference - z * se, difference + z * se
    return {"difference": difference, "se": se, "ci_low": low, "ci_high": high, "p": p}


def mean_band(values: np.ndarray, level: float, n_resamples: int, seed: int) -> tuple:
    """Percentile bootstrap band of the mean over rows (chains), per column."""
    band = stats.bootstrap(
        (values,),
        np.mean,
        axis=0,
        confidence_level=level,
        n_resamples=n_resamples,
        method="percentile",
        random_state=np.random.default_rng(seed),
    ).confidence_interval
    return band.low, band.high
