"""Utilities for uncertainty quantification."""

from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import numpy.typing as npt
import xarray as xr
from scipy.stats import norm


def bootstrap(
    ds: xr.Dataset,
    statistics: Callable[[xr.Dataset], xr.Dataset],
    alpha: float,
    n: int | Iterable[Any],
    by: xr.DataArray,
    rng: np.random.Generator,
) -> tuple[xr.Dataset, xr.Dataset]:
    """Compute bias-corrected and accelerated bootstrap confidence intervals.

    See Efron (1984), https://doi.org/10.2307/2289144.

    Parameters
    ----------
    ds : xr.Dataset
        Raw measurements.
    statistics : Callable[[xr.Dataset], xr.Dataset]
        Function that computes statistics from measurements and returns results
        as a Dataset. Confidence interval calculations are vectorized across
        all dimensions and variables returned by this function.
    alpha : float
        Significance level. Set to 0.05 to compute two-sided 95% confidence intervals.
    n : int or iterable of Any
        Number of boostrap iterations. An iterator can be provided
        (in order, e.g., to display a progress bar during resampling),
        in which case resampling continues until the iterator is exhausted.
    by : xr.DataArray
        Values used to group values (i.e., to set bootstrap blocks) before resampling.
    rng : np.random.Generator
        Random number generator used for resampling.

    Returns
    -------
    xr.Dataset
        Sample estimates for statistics.
    xr.Dataset
        Confidence intervals for statistics.

    """
    groups = ds.groupby(by).groups
    keys = np.fromiter(groups.keys(), dtype=object)

    if isinstance(n, int):
        n = range(n)

    # Generate bootstrap samples
    theta_star_list = []
    for _ in n:
        samples = rng.choice(keys, keys.size, replace=True)
        idx = np.concatenate([groups[key] for key in samples])
        resampled = ds.isel(time=idx)
        theta_star_list.append(statistics(resampled))

    # Compute bias correction factor based on proportion of bootstrap
    # samples less than the observed estimate
    theta_star = xr.concat(theta_star_list, dim="sample")
    theta = statistics(ds)
    z0 = xr.apply_ufunc(norm.ppf, (theta_star < theta).mean("sample"))

    # Compute acceleration factor based on skewness of jackknife replicates
    jn = jackknife(ds, statistics, by)
    jn_bar = jn.mean("replicate")
    a = ((jn - jn_bar) ** 3).sum("replicate") / (6.0 * ((jn - jn_bar) ** 2).sum("replicate") ** 1.5)

    # Adjust quantiles used for confidence intervals values based on
    # bias correction and acceleration factors
    z1 = norm.ppf(alpha / 2.0)
    z2 = norm.ppf(1.0 - alpha / 2.0)
    q1 = xr.apply_ufunc(norm.cdf, (z0 + (z0 + z1) / (1.0 - a * (z0 + z1))))
    q2 = xr.apply_ufunc(norm.cdf, (z0 + (z0 + z2) / (1.0 - a * (z0 + z2))))

    # Compute quantiles, vectorizing across all non-sample dimensions
    q = xr.concat(
        [
            q1.expand_dims(bound=["lower"]),
            q2.expand_dims(bound=["upper"]),
        ],
        dim="bound",
    )

    ci = xr.apply_ufunc(_quantile, theta_star, q, input_core_dims=[["sample"], []], vectorize=True)

    return theta, ci


def jackknife(
    ds: xr.Dataset,
    statistic: Callable[[xr.Dataset], xr.Dataset],
    by: xr.DataArray,
) -> xr.Dataset:
    """Compute jacknife replicates.

    Parameters
    ----------
    ds : xr.Dataset
        Raw measurements.
    statistics : Callable[[xr.Dataset], xr.Dataset]
        Function that computes statistics from measurements and returns results
        as a Dataset. Confidence interval calculations are vectorized across
        all dimensions and variables returned by this function.
    by : xr.DataArray
        Values used to group values (i.e., to set bootstrap blocks) before resampling.

    Returns
    -------
    xr.Dataset
        Jackknife replicates.

    """
    groups = ds.groupby(by).groups
    keys = np.fromiter(groups.keys(), dtype=object)

    jn_list = []
    for drop in keys:
        idx = np.concatenate([groups[key] for key in keys if key != drop])
        subset = ds.isel(time=idx)
        jn_list.append(statistic(subset))

    return xr.concat(jn_list, dim="replicate")


def _quantile(
    a: npt.NDArray[np.floating],
    q: npt.NDArray[np.floating],
    axis: int | tuple[int, ...] | None = None,
    **kwargs: Any,
) -> npt.NDArray[np.floating]:
    """Wrapper for np.quantile that returns np.nan when q is outside [0, 1]."""
    mask = (q >= 0.0) & (q <= 1.0)
    out = np.quantile(a, np.where(mask, q, 0.0), axis=axis, **kwargs)
    mask = mask.reshape(q.shape + (1,) * (out.ndim - q.ndim))
    return np.where(mask, out, np.nan)
