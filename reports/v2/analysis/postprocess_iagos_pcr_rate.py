"""Compute IAGOS PCR rates and confidence intervals."""

import logging
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr

from contrailbench import io, uncertainty

from src.config import GCP_IAGOS_PCR_RATE_SINK

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(process)d] %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

#: Mapping from seasons to dates
SEASONS = {
    "annual": pd.date_range("2025-01-01", "2025-12-31", freq="1D"),
    "spring": pd.date_range("2025-03-01", "2025-05-31", freq="1D"),
    "summer": pd.date_range("2025-06-01", "2025-08-31", freq="1D"),
    "autumn": pd.date_range("2025-09-01", "2025-11-30", freq="1D"),
    "winter": pd.Index.union(
        pd.date_range("2025-01-01", "2025-02-28", freq="1D"),
        pd.date_range("2025-12-01", "2025-12-31", freq="1D"),
    ),
}

#: Output dimensions
DIMENSIONS = ["region", "season"]

#: Output location
SINK = "iagos_pcr_rate.csv"

#: Significance level for confidence intervals
SIGNIFICANCE_LEVEL = 0.05

#: Bootstrap iterations
N = 1_000

#: Random seed
SEED = 301217

#: Number of parallel workers. Parallelization operates across
#: seasons and increases memory consumptions.
NUM_WORKERS = 4


def _load(season: str) -> xr.Dataset:
    """Load benchmark data."""
    dates = SEASONS[season]

    ds_list = []
    for date in dates:
        ds_list.append(io.load_dataset(f"{GCP_IAGOS_PCR_RATE_SINK}/{date:%Y%m%d}.nc"))
        
    return xr.concat(ds_list, dim="time")


def _statistics(ds: xr.Dataset) -> xr.Dataset:
    """Compute benchmark statistics."""
    out = xr.Dataset()

    out["pcr_rate"] = (
        ds["iagos_pcr_rate.pcr_dist"].sum(("flight_level", "time")) /
        ds["iagos_pcr_rate.total_dist"].sum(("flight_level", "time"))
    )

    return out


def _flatten(theta: xr.Dataset, ci: xr.Dataset) -> pd.DataFrame:
    """Flatten bootstrapping results into dataframe."""
    for var in ci.data_vars:
        for bound in ci["bound"].values:
            ci[f"{var}_{bound}"] = ci[var].sel(bound=bound)
        ci = ci.drop_vars(var)  # type: ignore[arg-type]
    ci = ci.drop_dims("bound")

    return pd.concat([theta.to_dataframe(), ci.to_dataframe()], axis="columns")


def postprocess(season: str) -> pd.DataFrame:
    """Postprocess a single season."""
    logger.info(f"{season} - loading data")
    ds = _load(season)

    seed = abs(hash(season))
    rng = np.random.default_rng(seed)
    logger.info(f"{season} - using rng seed {seed}")
    
    logger.info(f"{season} - bootstrapping")
    theta, ci = uncertainty.bootstrap(
        ds=ds,
        statistics=_statistics,
        alpha=SIGNIFICANCE_LEVEL,
        n=N,
        by=ds["time"].dt.date,
        rng=rng
    )

    logger.info(f"{season} - finished")
    df = _flatten(theta, ci)
    return df.reset_index().assign(season=season)


def main() -> None:
    """Program entrypoint."""
    seasons = SEASONS.keys()
    
    if NUM_WORKERS == 1:
        df_list = []
        for season in seasons:
            df_list.append(postprocess(season))

    else:
        with ProcessPoolExecutor(max_workers=NUM_WORKERS) as pool:
            df_list = list(pool.map(postprocess, seasons))

    df = pd.concat(df_list, axis="rows", ignore_index=True)
    df.to_csv(SINK, index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
