"""Compute metrics and confidence intervals from benchmarks."""

import itertools
import logging
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr

from contrailbench import io, uncertainty

from src.config import GCP_CONTRAILS_ORG_SINK, GCP_ERA5_SINK, GCP_UKMO_SINK, GCP_GOOGLE_SINK

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(process)d] %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

#: Location for dashboard assets
SINK = "gs://contrailbench-public-data/v2/dashboards/benchmarks"

#: Mapping from forecasts to benchmark location in GCS
FORECASTS = {
    "contrails-org": GCP_CONTRAILS_ORG_SINK,
    "era5": GCP_ERA5_SINK,
    "ukmo": GCP_UKMO_SINK,
    "google": GCP_GOOGLE_SINK,
}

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
DIMENSIONS = ["region", "season", "forecast", "min_lead", "buffer", "min_rhi", "min_ppcr"]

#: Significance level for confidence intervals
SIGNIFICANCE_LEVEL = 0.05

#: Bootstrap iterations
N = 10_000

#: Random seed
SEED = 301217

#: Number of parallel workers. Parallelization operates across
#: forecasts and seasons and increases memory consumptions.
NUM_WORKERS = 30


def _load(forecast: str, season: str) -> xr.Dataset:
    """Load benchmark data."""
    gcs_path = FORECASTS[forecast]
    dates = SEASONS[season]

    ds_list = []
    for date in dates:
        ds_list.append(io.load_dataset(f"{gcs_path}/{date:%Y%m%d}.nc"))
        
    return xr.concat(ds_list, dim="time")


def _statistics(ds: xr.Dataset) -> xr.Dataset:
    """Compute benchmark statistics."""
    out = xr.Dataset()

    out["penalty"] = (
        ds["flight_distance.adsb_dist_in_forecast_pcr"].sum(("flight_level", "time")) /
        ds["flight_distance.adsb_dist"].sum(("flight_level", "time"))
    )

    for obs in ["iagos", "gruan", "contrailwatch", "imperial"]:
        out[f"{obs}_hit_rate"] = (
            ds[f"{obs}_hit_rate.observed_pcr_area_in_forecast_pcr"].sum(("flight_level", "time")) /
            ds[f"{obs}_hit_rate.observed_pcr_area"].sum(("flight_level", "time"))
        )

    return out


def _flatten(theta: xr.Dataset, ci: xr.Dataset) -> pd.DataFrame:
    """Flatten bootstrapping results into dataframe."""
    for mode in theta["mode"].values:
        theta[f"imperial_{mode}_hit_rate"] = theta["imperial_hit_rate"].sel(mode=mode)
        ci[f"imperial_{mode}_hit_rate"] = ci["imperial_hit_rate"].sel(mode=mode)

    theta = theta.drop_vars("imperial_hit_rate")
    theta = theta.drop_dims("mode")
    ci = ci.drop_vars("imperial_hit_rate")
    ci = ci.drop_dims("mode")

    for var in ci.data_vars:
        for bound in ci["bound"].values:
            ci[f"{var}_{bound}"] = ci[var].sel(bound=bound)
        ci = ci.drop_vars(var)  # type: ignore[arg-type]
    ci = ci.drop_dims("bound")

    return pd.concat([theta.to_dataframe(), ci.to_dataframe()], axis="columns")


def postprocess(forecast: str, season: str) -> pd.DataFrame:
    """Postprocess a single forecast."""
    logger.info(f"{forecast}/{season} - loading data")
    ds = _load(forecast, season)

    seed = abs(hash(forecast + season))
    rng = np.random.default_rng(seed)
    logger.info(f"{forecast}/{season} - using rng seed {seed}")
    
    logger.info(f"{forecast}/{season} - bootstrapping")
    theta, ci = uncertainty.bootstrap(
        ds=ds,
        statistics=_statistics,
        alpha=SIGNIFICANCE_LEVEL,
        n=N,
        by=ds["time"].dt.date,
        rng=rng
    )

    logger.info(f"{forecast}/{season} - finished")
    df = _flatten(theta, ci)
    df = df.reset_index().assign(season=season, forecast=forecast)

    if forecast == "google":
        df = df.assign(min_lead=0)

    # reindex instead of relying on outer join to control column ordering and fill value
    return df.reindex(columns=pd.Index(DIMENSIONS).union(df.columns, sort=False), fill_value=pd.NA)


def main() -> None:
    """Program entrypoint."""
    forecasts, seasons = zip(*itertools.product(FORECASTS.keys(), SEASONS.keys()))  # noqa
    
    if NUM_WORKERS == 1:
        df_list = []
        for forecast, season in zip(forecasts, seasons):  # noqa
            df_list.append(postprocess(forecast, season))

    else:
        with ProcessPoolExecutor(max_workers=NUM_WORKERS) as pool:
            df_list = list(pool.map(postprocess, forecasts, seasons))

    df = pd.concat(df_list, axis="rows", ignore_index=True)
    df.to_csv(f"{SINK}/bootstrapped.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
