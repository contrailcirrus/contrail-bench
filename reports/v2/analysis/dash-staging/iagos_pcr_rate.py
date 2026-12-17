"""Compute IAGOS PCR rates and confidence intervals."""

import logging
import itertools
import tempfile
from concurrent.futures import ProcessPoolExecutor, wait

import numpy as np
import pandas as pd
import xarray as xr

from contrailbench import io, uncertainty

from src.config import FLIGHT_LEVELS, REGIONS

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(process)d] %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

#: Location for dashboard assets
SINK = "gs://contrailbench-public-data/v2/dashboards/iagos-pcr-rate"

#: Location of ADSB evaluation data
ADSB_EVALUATION_DATA = "gs://contrailbench-public-data/v2/evaluation-datasets/adsb"

#: Location of IAGOS evaluation data
IAGOS_EVALUATION_DATA = "gs://contrailbench-public-data/v2/evaluation-datasets/iagos"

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

#: Significance level for confidence intervals
SIGNIFICANCE_LEVEL = 0.05

#: Bootstrap iterations
N = 10_000

#: Random seed
SEED = 301217

#: Number of parallel workers. Parallelization operates across
#: days during the initial reduction and seasons during bootstrapping.
NUM_WORKERS = 30


def _load(season: str) -> xr.Dataset:
    """Load benchmark data."""
    try:
        ds = io.load_dataset(f"{SINK}/reduced.nc")
    except FileNotFoundError as e:
        msg = "Cached dataset not available. Call `reduce` with `use_cached=False`."
        raise FileNotFoundError(msg) from e

    dates = SEASONS[season]
    return ds.sel(time=ds["time"].isin(dates))


def _statistics(ds: xr.Dataset) -> xr.Dataset:
    """Compute benchmark statistics."""
    out = xr.Dataset()

    out["pcr_rate"] = (
        ds["pcr_distance"].sum("time") /
        ds["total_distance"].sum("time")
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


def _downselect(df: pd.DataFrame, extent: tuple[float, float, float, float] | None) -> pd.DataFrame:
    """Downselect dataframe."""
    if extent is None:
        return df

    lon_min, lon_max, lat_min, lat_max = extent
    if lon_min <= lon_max:
        mask = df["longitude"].between(lon_min, lon_max)
    else:
        mask = (df["longitude"] >= lon_min) | (df["longitude"] <= lon_max)
    
    mask = mask & df["latitude"].between(lat_min, lat_max)
    return df[mask]


def _collect(date: pd.Timestamp) -> xr.Dataset:
    """Collect IAGOS statistics for a single day."""
    logger.info(f"{date:%Y-%m-%d} - collecting shards")
    total_distance = dict(zip(REGIONS.keys(), [0] * len(REGIONS)))
    pcr_distance = dict(zip(REGIONS.keys(), [0] * len(REGIONS)))
    
    for time in pd.date_range(date, date + pd.Timedelta(hours=23), freq="1h"):
        for flight_level in FLIGHT_LEVELS:
            
            shard = f"{int(time.timestamp())}_{flight_level}.pq"
            full_df = pd.read_parquet(f"{IAGOS_EVALUATION_DATA}/{shard}")
            full_adsb = pd.read_parquet(f"{ADSB_EVALUATION_DATA}/{shard}")
            
            for region, extent in REGIONS.items():
                df = _downselect(full_df, extent)
                adsb = _downselect(full_adsb, extent)
                
                adsb = adsb.set_index(["longitude", "latitude"])
                total = adsb.reindex(df.set_index(["longitude", "latitude"]).index).sum().item()
                pcr = adsb.reindex(df[df["pcr_distance"] > 0].set_index(["longitude", "latitude"]).index).sum().item()

                total_distance[region] += total
                pcr_distance[region] += pcr

    logger.info(f"{date:%Y-%m-%d} - finished collecting shards")
    df = pd.DataFrame({"total_distance": total_distance, "pcr_distance": pcr_distance})
    df.index.name = "region"
    return df.to_xarray().expand_dims(time=[date])


def reduce(use_cached: bool = True) -> None:
    """Reduce IAGOS shards into a single dataset."""
    if use_cached:
        return

    dates = SEASONS["annual"]

    if NUM_WORKERS == 1:
        ds_list = []
        for date in dates:
            ds_list.append(_collect(date))

    else:
        with ProcessPoolExecutor(max_workers=NUM_WORKERS) as pool:
            ds_list = list(pool.map(_collect, dates))

    logger.info("combining reduced shards")
    ds = xr.combine_nested(ds_list, concat_dim="time")
    sink = f"{SINK}/reduced.nc"
    io.write(sink, ds.to_netcdf())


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
    reduce(use_cached=True)
    seasons = SEASONS.keys()
    
    if NUM_WORKERS == 1:
        df_list = []
        for season in seasons:
            df_list.append(postprocess(season))

    else:
        with ProcessPoolExecutor(max_workers=NUM_WORKERS) as pool:
            df_list = list(pool.map(postprocess, seasons))

    df = pd.concat(df_list, axis="rows", ignore_index=True)
    df.to_csv(f"{SINK}/bootstrapped.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
