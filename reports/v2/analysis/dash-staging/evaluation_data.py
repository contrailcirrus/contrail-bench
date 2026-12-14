"""Stage grid cell counts for the ContrailBench v2 evaluation data dashboard.

A grid cell here is one 0.25 degree cell, in one hour, at one flight level. Writes:

- ``regions.json``: bounds of the benchmarking regions
- ``<year>/coverage.csv``: grid cells per day, region and source. ``flagged_cells`` are what the
  hit rates are scored on: cells in PCR (IAGOS, GRUAN) or with a contrail seen by satellite
  (ContrailWatch, Imperial). ``sampled_cells`` are all cells observed, and ``pcr_amount`` and
  ``sampled_amount`` are flight distance (IAGOS) or number of samples (GRUAN). Only IAGOS and
  GRUAN record these last three.
- ``<year>/locations/<source>.parquet``: cells per season in each 0.25 degree square, for the
  map. ``total`` counts all cells where recorded, otherwise cells with contrails. ``pcr`` counts
  cells in PCR.

Run from ``reports/v2/analysis``::

    PYTHONPATH=. pipenv run python dash-staging/evaluation_data.py
"""

import argparse
import datetime
import io
import json
import logging
import multiprocessing
import re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import fsspec
import numpy as np
import pandas as pd
from src.config import FLIGHT_LEVELS, LATITUDE, LONGITUDE, REGIONS

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(process)d] %(levelname)s %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)
logging.getLogger("urllib3.connectionpool").setLevel(logging.ERROR)

INPUTS = {
    2024: "gs://contrailbench-public-data/v1",
    2025: "gs://contrails-301217-contrail-bench/v2/evaluation-datasets",
}

SINK = "gs://contrailbench-public-data/v2/dashboards/evaluation-data"

SOURCES = {
    "iagos": ("iagos", "pcr_distance", "total_distance"),
    "gruan": ("gruan", "pcr_count", "total_count"),
    "contrailwatch": ("contrailwatch", "attributed_flight_distance", None),
    "imperial_low": ("imperial-attributions", "attributed_flight_distance_low", None),
    "imperial_medium": ("imperial-attributions", "attributed_flight_distance_medium", None),
    "imperial_high": ("imperial-attributions", "attributed_flight_distance_high", None),
}

UNAVAILABLE = {(2024, "imperial-attributions")}

SEASONS = {
    "winter": (12, 1, 2),
    "spring": (3, 4, 5),
    "summer": (6, 7, 8),
    "autumn": (9, 10, 11),
}

SHARD = re.compile(r"(\d{10})_\d{3}\.pq")

SHARDS_PER_DAY = 24 * len(FLIGHT_LEVELS)


def _list_days(root: str, folder: str, year: int) -> dict[datetime.date, list[str]]:
    """List the data shards of one dataset by day, checking that the year is complete."""
    fs, path = fsspec.core.url_to_fs(f"{root}/{folder}")

    days = defaultdict(list)
    for shard in sorted(fs.ls(path, detail=False)):
        if match := SHARD.fullmatch(shard.rsplit("/", 1)[-1]):
            date = datetime.datetime.fromtimestamp(int(match[1]), datetime.UTC).date()
            if date.year == year:
                days[date].append(shard)

    for date in pd.date_range(f"{year}-01-01", f"{year}-12-31").date:
        if len(days[date]) != SHARDS_PER_DAY:
            msg = f"{root}/{folder} {date}: found {len(days[date])} of {SHARDS_PER_DAY} shards"
            raise ValueError(msg)

    return days


def _locate(df: pd.DataFrame, column: str) -> np.ndarray:
    """Get the grid index of each cell with a positive value."""
    seen = df.loc[df[column] > 0, ["latitude", "longitude"]].to_numpy(dtype=float)
    row, col = np.rint((seen + [90, 180]) * 4).astype(int).T
    return row * len(LONGITUDE) + col % len(LONGITUDE)


def count_day(
    root: str, folder: str, date: datetime.date, shards: list[str]
) -> tuple[list[dict], dict[tuple[str, str, str], np.ndarray]]:
    """Count one day of one dataset.

    Returns coverage rows, and the grid indices to add to each (source, season, column) map.
    """
    fs, _ = fsspec.core.url_to_fs(root)
    contents = fs.cat(shards)
    frames = [pd.read_parquet(io.BytesIO(contents[shard])) for shard in shards]
    df = pd.concat([f for f in frames if len(f)] or frames[:1], ignore_index=True)

    season = next(name for name, months in SEASONS.items() if date.month in months)
    sources = {name: columns for name, columns in SOURCES.items() if columns[0] == folder}

    locations = {}
    for source, (_, flagged, sampled) in sources.items():
        locations[source, season, "total"] = _locate(df, sampled or flagged)
        if sampled:
            locations[source, season, "pcr"] = _locate(df, flagged)

    rows = []
    for region, bounds in REGIONS.items():
        if bounds is None:
            inside = pd.Series(True, index=df.index)
        else:
            west, east, south, north = bounds
            inside = df["longitude"].between(west, east) & df["latitude"].between(south, north)

        for source, (_, flagged, sampled) in sources.items():
            rows.append(
                {
                    "date": date,
                    "region": region,
                    "source": source,
                    "flagged_cells": (inside & (df[flagged] > 0)).sum(),
                    "sampled_cells": (inside & (df[sampled] > 0)).sum() if sampled else None,
                    "pcr_amount": round(float(df.loc[inside, flagged].sum()), 1)
                    if sampled
                    else None,
                    "sampled_amount": (
                        round(float(df.loc[inside, sampled].sum()), 1) if sampled else None
                    ),
                }
            )

    return rows, locations


def stage_year(year: int, root: str, output: str) -> None:
    """Count and write one year of evaluation data."""
    jobs = []
    for folder in sorted({folder for folder, _, _ in SOURCES.values()}):
        if (year, folder) in UNAVAILABLE:
            continue
        logger.info(f"{year} - listing {folder}")
        days = _list_days(root, folder, year)
        jobs += [(root, folder, date, shards) for date, shards in days.items()]

    rows = []
    grids = defaultdict(lambda: np.zeros(len(LATITUDE) * len(LONGITUDE), dtype=np.int32))

    with ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn")) as pool:
        for i, (day_rows, locations) in enumerate(pool.map(count_day, *zip(*jobs, strict=True))):
            rows += day_rows
            for key, cells in locations.items():
                grid = grids[key]
                grid += np.bincount(cells, minlength=grid.size).astype(np.int32)
            if (i + 1) % 100 == 0:
                logger.info(f"{year} - counted {i + 1} of {len(jobs)} dataset days")

    fs, path = fsspec.core.url_to_fs(f"{output}/{year}/locations")
    fs.makedirs(path, exist_ok=True)

    coverage = pd.DataFrame(rows).sort_values(["date", "region", "source"])
    coverage["sampled_cells"] = coverage["sampled_cells"].astype("Int64")
    coverage.to_csv(f"{output}/{year}/coverage.csv", index=False)
    logger.info(f"{year} - wrote {len(coverage)} coverage rows")

    for source, (_, _, sampled) in SOURCES.items():
        _write_locations(source, sampled is not None, grids, f"{output}/{year}/locations")


def _write_locations(
    source: str,
    has_pcr: bool,
    grids: dict[tuple[str, str, str], np.ndarray],
    output: str,
) -> None:
    """Write the non-empty grid squares of one source."""
    frames = []
    for season in sorted(SEASONS):
        if (source, season, "total") not in grids:
            continue
        total = grids[source, season, "total"]
        (cells,) = np.nonzero(total)
        row, col = np.divmod(cells, len(LONGITUDE))
        frame = pd.DataFrame(
            {
                "season": season,
                "longitude": LONGITUDE[col].astype("float32"),
                "latitude": LATITUDE[row].astype("float32"),
                "total": total[cells],
            }
        )
        if has_pcr:
            frame["pcr"] = grids[source, season, "pcr"][cells]
        frames.append(frame)

    if not frames:
        return
    df = pd.concat(frames)
    df.to_parquet(f"{output}/{source}.parquet", index=False)
    logger.info(f"wrote {len(df)} rows to {output}/{source}.parquet")


def write_regions(output: str) -> None:
    """Write the region bounds, unless they're already there.

    Replacing a file in the public bucket needs more access than adding one.
    """
    regions = [{"key": key, "bounds": bounds} for key, bounds in REGIONS.items() if bounds]
    content = json.dumps(regions)

    fs, path = fsspec.core.url_to_fs(f"{output}/regions.json")
    if fs.exists(path) and fs.cat_file(path).decode() == content:
        return
    fs.makedirs(path.rsplit("/", 1)[0], exist_ok=True)
    fs.pipe_file(path, content.encode())


def main() -> None:
    """Program entrypoint."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--years", type=int, nargs="+", default=list(INPUTS), choices=INPUTS)
    parser.add_argument("--input", help="read all years from here, e.g. a local download")
    parser.add_argument("--output", default=SINK)
    args = parser.parse_args()

    for year in args.years:
        stage_year(year, args.input or INPUTS[year], args.output)
    write_regions(args.output)


if __name__ == "__main__":
    main()
