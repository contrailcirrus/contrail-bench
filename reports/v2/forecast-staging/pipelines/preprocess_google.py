"""Preprocess Google contrail forecasts.

Google's API takes a valid time and returns the persistent contrail formation probability on a
global grid for every flight level. Each shard holds ``ppcr``, that probability scaled to 0 to 1,
cropped to the region, in ``{epoch}_{flight_level}.nc``.

The API serves one forecast per valid time and has no way to ask for another. For 2025 it returns
Google's backfill: the latest run initialised at least 8 hours before the valid time, so a lead of
8 to 19 hours (runs at 00 and 12Z until about 11 June, every 6 hours after that). Each shard
records its run, so the lead can be derived. This is not the 0, 12, 24 and 36 hour set of the other
sources. Outside 2025 the API returns older reprocessed data whose reference time is when it was
retrieved, months after the valid time. A response that is not from a plausible run is an error,
so that data cannot be staged by mistake.

This runs locally rather than on Beam, because the API's rate limit applies across the whole job:
requests go out in bursts, with the requests of a burst running concurrently.
"""

import concurrent.futures
import datetime
import functools
import itertools
import time
from collections.abc import Sequence

import numpy as np
import pandas as pd
import xarray as xr

from src import api, cli, config, forecast_runs, shard_job
from src.grid import Extent

# Pipeline parameters

#: Output directory name under ``forecasts/``
SOURCE = "google"

#: Secret Manager secret holding the API key
API_KEY_SECRET = "google-contrails-api-key"

#: API address
URL = "https://contrails.googleapis.com/v2/grids"

#: Requests per burst, and the least time between the starts of two bursts
BURST = 24
BURST_INTERVAL_S = 60.0

#: Most requests in flight at once (each holds about 0.3 GB while it is processed)
MAX_THREADS = 16

#: Lossless compression of ``ppcr``. Shards are uploaded from a local machine and a probability
#: field of mostly small values shrinks about fourfold (4.2 MB to 0.9 to 1.2 MB), which is what
#: sets the run time. The values read back identically.
COMPRESSION = {"zlib": True, "complevel": 1}

#: The lead, in hours, of a backfilled forecast is within these bounds (inclusive)
MIN_LEAD_HOURS = 8
MAX_LEAD_HOURS = 19


def fetch(valid_time: datetime.datetime) -> bytes:
    """The raw API response for one valid time (all flight levels)."""
    params = {"time": valid_time.isoformat(), "data": "persistent_formation_probability"}
    headers = {"x-goog-api-key": api.get_secret(API_KEY_SECRET)}
    return api.get(URL, params, headers)


def forecast_init(ds: xr.Dataset, valid_time: datetime.datetime) -> datetime.datetime:
    """The initialisation of the forecast in a response, after checking that it is a plausible one.

    Raises
    ------
    ValueError
        If the response is not for ``valid_time``, holds more than one forecast, or its forecast
        is not initialised at 00, 06, 12 or 18Z a whole number of hours, :data:`MIN_LEAD_HOURS` to
        :data:`MAX_LEAD_HOURS`, before ``valid_time``. The last is what the API's older
        reprocessed data (initialised after the valid time) fails.
    """
    served = np.unique(ds["time"].values)
    if served.size != 1 or served[0] != np.datetime64(valid_time, "ns"):
        msg = f"response is for {served}, not {valid_time}"
        raise ValueError(msg)
    found = np.unique(ds["forecast_reference_time"].values)
    if found.size != 1:
        msg = f"response holds {found.size} forecast reference times, expected one"
        raise ValueError(msg)
    init = pd.Timestamp(found[0]).to_pydatetime()
    lead_s = (valid_time - init).total_seconds()
    aligned = (init.hour % forecast_runs.CYCLE_HOURS, init.minute, init.second) == (0, 0, 0)
    if not aligned or lead_s % 3600 or not MIN_LEAD_HOURS <= lead_s / 3600 <= MAX_LEAD_HOURS:
        msg = (
            f"forecast reference time {init} is not a 00/06/12/18Z initialisation "
            f"{MIN_LEAD_HOURS} to {MAX_LEAD_HOURS} h before {valid_time}"
        )
        raise ValueError(msg)
    return init


def to_shards(
    contents: bytes,
    valid_time: datetime.datetime,
    extent: Extent,
    flight_levels: Sequence[int],
) -> dict[int, xr.Dataset]:
    """Per-flight-level ``ppcr`` (probability, 0 to 1) shards from one API response.

    Each shard records the forecast's initialisation (see :func:`forecast_runs.record_init`) and
    keeps the response's ``inference_pipeline_version`` attribute.

    Raises
    ------
    ValueError
        If the response is not a plausible forecast for ``valid_time`` (see :func:`forecast_init`).
    """
    ds = api.load_netcdf(contents)
    init = forecast_init(ds, valid_time)
    ds = api.crop(ds, extent).drop_vars("forecast_reference_time")
    ppcr = ds["persistent_formation_probability"] / 100.0
    ppcr.attrs = {"long_name": "Persistent contrail region probability", "units": "1"}
    ds = ds.assign(ppcr=ppcr)
    shards = {
        fl: forecast_runs.record_init(ds.sel(flight_level=[fl])[["ppcr"]], init, valid_time)
        for fl in flight_levels
    }
    for shard in shards.values():
        shard["ppcr"].encoding = dict(COMPRESSION)
    return shards


def preprocess_google(
    valid_time: datetime.datetime, flight_levels: Sequence[int], *, extent: Extent
) -> dict[int, xr.Dataset]:
    """One shard per flight level for one valid time (one request)."""
    return to_shards(fetch(valid_time), valid_time, extent, flight_levels)


def run_bursts(
    job: shard_job.ShardJob,
    produce: shard_job.Producer,
    times: Sequence[datetime.datetime],
    options: object = None,
    *,
    force: bool = False,
    burst: int = BURST,
    interval_s: float = BURST_INTERVAL_S,
    max_threads: int = MAX_THREADS,
) -> tuple[int, int]:
    """Write ``times`` in rate-limited bursts, skipping the ones already done unless ``force``.

    A burst is ``burst`` requests, and bursts start at least ``interval_s`` apart. At most
    ``max_threads`` of a burst's requests are in flight at once. A time that fails is skipped (and
    retried by the next run) if the job says so, otherwise the job fails. ``options`` is unused; it
    is there so this can stand in for :func:`shard_job.run`.

    Returns
    -------
    tuple[int, int]
        ``(already_done, run_now)``
    """
    todo = list(times) if force else shard_job.pending(job, times)

    def write(stamp: datetime.datetime) -> None:
        with shard_job.skipping_failures(job, stamp):
            shard_job.write_shards(job, stamp, produce(stamp, job.flight_levels))

    last_start: float | None = None
    for batch in itertools.batched(todo, burst, strict=False):
        if last_start is not None:
            time.sleep(max(0.0, last_start + interval_s - time.monotonic()))
        last_start = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(len(batch), max_threads)
        ) as pool:
            list(pool.map(write, batch))
    return len(times) - len(todo), len(todo)


def main() -> None:
    """Program entrypoint."""
    parser = cli.shard_parser(__doc__, runner=False)
    parser.add_argument(
        "--burst", type=int, default=BURST, help=f"requests per burst (default: {BURST})"
    )
    parser.add_argument(
        "--burst-interval",
        type=float,
        default=BURST_INTERVAL_S,
        help=f"least seconds between the starts of two bursts (default: {BURST_INTERVAL_S:.0f})",
    )
    parser.add_argument(
        "--max-threads",
        type=int,
        default=MAX_THREADS,
        help=f"most requests in flight at once (default: {MAX_THREADS})",
    )
    args = parser.parse_args()
    if min(args.burst, args.max_threads) < 1 or args.burst_interval < 0:
        parser.error("--burst and --max-threads must be at least 1, --burst-interval not negative")

    produce = functools.partial(preprocess_google, extent=config.REGIONS[args.region])
    job = cli.shard_job_for(args, SOURCE)
    run_job = functools.partial(
        run_bursts,
        burst=args.burst,
        interval_s=args.burst_interval,
        max_threads=args.max_threads,
    )
    cli.run(args, job, produce, "google", run_job=run_job)


if __name__ == "__main__":
    main()
