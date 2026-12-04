"""Shared constants."""

import datetime

import numpy as np
import pandas as pd

#: Target times
TIMES = pd.date_range(
    "2025-01-01 00:00",
    "2025-12-31 23:00",
    freq="1h",
).to_pydatetime().tolist()

#: Target flight levels
FLIGHT_LEVELS = list(range(270, 450, 10))

#: Target longitudes
LONGITUDE = np.linspace(-180.0, 179.75, 1440)  # 0.25 degrees

#: Target latitudes
LATITUDE = np.linspace(-90.0, 90.0, 721)  # 0.25 degrees

#: Benchmarking regions
#: Based on https://doi.org/10.5194/acp-24-725-2024
REGIONS = {
    "global": None,
    "usa": (-126, -66, 23, 50),
    "europe": (-12, 20, 35, 60),
    "north_atlantic": (-70, -5, 40, 63),
}

#: Sink for Contrails.org analysis
GCP_CONTRAILS_ORG_SINK = "gs://contrails-301217-contrail-bench/v2/analysis/contrails-org"

#: Sink for ERA5 analysis
GCP_ERA5_SINK = "gs://contrails-301217-contrail-bench/v2/analysis/era5"

#: Sink for UKMO analysis
GCP_UKMO_SINK = "gs://contrails-301217-contrail-bench/v2/analysis/ukmo"

#: Sink for GFS analysis
GCP_GFS_SINK = "gs://contrails-301217-contrail-bench/v2/analysis/gfs"

#: Sink for Google analysis
GCP_GOOGLE_SINK = "gs://contrails-301217-contrail-bench/v2/analysis/google"

#: Sink for IAGOS PCR rate calculation
GCP_IAGOS_PCR_RATE_SINK = "gs://contrails-301217-contrail-bench/v2/analysis/iagos-pcr-rate"

def shard_id(time: datetime.datetime, flight_level: int) -> str:
    """Compute name of data shard. Assumes timezone-naive datetimes are UTC."""
    if time.tzinfo is None:
        time = time.replace(tzinfo=datetime.UTC)
    return f"{int(time.timestamp())}_{flight_level}"
