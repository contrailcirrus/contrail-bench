"""Compute IAGOS PCR rate."""

from typing import override

import pandas as pd
import xarray as xr

from contrailbench import Forecast
from contrailbench.data import Dataloader
from contrailbench.metrics import Metric
from contrailbench.types import DatetimeLike

from src.beam import get_pipeline_options
from src.config import TIMES, FLIGHT_LEVELS, REGIONS, GCP_IAGOS_PCR_RATE_SINK

class IAGOSFlightDistanceDataloader(Dataloader):
    """Flight distance dataloader for public IAGOS evaluation dataset."""

    @override
    def data(
        self,
        time: DatetimeLike,
        flight_level: int,
    ) -> xr.Dataset:

        ts = int(pd.to_datetime(time).timestamp())
        df = pd.read_parquet(f"{self.root(time)}/{ts}_{flight_level}.pq")

        lon = xr.DataArray(df["longitude"], dims="cell")
        lat = xr.DataArray(df["latitude"], dims="cell")
        pcr_dist = xr.DataArray(df["pcr_distance"], dims="cell")
        dist = xr.DataArray(df["total_distance"], dims="cell")

        return xr.Dataset(data_vars={
            "longitude": lon,
            "latitude": lat,
            "iagos_pcr_distance": pcr_dist,
            "iagos_distance": dist,
        })

    @staticmethod
    def root(time: DatetimeLike) -> str:
        """Return GCS root of evaluation dataset.

        Parameters
        ----------
        time : DatetimeLike
            Requested time.

        Returns
        -------
        str
            GCS root.

        """
        year = pd.to_datetime(time).year
        if year == 2024:
            return "gs://contrailbench-public-data/v1/iagos"
        if year == 2025:
            return "gs://contrails-301217-contrail-bench/v2/evaluation-datasets/iagos"
        raise ValueError(f"IAGOS evaluation data not available for {year}.")


class Dummy(Dataloader):
    """Dummy forecast dataloader that returns empty datasets."""

    @override
    def data(
        self,
        time: DatetimeLike,
        flight_level: int
    ) -> xr.Dataset:
        return xr.Dataset(coords={"longitude": [], "latitude": []})


class IAGOSPCRRate(Metric):
    """IAGOS PCR rate metric."""

    @override
    def statistics(self, forecast: xr.Dataset, data: xr.Dataset) -> xr.Dataset:
        """Compute statistics for IAGOS PCR rate.

        Parameters
        ----------
        forecast : xr.Dataset
            Unused by this metric.

        data : xr.Dataset
            Gridded IAGOS flight distance dataset. Must include ``"longitude"``, ``"latitude"``,
            ``"iagos_distance"`` and ``"iagos_pcr_distance"`` as one-dimensional variables with
            dimension ``"cell"``, representing IAGOS flight distance within each grid cell
            (total and in IAGOS PCRs).

        Returns
        -------
        xr.Dataset
            Total flight distance (overall, ``"total_dist"``, and in IAGOS PCRs, ``""pcr_dist"``),
            summed over latitude and longitude.
        """
        return xr.Dataset({
            "total_dist": data["iagos_distance"].sum("cell"),
            "pcr_dist": data["iagos_pcr_distance"].sum("cell"),
        })


def main() -> None:
    """Program entrypoint."""

    forecast = Forecast(
        dataloader=Dummy(),
        times=TIMES,
        flight_levels=FLIGHT_LEVELS,
        regions=REGIONS
    )

    forecast.evaluate_beam(
        outputs=GCP_IAGOS_PCR_RATE_SINK,
        intermediates="gs://contrails-301217-tmp-10-day-ttl/contrail-bench/v2/iagos-pcr-rate",
        options=get_pipeline_options(runner="dataflow", id="iagos-pcr-rate"),
        iagos_pcr_rate=IAGOSPCRRate(dataloader=IAGOSFlightDistanceDataloader())
    )


if __name__ == "__main__":
    main()
