"""Benchmark UKMO forecasts."""

from contrailbench import Forecast
from contrailbench.data import (
    ADSBDataloader,
    ContrailWatchDataloader,
    GRUANDataloader,
    IAGOSDataloader,
    ImperialAttributionsDataloader,
)
from contrailbench.metrics import FlightDistance, HitRate

from src.beam import get_pipeline_options
from src.dataloaders import UKMOForecastDataloader
from src.config import TIMES, FLIGHT_LEVELS, REGIONS, GCP_UKMO_SINK

def main() -> None:
    """Program entrypoint."""

    forecast = Forecast(
        dataloader=UKMOForecastDataloader(
            gcs_path="gs://contrails-301217-contrail-bench/v2/forecasts/metoffice-um/global",
            min_leads=[0, 12, 24, 36]
        ),
        times=TIMES,
        flight_levels=FLIGHT_LEVELS,
        regions=REGIONS
    )

    forecast.evaluate_beam(
        outputs=GCP_UKMO_SINK,
        intermediates="gs://contrails-301217-tmp-10-day-ttl/contrail-bench/v2/ukmo",
        options=get_pipeline_options(runner="dataflow", id="ukmo"),
        flight_distance=FlightDistance(dataloader=ADSBDataloader()),
        gruan_hit_rate=HitRate(dataloader=GRUANDataloader()),
        iagos_hit_rate=HitRate(dataloader=IAGOSDataloader()),
        contrailwatch_hit_rate=HitRate(dataloader=ContrailWatchDataloader()),
        imperial_hit_rate=HitRate(dataloader=ImperialAttributionsDataloader()),
    )


if __name__ == "__main__":
    main()
