"""Benchmark Google forecasts."""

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
from src.dataloaders import ForecastDataloader
from src.config import TIMES, FLIGHT_LEVELS, REGIONS, GCP_GOOGLE_SINK


def main() -> None:
    """Program entrypoint."""
    forecast = Forecast(
        dataloader=ForecastDataloader(
            gcs_path="gs://contrails-301217-contrail-bench/v2/forecasts/google/global",
            min_leads=None
        ),
        times=TIMES,
        flight_levels=FLIGHT_LEVELS,
        regions=REGIONS
    )

    forecast.evaluate_beam(
        outputs=GCP_GOOGLE_SINK,
        intermediates="gs://contrails-301217-tmp-10-day-ttl/contrail-bench/v2/google",
        options=get_pipeline_options(runner="dataflow", id="google"),
        flight_distance=FlightDistance(dataloader=ADSBDataloader()),
        gruan_hit_rate=HitRate(dataloader=GRUANDataloader()),
        iagos_hit_rate=HitRate(dataloader=IAGOSDataloader()),
        contrailwatch_hit_rate=HitRate(dataloader=ContrailWatchDataloader()),
        imperial_hit_rate=HitRate(dataloader=ImperialAttributionsDataloader()),
    )


if __name__ == "__main__":
    main()
