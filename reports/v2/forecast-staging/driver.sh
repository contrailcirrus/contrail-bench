#!/bin/bash
#
# Commands for every forecast pipeline. Everything is commented out: uncomment what you want to run.
#
# Every pipeline is resumable (files that exist are skipped) and takes --dry-run to say what it
# would do and where it would write, without doing it. Outputs go to
# gs://contrails-301217-contrail-bench/v2 unless --root says otherwise. Try a job on a day or two
# (--start, --end, --hours) before running a whole period, and run Dataflow jobs one at a time.

# The period (the default of every pipeline, and that of eval-staging)
START="2025-01-01 00:00"
END="2025-12-31 23:00"
PERIOD=(--start "$START" --end "$END")

# --- Forecast from a product (the API picks the run; no leads)
# Google serves its 2025 backfill: one run per valid hour, at a lead of 8 to 19 hours, recorded in
# each file. It runs locally (the API's rate limit is shared), so do a month at a time:
# pipenv run python -m pipelines.preprocess_google --region global --start "2025-01-01 00:00" --end "2025-01-31 23:00"
# --burst, --burst-interval and --max-threads set the request rate and the memory use.

# --- Forecasts with leads. Each valid hour is written at the forecast no shorter than 0, 12, 24 and
# 36 hours: its shortest lead (0 to 5 hours) plus each of --lead-offsets (default 0,12,24,36).
# contrails.org has no lead 0, so its first lead is 6 hours at 00, 06, 12 and 18Z.
# pipenv run python -m pipelines.preprocess_contrails_org --region global "${PERIOD[@]}"
# pipenv run python -m pipelines.preprocess_hres --region global "${PERIOD[@]}" --runner=dataflow
# pipenv run python -m pipelines.preprocess_metoffice --region global "${PERIOD[@]}" --runner=dataflow
# pipenv run python -m pipelines.preprocess_gfs --region global "${PERIOD[@]}" --runner=dataflow
# pipenv run python -m pipelines.preprocess_ifs50r1 --region global "${PERIOD[@]}" --runner=dataflow   # 00Z only

# --- ERA5 reanalysis
# pipenv run python -m pipelines.preprocess_era5 --region global "${PERIOD[@]}" --runner=dataflow
