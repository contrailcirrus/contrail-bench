# Contrail Bench v2

This directory holds code for generating results presented in the [v2 ContrailBench report](https://bench.contrails.org/reports/v2/v2.html).

Code for data preprocessing and benchmarking is organized in a series of [Apache Beam](https://beam.apache.org/) pipelines run using [Google Cloud Dataflow](https://cloud.google.com/products/dataflow). The pipelines are not designed to be runnable without modification (for example, they read from and write to private cloud buckets) but are provided for transparency. Key outputs from pipelines are provided alongside the ContrailBench release as [public evaluation datasets](https://bench.contrails.org/datasets.html). See [Data Preprocessing](#data-preprocessing) for details.

Postprocessing scripts for producing results displayed in the v2 report is provided in [analysis/dash-staging](analysis/dash-staging). These scripts are backed entirely by public data. See [Instructions for Reproducing Results](#instructions-for-reproducing-results) for details on running these scripts.

## Instructions for reproducing results

### Environment setup

Dependencies for code supporting the v2 report are managed using [pipenv](https://pipenv.pypa.io/en/latest/). With pipenv installed, run
```
pipenv install
```
from the [analysis](analysis) directory to install dependencies.

### Running

Evaluation datasets and benchmarking output used by postprocessing scripts are available in a public Google Cloud Storage bucket at [gs://contrailbench-public-data/v2](https://console.cloud.google.com/storage/browser/contrailbench-public-data/v2).

To reproduce results displayed in the [v2 report](https://bench.contrails.org/reports/v2/v2.html), run
```
pipenv run python -m dash-staging.benchmarks
pipenv run python -m dash-staging.iagos_pcr_rate
```
from the [analysis](analysis) directory. Both scripts perform uncertainty analysis on preprocessed data using a large number of bootstrap iterations (10,000 resamplings). Runtime can be reduced by increasing the number of workers (see `NUM_WORKERS` in both scripts) or by reducing the number of bootstrap iterations (possibly at the cost of unconverged confidence intervals).


To reproduce results displayed in the [evaluation datasets dashboard](), run
```
pipenv run python -m dash-staging.evaluation_datasets
```

In all cases, lines that write output to Google Cloud Storage must be updated to avoid permissions errors.

## Data preprocessing

With a small number of exceptions (noted below), data preprocessing pipelines are designed to be run using [Google Cloud Dataflow](https://cloud.googe.com/produces/dataflow). Commands for building and deploying a Docker image for use in Dataflow are included in Makefiles in each subdirectory.

### Pipelines for forecast preprocessing

Forecasts used in the v2 report are [available through public APIs](https://bench.contrails.org/forecasts.html). Forecast preprocessing pipelines are in the [forecast-staging](forecast-staging) subdirectory. This subdirectory includes some pipelines (not listed here) for preprocessing forecasts that ultimately were not included in the v2 report.
It also includes a script for preprocessing Contrails.org forecasts (`preprocess_contrails.org.py`) that ultimately was not used in favor of reading archived [api-preprocessor](https://github.com/contrailcirrus/api-preprocessor) output directly.

| File | Purpose | Uses Dataflow |
| -- | --- | --- |
| preprocess_era5.py | Preprocess ERA5 reanalysis | ✅ |
| preprocess_google.py | Preprocess Google forecasts | ⛔ |
| preprocess_metoffice.py | Preprocess UKMO forecasts | ✅ |

### Pipelines for observation preprocessing

Observation preprocessing pipelines are in the [eval-staging](eval-staging) subdirectory. Final outputs from observation preprocessing pipelines are provided as [public evaluation datasets](https://bench.contrails.org/datasets.html).

| File | Purpose | Uses Dataflow | Public Dataset |
| --- | --- | --- | --- |
| preprocess_adsb | Generate ADSB evaluation dataset | ✅ | [gs://contrailbench-public-data/v2/evaluation-datasets/adsb](https://console.cloud.google.com/storage/browser/contrailbench-public-data/v2/evaluation-datasets/adsb) |
| preprocess_contrailwatch | Generate ContrailWatch evaluation dataset | ✅ | [gs://contrailbench-public-data/v2/evaluation-datasets/contrailwatch](https://console.cloud.google.com/storage/browser/contrailbench-public-data/v2/evaluation-datasets/contrailwatch) |
| preprocess_gruan | Generate GRUAN evaluation dataset | ✅ | [gs://contrailbench-public-data/v2/evaluation-datasets/gruan](https://console.cloud.google.com/storage/browser/contrailbench-public-data/v2/evaluation-datasets/contrailwatch) |
| preprocess_iagos | Generate IAGOS evaluation dataset | ✅ | [gs://contrailbench-public-data/v2/evaluation-datasets/iagos](https://console.cloud.google.com/storage/browser/contrailbench-public-data/v2/evaluation-datasets/iagos) |
| preprocess_imperial | Generate Imperial evaluation dataset | ✅ | [gs://contrailbench-public-data/v2/evaluation-datasets/iagos](https://console.cloud.google.com/storage/browser/contrailbench-public-data/v2/evaluation-datasets/iagos) |

The ContrailWatch preprocessing pipelines reads staged outputs from the ContrailWatch API. The staging scripts for raw ContrailWatch API outputs is in the [obs-ingest](obs-ingest) subdirectory.

## Benchmarking

Benchmarking pipelines are in the [analysis](analysis) subdirectory and rely on a [small python package](https://v2.contrail-bench.pages.dev/notebooks/contrailbench) included in the ContrailBench repository. Final outputs from benchmarking pipelines are public and can be used to [reproduce ContrailBench results](#instructions-for-reproducing-results).

| File | Purpose | Uses Dataflow | Public Dataset |
| --- | --- | --- | --- |
| contrails_org.py | Benchmark Contrails.org forecasts | ✅ | [gs://contrailbench-public-data/v2/analysis/contrails-org](https://console.cloud.google.com/storage/browser/contrailbench-public-data/v2/analysis/contrails-org)
| era5.py | Benchmark ERA5 reanalysis | ✅ | [gs://contrailbench-public-data/v2/analysis/era5](https://console.cloud.google.com/storage/browser/contrailbench-public-data/v2/analysis/era5)
| google.py | Benchmark Google forecasts | ✅ | [gs://contrailbench-public-data/v2/analysis/google](https://console.cloud.google.com/storage/browser/contrailbench-public-data/v2/analysis/google)
| ukmo.py | Benchmark UKMO forecasts | ✅ | [gs://contrailbench-public-data/v2/analysis/ukmo](https://console.cloud.google.com/storage/browser/contrailbench-public-data/v2/analysis/ukmo)
