"""Forecast dataloaders."""

import os
from collections.abc import Iterable
from typing import override

import gcsfs
import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import binary_dilation, binary_erosion

from contrailbench import io
from contrailbench.data import Dataloader
from contrailbench.types import DatetimeLike

from src.config import shard_id, LONGITUDE, LATITUDE


def lead_times(gcs_root: str, min_leads: list[int]) -> list[int]:
    """Get available lead times.

    Parameters
    ----------
    gcs_root : str
        Forecast GCS root
    min_leads : list[int]
        Minimum lead times (hours)

    Returns
    -------
    list[int]
        Actual lead times (hours)

    """
    fs = gcsfs.GCSFileSystem()
    available = fs.ls(gcs_root)
    leads = [int(os.path.splitext(os.path.basename(p))[0]) for p in available]
    try:
        leads = [
            min(lead for lead in leads if lead >= min_lead)
            for min_lead in min_leads
        ]
    except ValueError as e:
        msg = (
            f"Forecasts at {gcs_root} cannot satisfy lead time constraints. "
            f"Minimum lead times: {min_leads}."
        )
        raise ValueError(msg) from e

    return leads


def load_and_buffer(gcs_path: str) -> xr.Dataset:
    """Load forecast and apply buffers.

    Parameters
    ----------
    gcs_path : str
        Path to forecast shard in GCS.

    Returns
    -------
    xr.Dataset
        Forecast with buffers applied.

    """
    ds = io.load_dataset(gcs_path)

    # Contrails.org
    if gcs_path.startswith("gs://contrails-301217-api-preprocessor-prod/grids/default"):
        ds["pcr"] = ds["ef_per_m"] != 0
        ds = ds[["pcr"]]
        # Convert coordinates to float64.
        # Allow approximate matching to float32 coordinates
        # and fill missing values (near poles) with False
        ds = ds.reindex(
            longitude=LONGITUDE,
            latitude=LATITUDE,
            fill_value=False,
            method="nearest",
            tolerance=0.01
        )
        ds = ds.squeeze().reset_coords(drop=True)
        return _apply_horizontal_buffers(ds, range(-4, 11))

    # ERA5, UKMO, GFS
    if any(gcs_path.startswith(root) for root in [
        "gs://contrails-301217-contrail-bench/v2/forecasts/ecmwf-ifs-era5/global",
        "gs://contrails-301217-contrail-bench/v2/forecasts/metoffice-um/global",
    ]):
        np.testing.assert_array_equal(ds["longitude"], LONGITUDE, strict=True)
        np.testing.assert_array_equal(ds["latitude"], LATITUDE, strict=True)
        ds = ds.squeeze().reset_coords(drop=True)
        return _apply_rhi_buffers(ds, np.linspace(1.2, 0.5, 15))

    # Google
    if gcs_path.startswith("gs://contrails-301217-contrail-bench/v2/forecasts/google/global"):
        # Convert coordinates to float64.
        # Allow approximate matching to float32 coordinates.
        ds = ds.reindex(
            longitude=LONGITUDE,
            latitude=LATITUDE,
            method="nearest",
            tolerance=0.01
        )
        ds = ds.squeeze().reset_coords(drop=True)
        return _apply_probability_thresholds(ds, np.logspace(np.log10(0.25), np.log10(0.005), 15))

    raise ValueError(f"Forecast at {gcs_path} not from a supported source.")


class ForecastDataloader(Dataloader):
    """Dataloader for deterministic forecasts.
        
    Parameters
    ----------
    gcs_path : str
        GCS path of preprocessed forecasts.

    min_leads : list[int] | None
        List of minimum lead times

    """

    def __init__(self, gcs_path: str, min_leads: list[int] | None) -> None:
        self.gcs_path = gcs_path
        self.min_leads = min_leads

    @override
    def data(
        self,
        time: DatetimeLike,
        flight_level: int,
    ) -> xr.Dataset:

        t = pd.to_datetime(time)
        gcs_root = f"{self.gcs_path}/{shard_id(t, flight_level)}"

        if self.min_leads is None:
            gcs_path = f"{gcs_root}.nc"
            return load_and_buffer(gcs_path)

        leads = lead_times(gcs_root, self.min_leads)
        ds_list = []
        for lead in leads:
            gcs_path = f"{gcs_root}/{lead}.nc"
            ds = load_and_buffer(gcs_path)
            ds = ds.expand_dims(dim="min_lead", axis=-1)
            ds_list.append(ds)
        
        return xr.concat(ds_list, dim="min_lead").assign_coords(min_lead=self.min_leads)


class UKMOForecastDataloader(Dataloader):
    """Dataloader for UKMO forecasts.

    Includes special case to handle missing 36+h lead time at 2025-08-22 10Z.
        
    Parameters
    ----------
    gcs_path : str
        GCS path of preprocessed forecasts.

    min_leads : list[int]
        List of minimum lead times

    """

    def __init__(self, gcs_path: str, min_leads: list[int]) -> None:
        self.gcs_path = gcs_path
        self.min_leads = min_leads

    @override
    def data(
        self,
        time: DatetimeLike,
        flight_level: int,
    ) -> xr.Dataset:

        t = pd.to_datetime(time)
        gcs_root = f"{self.gcs_path}/{shard_id(t, flight_level)}"

        if t == pd.Timestamp("2025-08-22T10:00:00"):
            min_leads = self.min_leads[:-3]
        else:
            min_leads = self.min_leads
            
        leads = lead_times(gcs_root, min_leads)
        ds_list = []
        for lead in leads:
            gcs_path = f"{gcs_root}/{lead}.nc"
            ds = load_and_buffer(gcs_path)
            ds = ds.expand_dims(dim="min_lead", axis=-1)
            ds_list.append(ds)
        
        ds = xr.concat(ds_list, dim="min_lead").assign_coords(min_lead=min_leads)
        if min_leads == self.min_leads:
            return ds

        return ds.reindex(
            min_lead=self.min_leads,
            fill_value={
                "sac": np.nan,
                "rhi": np.nan,
                "pcr": 0
            }
        )


def _apply_horizontal_buffers(forecast: xr.Dataset, buffers: Iterable[int]) -> xr.Dataset:
    """Apply horizontal buffering to PCR forecast.

    This function mutates and returns the input Dataset.
    """
    pcr = forecast["pcr"]
    structure = np.array([[False, True, False], [True, True, True], [False, True, False]])

    pad = max(buffers)
    pad_left = pcr.values[-pad:, ...]
    pad_right = pcr.values[:pad, ...]
    padded = np.concat((pad_left, pcr.values, pad_right), axis=0)

    buffered = np.stack(
        [
            binary_dilation(padded, structure=structure, iterations=size) if size >= 1 else
            binary_erosion(padded, structure=structure, iterations=-size) if size <= -1 else padded
            for size in buffers
        ],
        axis=-1,
    )
    buffered = buffered[pad:-pad, ...]

    new_dims = (*pcr.dims, "buffer")
    new_coords = pcr.coords.assign(buffer=buffers)
    out = xr.DataArray(buffered, dims=new_dims, coords=new_coords)

    forecast["pcr"] = out
    return forecast


def _apply_rhi_buffers(forecast: xr.Dataset, min_rhi: Iterable[float]) -> xr.Dataset:
    """Apply RHi-based buffering to a deterministic forecast.

    This function mutates and returns the input Dataset.
    """
    threshold = xr.DataArray(min_rhi, coords={"min_rhi": min_rhi})
    forecast["pcr"] = (forecast["rhi"] >= threshold) & (forecast["sac"] == 1.0)
    return forecast


def _apply_probability_thresholds(forecast: xr.Dataset, min_ppcr: Iterable[float]) -> xr.Dataset:
    """Apply probabililty-based thresholding to a probabilistic forecast.

    This function mutates and returns the input Dataset.
    """
    threshold = xr.DataArray(min_ppcr, coords={"min_ppcr": min_ppcr})
    forecast["pcr"] = forecast["ppcr"] >= threshold
    return forecast
