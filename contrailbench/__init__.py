"""
``contrailbench`` public API.

Copyright 2026-present Contrails.org

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

   http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from importlib import metadata

from contrailbench.data import (
    ADSBDataloader,
    ContrailWatchDataloader,
    GRUANDataloader,
    IAGOSDataloader,
    ImperialAttributionsDataloader,
)
from contrailbench.forecast import Forecast
from contrailbench.metrics import FlightDistance, HitRate

__version__ = metadata.version("contrailbench")
__license__ = "Apache-2.0"
__url__ = "https://bench.contrails.org"

__all__ = [
    "ADSBDataloader",
    "ContrailWatchDataloader",
    "FlightDistance",
    "Forecast",
    "GRUANDataloader",
    "HitRate",
    "IAGOSDataloader",
    "ImperialAttributionsDataloader",
]
