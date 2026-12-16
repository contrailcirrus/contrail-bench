"""Convenience types."""

from datetime import datetime
from typing import TypeAlias

import numpy as np
import pandas as pd

#: Datetime-like types (coerceable to :class:`pd.Timestamp <pandas.Timestamp>`)
DatetimeLike: TypeAlias = datetime | pd.Timestamp | np.datetime64 | str  # noqa
