"""Solar Flare Forecasting Package."""

__version__ = "0.1.0"

from solarflare.data import SolarFlareDataset
from solarflare.model import FlareCNN

__all__ = ["SolarFlareDataset", "FlareCNN"]