"""FRED economic-data acquisition."""

from .client import FredClient
from .models import FredObservation

__all__ = ["FredClient", "FredObservation"]
