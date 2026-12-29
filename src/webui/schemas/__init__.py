"""WebUI Schemas - Pydantic models for API requests and responses."""

# Statistics schemas
from .statistics import DashboardData, ModelStatistics, StatisticsSummary, TimeSeriesData

__all__ = [
    "StatisticsSummary",
    "ModelStatistics",
    "TimeSeriesData",
    "DashboardData",
]
