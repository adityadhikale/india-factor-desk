from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    alpaca_api_key: str = ""
    alpaca_secret_key: str = ""
    alpaca_data_feed: str = "iex"
    data_dir: Path = Path("data")
    iima_release: str | None = None
    fred_api_key: str = ""
    """FRED API key (free, https://fred.stlouisfed.org/docs/api/api_key.html). When set, FRED
    series come from the keyed API; when empty, from the public CSV endpoint."""

    # Multi-ticker price downloads (YFinanceProvider.fetch_many). Yahoo publishes no rate limit,
    # so the defaults are deliberately gentle (wiki/decision-parallel-throttled-price-downloads.md).
    price_chunk_size: int = Field(default=5, ge=1, le=50)  # tickers per chunk
    price_max_workers: int = Field(default=3, ge=1, le=8)  # chunks downloaded at once
    price_min_interval_seconds: float = Field(default=0.5, ge=0.0, le=30.0)  # between starts
    price_max_attempts: int = Field(default=3, ge=1, le=6)  # tries per ticker
    price_breaker_threshold: int = Field(default=3, ge=1, le=20)  # rate limits in a row

    free_host: bool = False
    """Run within a free host's memory (about 512 MB, e.g. Render's free plan): the India
    nowcast is not offered (its build needs more memory than that) and fewer reports are kept
    in memory. Set ``FREE_HOST=true``; see docs/hosting.md."""


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
