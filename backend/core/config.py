"""Application configuration with environment variable overrides."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Centralized settings for GridSense AI backend and frontend clients."""

    model_config = SettingsConfigDict(
        env_prefix="GRIDSENSE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "GridSense AI Energy Intelligence Platform"
    app_version: str = "2.0.0"
    environment: str = "production"
    log_level: str = "INFO"

    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    models_dir: Path = PROJECT_ROOT / "models"
    exports_dir: Path = PROJECT_ROOT / "data" / "exports"
    bills_dir: Path = PROJECT_ROOT / "data" / "bills_private"
    static_dir: Path = PROJECT_ROOT / "frontend" / "static"
    sample_csv_path: Path = PROJECT_ROOT / "data" / "sample_energy_data.csv"

    database_url: Optional[str] = None
    cache_ttl_seconds: int = 300
    max_worker_threads: int = 4

    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"

    default_electricity_rate_usd: float = 0.14
    default_demand_charge_usd_per_kw: float = 14.50
    default_carbon_factor_kg_per_kwh: float = 0.417

    auth_enabled: bool = True
    auth_secret_key: Optional[str] = None
    auth_token_expire_minutes: int = 480

    # AI Electricity Bill Scanner & Security settings (env-configurable, never hardcoded)
    bill_max_file_mb: int = 10
    bill_max_pdf_pages: int = 8
    bill_retention_days: int = 365
    bill_encryption_key: Optional[str] = None
    llm_api_key: Optional[str] = None
    llm_api_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"
    llm_timeout_seconds: int = 20

    @property
    def resolved_database_url(self) -> str:
        """Return configured database URL (normalizing Postgres schemes) or default SQLite URI."""
        if self.database_url:
            url = self.database_url.strip()
            if url.startswith("postgres://"):
                return "postgresql+psycopg://" + url[len("postgres://") :]
            if url.startswith("postgresql://") and "+psycopg" not in url:
                return "postgresql+psycopg://" + url[len("postgresql://") :]
            return url
        db_path = (self.data_dir / "gridsense.db").resolve()
        return f"sqlite:///{db_path.as_posix()}"

    def ensure_directories(self) -> None:
        """Create required runtime directories if missing."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.exports_dir.mkdir(parents=True, exist_ok=True)
        self.bills_dir.mkdir(parents=True, exist_ok=True)
        self.static_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
