from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    tavily_api_key: str = ""
    tavily_api_base_url: str = "https://api.tavily.com"
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_local_location: str = ":memory:"
    nse_base_url: str = "https://www.nseindia.com"
    nse_mcp_cm_url: str = "https://mcp.nseindia.in/cmmkt/mcp"
    nse_mcp_bhavcopy_url: str = "https://mcp.nseindia.in/bhavcopy/cm/mcp"
    sms_enabled: bool = False
    sms_provider: str = "twilio"
    twilio_account_sid: str = ""
    twilio_auth_token: str = ""
    twilio_from_number: str = ""
    sms_to_number: str = ""
    trading_mode: str = "paper"

    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[2] / ".env",
        extra="ignore",
        env_ignore_empty=True,
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
