import ipaddress
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="TUTOR_", extra="ignore")
    llama_url: str = "http://127.0.0.1:8081/v1"
    model: str = "local-model"
    api_key: str = ""
    data_dir: Path = Path("data")
    frontend_dir: Path = Path("frontend/dist")
    embedding_model: Path | None = None
    stt_model: Path | None = None
    stt_device: str = "cpu"
    tts_ru: Path | None = None
    tts_en: Path | None = None
    silero_url: str | None = None
    langfuse_base_url: str = Field("https://cloud.langfuse.com", validation_alias="LANGFUSE_BASE_URL")
    langfuse_public_key: SecretStr = Field(SecretStr(""), validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: SecretStr = Field(SecretStr(""), validation_alias="LANGFUSE_SECRET_KEY")
    langfuse_environment: str | None = Field(None, validation_alias="LANGFUSE_TRACING_ENVIRONMENT")
    langfuse_capture_text: bool = False

    @field_validator("langfuse_base_url")
    @classmethod
    def langfuse_endpoint(cls, value: str) -> str:
        url = urlsplit(value)
        if (url.scheme not in ("http", "https") or not url.hostname
                or url.username or url.password or url.query or url.fragment):
            raise ValueError("provide the HTTP(S) Langfuse base URL without credentials")
        return value.rstrip("/")

    @field_validator("silero_url")
    @classmethod
    def silero_endpoint(cls, value: str | None) -> str | None:
        if not value:
            return None
        url = urlsplit(value)
        if (
            (url.scheme, url.hostname) != ("http", "127.0.0.1")
            or not url.port
            or url.username
            or url.password
            or url.query
            or url.fragment
            or url.path != "/synthesize"
        ):
            raise ValueError("use a loopback Silero endpoint ending in /synthesize")
        return value

    @field_validator("llama_url")
    @classmethod
    def local_endpoint(cls, value: str) -> str:
        url = urlsplit(value)
        hostname = url.hostname
        if url.scheme not in ("http", "https") or not hostname or url.username or url.password:
            raise ValueError("provide a local HTTP endpoint without embedded credentials")
        if url.query or url.fragment or not url.path.rstrip("/").endswith("/v1"):
            raise ValueError("LLM endpoint must end in /v1")
        if hostname != "localhost":
            address = ipaddress.ip_address(hostname)
            if not address.is_loopback:
                raise ValueError("use a loopback endpoint")
        return value.rstrip("/")
