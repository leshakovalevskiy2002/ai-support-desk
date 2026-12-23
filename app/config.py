from typing import Annotated, Literal

from pydantic import AnyHttpUrl, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    llm_api_key: Annotated[SecretStr, Field(min_length=1)]
    base_url: Annotated[AnyHttpUrl, Field(default="https://api.proxyapi.ru/v1")]
    model: Annotated[str, Field(min_length=1, default="openai/gpt-4.1")]
    temperature: Annotated[float, Field(default=0.2, ge=0.0, le=1.0)]
    max_output_tokens: Annotated[int, Field(default=80, gt=0)]
    chat_input_tokens: Annotated[int, Field(default=6000, gt=0)]
    request_timeout_seconds: Annotated[float, Field(default=30.0, gt=0.0)]
    stream_timeout_seconds: Annotated[float, Field(default=60.0, gt=0.0)]
    max_retries: Annotated[int, Field(default=2, ge=0, le=5)]
    app_env: Annotated[
        Literal["development", "test", "production"], Field(default="development")
    ]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_ignore_empty=True,
    )

    @field_validator("llm_api_key")
    @classmethod
    def check_not_blank(cls, value: SecretStr):
        if not value.get_secret_value().strip():
            raise ValueError("LLM_API_KEY cannot be empty.")
        return value
