from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = Field(min_length=1)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    bkt_initial_mastery: float = Field(default=0.2, ge=0, le=1)
    bkt_learn: float = Field(default=0.05, ge=0, le=1)
    bkt_guess: float = Field(default=0.2, ge=0, lt=1)
    bkt_slip: float = Field(default=0.1, ge=0, lt=1)
    ability_initial_score: float = Field(default=0.5, ge=0, le=1)
    ability_ema_alpha: float = Field(default=0.2, gt=0, le=1)
    confidence_prior_weight: float = Field(default=3.0, gt=0)
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_cache_dir: Path = Path("data/indexes/model_cache")
    retrieval_index_path: Path = Path("data/indexes/resources.npz")
    retrieval_cache_enabled: bool = True
    redis_url: SecretStr = SecretStr("redis://127.0.0.1:6379/0")
    retrieval_cache_ttl_seconds: int = Field(default=300, ge=1)
    retrieval_cache_timeout_seconds: float = Field(default=0.2, gt=0, le=5)
    retrieval_cache_retry_seconds: int = Field(default=30, ge=1)
    rrf_k: int = Field(default=60, ge=1)
    model_provider: Literal["deepseek", "openai", "bailian", "n5k"] = "deepseek"
    deepseek_api_key: SecretStr | None = None
    deepseek_model: str = Field(default="deepseek-flash", min_length=1)
    deepseek_reasoning_effort: Literal["none", "low", "high", "max"] = "none"
    openai_api_key: SecretStr | None = None
    openai_model: str = Field(default="gpt-4o-mini", min_length=1)
    dashscope_api_key: SecretStr | None = None
    bailian_base_url: str | None = None
    bailian_model: str = Field(default="deepseek-v4.1-flash", min_length=1)
    bailian_reasoning_effort: Literal["none", "low", "high", "max"] = "none"
    n5k_base_url: str | None = None
    n5k_token: SecretStr | None = None
    n5k_model: str = Field(default="qwen38-27b", min_length=1)
    n5k_timeout_seconds: float = Field(default=90, gt=0, le=180)
    n5k_output_format: Literal["prompt_json", "json_schema"] = "prompt_json"
    n5k_api_mode: Literal["chat", "qwen_completions"] = "chat"
    n5k_grammar_output_tokens: int = Field(default=4096, ge=512, le=8192)
    n5k_temperature: float = Field(default=0, ge=0, le=2)
    n5k_top_p: float | None = Field(default=None, gt=0, le=1)
    n5k_presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    n5k_grammar_temperature: float | None = Field(default=None, ge=0, le=2)
    n5k_grammar_top_p: float | None = Field(default=None, gt=0, le=1)
    n5k_grammar_presence_penalty: float | None = Field(default=None, ge=-2, le=2)
    workflow_max_regenerations: int = Field(default=2, ge=0, le=5)
    workflow_min_draft_words: int = Field(default=20, ge=1)
    architecture_version: Literal["v038"] = "v038"
    deployment_scope: Literal["noncommercial_research", "commercial"] = "noncommercial_research"
    grammar_specialist_bundle: Path | None = None
    leaf_research_preview_enabled: bool = False
    practice_preview_enabled: bool = False
    teaching_mode: Literal["case_rag", "evidence_guided"] = "case_rag"
    generation_tokenizer_path: Path | None = None
    model_concurrency: int = Field(default=12, ge=1, le=64)
    case_minimum_score: float = Field(default=0.5, ge=0, le=1)
    admin_api_key: SecretStr | None = None
    job_lease_seconds: int = Field(default=180, ge=30)
    job_max_attempts: int = Field(default=3, ge=1, le=5)
    tutor_auth_required: bool = True
    background_worker_enabled: bool = True
    job_worker_concurrency: int = Field(default=4, ge=1, le=32)

    @field_validator("n5k_base_url", mode="before")
    @classmethod
    def lab_endpoint(cls, value):
        if value is None or not str(value).strip():
            return None
        url = urlsplit(str(value).strip())
        if (
            url.scheme not in {"http", "https"}
            or not url.hostname
            or url.username
            or url.password
            or url.query
            or url.fragment
            or "{" in url.netloc
            or "}" in url.netloc
        ):
            raise ValueError("N5K_BASE_URL must be the lab's HTTP(S) API base URL")
        path = url.path.rstrip("/").removesuffix("/chat/completions")
        return f"{url.scheme}://{url.netloc}{path}"

    @field_validator("bailian_base_url", mode="before")
    @classmethod
    def official_bailian_endpoint(cls, value):
        if value is None or not str(value).strip():
            return None
        url = urlsplit(str(value).strip())
        host = url.hostname or ""
        path = url.path.rstrip("/")
        if path.endswith("/responses"):
            path = path.removesuffix("/responses")
        official_host = host.endswith(".maas.aliyuncs.com") or host in {
            "dashscope.aliyuncs.com",
            "dashscope-intl.aliyuncs.com",
        }
        if (
            url.scheme != "https"
            or not official_host
            or url.port not in {None, 443}
            or url.username
            or url.password
            or url.query
            or url.fragment
            or path != "/compatible-mode/v1"
            or "{" in host
            or "}" in host
        ):
            raise ValueError(
                "BAILIAN_BASE_URL must be an official Alibaba HTTPS Responses base URL"
            )
        return f"https://{url.netloc}{path}"

    @model_validator(mode="after")
    def valid_bkt(self) -> "Settings":
        if self.bkt_guess + self.bkt_slip >= 1:
            raise ValueError("bkt_guess + bkt_slip must be less than 1")
        return self

    @model_validator(mode="after")
    def valid_lab_wire_format(self) -> "Settings":
        if self.n5k_api_mode == "qwen_completions" and self.n5k_output_format != "prompt_json":
            raise ValueError("Qwen completions requires N5K_OUTPUT_FORMAT=prompt_json")
        return self
