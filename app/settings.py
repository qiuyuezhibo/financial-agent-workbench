"""Local settings and reproducibility metadata."""

import hashlib
import json
import os
import platform
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import ClassVar

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
TITLE = "Financial AI Agent Workbench for Forecasting and Risk Management"
VERSION = "1.0.0"
SESSIONS_PER_YEAR = 252
HOLD_SESSIONS = 5
BETA_SESSIONS = 60
BASE_MODEL = "qwen2.5:0.5b-base-q4_K_M"
BASE_DIGEST = "24c564a74dea9d1925af145aaf8c5947b74de74a8c53c5125214351b97c7e05a"


class WorkbenchError(ValueError):
    """An actionable experiment or data error."""


@dataclass(frozen=True)
class Settings:
    home: Path = ROOT
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: ClassVar[str] = BASE_MODEL
    ollama_digest: ClassVar[str] = BASE_DIGEST
    api_base: str = ""
    api_model: str = ""
    api_key: str = field(default="", repr=False)
    llm_timeout: float = 35.0
    enable_yahoo: bool = False

    @classmethod
    def load(cls):
        config = dotenv_values(ROOT / ".env", interpolate=False)

        def get(key, default=""):
            return os.environ.get("WORKBENCH_" + key, config.get("WORKBENCH_" + key) or default)

        return cls(
            home=(ROOT / Path(get("HOME", "."))).resolve(),
            ollama_url=get("OLLAMA_URL", cls.ollama_url).rstrip("/"),
            api_base=get("API_BASE").rstrip("/"),
            api_model=get("API_MODEL"),
            api_key=get("API_KEY"),
            llm_timeout=max(1.0, min(300.0, float(get("LLM_TIMEOUT", "35")))),
            enable_yahoo=get("ENABLE_YAHOO", "false").lower() in {"1", "true", "yes"},
        )

    @property
    def api_configured(self):
        return bool(self.api_base and self.api_model and self.api_key)


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def fingerprint(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def software_manifest():
    packages = (
        "numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl",
        "xgboost", "yfinance", "fastapi", "pydantic", "httpx", "plotly",
    )
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    sources = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((ROOT / "app").glob("*.py"))
    }
    return {
        "workbench": VERSION, "python": platform.python_version(),
        "platform": platform.platform(), "packages": versions, "source_sha256": fingerprint(sources),
    }
