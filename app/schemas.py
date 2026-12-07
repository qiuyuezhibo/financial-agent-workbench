"""Configuration shared by the API, the research engine, and the batch CLI."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ForecastModel = Literal["mean", "ewma", "random_forest", "xgboost"]
Strategy = Literal["none", "fixed", "min_variance", "forecast_rules", "llm_only", "forecast_agent"]
AgentRole = Literal["forecasting", "portfolio", "hedging"]
Backend = Literal["rules", "ollama", "api"]

FORECAST_MODELS = {
    "mean": "Historical mean",
    "ewma": "EWMA",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
}
STRATEGIES = {
    "none": "No hedge",
    "fixed": "Fixed ratio",
    "min_variance": "Rolling minimum variance",
    "forecast_rules": "Forecast + rules",
    "llm_only": "LLM without forecast",
    "forecast_agent": "Forecast-informed agent",
}


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Split(Config):
    train_start: date = date(2005, 1, 1)
    train_end: date = date(2015, 12, 31)
    validation_start: date = date(2016, 1, 1)
    validation_end: date = date(2018, 12, 31)
    test_start: date = date(2019, 1, 1)
    test_end: date = date(2025, 12, 31)

    @model_validator(mode="after")
    def ordered(self):
        if not (self.train_start < self.train_end < self.validation_start < self.validation_end
                < self.test_start < self.test_end):
            raise ValueError("Training, validation and test periods must be in order and disjoint.")
        return self


class Costs(Config):
    hedge_trade_bps: float = Field(default=5.0, ge=0, le=1000)
    long_trade_bps: float = Field(default=0.0, ge=0, le=1000)
    borrow_bps: float = Field(default=30.0, ge=0, le=10000)
    financing_bps: float = Field(default=0.0, ge=-10000, le=10000)
    additional_dividend_bps: float = Field(default=0.0, ge=0, le=10000)
    collateral_fraction: float = Field(default=1.0, ge=0, le=2)
    max_gross_exposure: float = Field(default=2.0, ge=1, le=2)
    risk_free_bps: float = Field(default=0.0, ge=-10000, le=10000)

    @property
    def short_carry_bps(self):
        return self.borrow_bps + self.financing_bps * self.collateral_fraction + self.additional_dividend_bps


class Scope(Config):
    dataset: str = Field(pattern=r"^[a-z0-9-]{1,80}$")
    benchmark: str | None = Field(default=None, max_length=30)
    symbols: list[str] = Field(default_factory=list, max_length=64)
    split: Split | None = None
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    costs: Costs = Field(default_factory=Costs)
    grid_step: Literal[0.05, 0.1, 0.2, 0.25] = 0.1


class Snapshot(Scope):
    as_of: date | None = None
    chart_start: date | None = None
    focus: str | None = Field(default=None, max_length=30)
    forecast_model: ForecastModel = "ewma"
    current_ratio: float = Field(default=0, ge=0, le=1)


class Review(Snapshot):
    agent: AgentRole = "hedging"
    backend: Backend = "rules"
    question: str = Field(default="", max_length=1200)
    mask: bool = False
    cache_only: bool = False


class Apply(Snapshot):
    ratio: float | None = Field(default=None, ge=0, le=1)
    proposal: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")

    @model_validator(mode="after")
    def source(self):
        if (self.ratio is None) == (self.proposal is None):
            raise ValueError("Supply either a manual ratio or a proposal ID.")
        return self


class Experiment(Scope):
    start: date | None = None
    end: date | None = None
    forecast_models: list[ForecastModel] = Field(default_factory=lambda: list(FORECAST_MODELS), min_length=1, max_length=4)
    policy_model: ForecastModel = "random_forest"
    strategies: list[Strategy] = Field(default_factory=lambda: list(STRATEGIES), min_length=1, max_length=6)
    agent: AgentRole = "hedging"
    backend: Backend = "rules"
    mask: bool = True
    cache_only: bool = False
    fixed_ratio: float = Field(default=0.5, ge=0, le=1)

    @model_validator(mode="after")
    def experiment_design(self):
        if self.start and self.end and self.start > self.end:
            raise ValueError("The evaluation start must precede its end.")
        if len(set(self.strategies)) != len(self.strategies) or len(set(self.forecast_models)) != len(self.forecast_models):
            raise ValueError("Select each hedge strategy and forecasting model once.")
        if {"forecast_rules", "forecast_agent"}.intersection(self.strategies) and self.policy_model not in self.forecast_models:
            raise ValueError("Include the policy forecast model in the selected forecast models.")
        if "fixed" in self.strategies and self.fixed_ratio > self.costs.max_gross_exposure - 1 + 1e-9:
            raise ValueError("The fixed ratio exceeds the configured gross exposure limit.")
        return self
