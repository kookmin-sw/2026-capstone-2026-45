from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


ProviderName = Literal["opendart", "public_stock_price"]
RequirementAxis = Literal["row", "column"]
CandidateType = Literal["point", "timeseries_field"]
MatchStatus = Literal[
    "resolved",
    "derived_from_label",
    "missing",
    "manual_required",
    "skipped",
]


class ReportSubject(BaseModel):
    stock_code: str | None = None
    corp_code: str | None = None
    fiscal_year: int | None = None
    fiscal_quarter: int | None = None
    reprt_code: str | None = None
    as_of_date: str


class TargetLabelRequirement(BaseModel):
    requirement_id: str
    target_block_id: str
    output_block_id: str
    page_id: int
    table_title: str = ""
    label: str
    axis: RequirementAxis
    row_labels: list[str] = Field(default_factory=list)
    column_labels: list[str] = Field(default_factory=list)


class MarketBar(BaseModel):
    date: str
    stock_code: str
    name: str | None = None
    open_price: int | None = None
    high_price: int | None = None
    low_price: int | None = None
    close_price: int | None = None
    volume: int | None = None
    trading_value: int | None = None
    listed_shares: int | None = None
    market_cap: int | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class FactCandidate(BaseModel):
    candidate_id: str
    provider: ProviderName
    candidate_type: CandidateType
    label: str
    aliases: list[str] = Field(default_factory=list)
    value: int | float | str | None = None
    display_value: str | None = None
    unit: str | None = None
    period_label: str | None = None
    field_key: str | None = None
    source: dict[str, Any] = Field(default_factory=dict)
    raw: dict[str, Any] = Field(default_factory=dict)
    series: list[MarketBar] = Field(default_factory=list)

    def labels_for_matching(self) -> list[str]:
        return [self.label, *self.aliases, self.field_key or ""]


class GenericCalculation(BaseModel):
    operation: Literal["rolling_average", "rolling_max", "rolling_min"]
    window: int
    window_unit: Literal["trading_days", "weeks"]
    base_label: str


class LabelMatch(BaseModel):
    requirement_id: str
    target_label: str
    status: MatchStatus
    candidate_id: str | None = None
    provider: ProviderName | None = None
    confidence: float = 0.0
    reason: str = ""
    value: int | float | str | None = None
    display_value: str | None = None
    unit: str | None = None
    source: str | None = None
    calculation: GenericCalculation | None = None


class ResolvedCell(BaseModel):
    target_label: str
    target_column: str | None = None
    value: str | None = None
    source: str | None = None
    status: MatchStatus
    confidence: float = 0.0
    reason: str = ""


class BlockFactSheet(BaseModel):
    target_block_id: str
    output_block_id: str
    resolved_cells: list[ResolvedCell] = Field(default_factory=list)


class ApiFactSheet(BaseModel):
    subject: ReportSubject
    requirements: list[TargetLabelRequirement] = Field(default_factory=list)
    candidates: list[FactCandidate] = Field(default_factory=list)
    matches: list[LabelMatch] = Field(default_factory=list)
    blocks: list[BlockFactSheet] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
