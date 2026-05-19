from __future__ import annotations

import json
import os
import re
from difflib import SequenceMatcher
from typing import Any, Sequence

from openai import AsyncOpenAI

from llm2doc.api_facts.candidates import format_value
from llm2doc.api_facts.models import FactCandidate, GenericCalculation, LabelMatch, MarketBar, TargetLabelRequirement


MANUAL_ONLY_PATTERNS = [
    "목표주가",
    "투자의견",
    "투자등급",
    "rating",
    "targetprice",
]

ALIASES = {
    "영업익": "영업이익",
    "순익": "순이익",
    "당기순익": "당기순이익",
    "매출": "매출액",
    "시총": "시가총액",
    "현재가": "종가",
    "주가": "종가",
}

REGEX_ROLLING_AVERAGE = re.compile(r"(?P<window>\d+)\s*일\s*평균\s*(?P<base>.+)")
REGEX_WEEK_HIGH_LOW = re.compile(r"(?P<window>\d+)\s*주\s*(?P<kind>최고가?|최저가?|고가|저가)\s*(?P<base>.*)")


def match_label_to_candidates(
    requirement: TargetLabelRequirement,
    candidates: Sequence[FactCandidate],
) -> LabelMatch:
    label = requirement.label
    if is_manual_only_label(label):
        return LabelMatch(
            requirement_id=requirement.requirement_id,
            target_label=label,
            status="manual_required",
            confidence=1.0,
            reason="This label is analyst/manual-controlled and must not be filled from API data.",
        )

    calc = parse_generic_calculation(label)
    if calc is not None:
        derived = derive_from_label(requirement, calc, candidates)
        if derived is not None:
            return derived

    exact = _best_exact_match(label, candidates)
    if exact is not None:
        return _candidate_match(requirement, exact, 0.96, "normalized/exact label match")

    fuzzy, score = _best_fuzzy_match(label, candidates)
    if fuzzy is not None and score >= 0.74:
        return _candidate_match(requirement, fuzzy, score, "fuzzy label match")

    return LabelMatch(
        requirement_id=requirement.requirement_id,
        target_label=label,
        status="missing",
        confidence=0.0,
        reason="No API source candidate matched this target label.",
    )


async def match_label_with_optional_llm(
    requirement: TargetLabelRequirement,
    candidates: Sequence[FactCandidate],
    *,
    client: AsyncOpenAI | None = None,
) -> LabelMatch:
    local_match = match_label_to_candidates(requirement, candidates)
    if local_match.status != "missing":
        return local_match
    if client is None or os.environ.get("API_FACTS_LLM_MATCHER_ENABLED", "").strip().lower() not in {"1", "true", "yes"}:
        return local_match

    llm_match = await _llm_match_label(requirement, candidates, client=client)
    if llm_match is not None:
        return llm_match
    return local_match


def parse_generic_calculation(label: str) -> GenericCalculation | None:
    avg_match = REGEX_ROLLING_AVERAGE.search(label)
    if avg_match is not None:
        return GenericCalculation(
            operation="rolling_average",
            window=int(avg_match.group("window")),
            window_unit="trading_days",
            base_label=avg_match.group("base").strip() or "거래량",
        )

    high_low_match = REGEX_WEEK_HIGH_LOW.search(label)
    if high_low_match is not None:
        kind = high_low_match.group("kind")
        operation = "rolling_min" if "저" in kind else "rolling_max"
        base = high_low_match.group("base").strip()
        if not base:
            base = "저가" if operation == "rolling_min" else "고가"
        return GenericCalculation(
            operation=operation,
            window=int(high_low_match.group("window")),
            window_unit="weeks",
            base_label=base,
        )

    return None


def derive_from_label(
    requirement: TargetLabelRequirement,
    calculation: GenericCalculation,
    candidates: Sequence[FactCandidate],
) -> LabelMatch | None:
    base_requirement = requirement.model_copy(update={"label": calculation.base_label})
    series_candidates = [candidate for candidate in candidates if candidate.candidate_type == "timeseries_field"]
    base_candidate = _best_exact_match(calculation.base_label, series_candidates)
    if base_candidate is None:
        base_candidate, score = _best_fuzzy_match(calculation.base_label, series_candidates)
        if base_candidate is None or score < 0.68:
            return None

    values = _series_values(base_candidate)
    if calculation.window_unit == "trading_days":
        required_count = calculation.window
    else:
        required_count = calculation.window * 5

    if len(values) < required_count:
        return LabelMatch(
            requirement_id=requirement.requirement_id,
            target_label=requirement.label,
            status="missing",
            candidate_id=base_candidate.candidate_id,
            provider=base_candidate.provider,
            confidence=0.2,
            reason=f"Only {len(values)} source records available; {required_count} required.",
            calculation=calculation,
        )

    window_values = values[:required_count]
    if calculation.operation == "rolling_average":
        value: int | float = sum(window_values) / len(window_values)
    elif calculation.operation == "rolling_max":
        value = max(window_values)
    else:
        value = min(window_values)

    return LabelMatch(
        requirement_id=requirement.requirement_id,
        target_label=requirement.label,
        status="derived_from_label",
        candidate_id=base_candidate.candidate_id,
        provider=base_candidate.provider,
        confidence=0.9,
        reason=f"Derived from label pattern using {base_candidate.label} time series.",
        value=round(value, 2) if isinstance(value, float) else value,
        display_value=format_value(value, base_candidate.unit),
        unit=base_candidate.unit,
        source=f"{base_candidate.source.get('provider')} {base_candidate.source.get('source_field')} {required_count} records",
        calculation=calculation,
    )


def is_manual_only_label(label: str) -> bool:
    normalized = normalize_label(label)
    return any(pattern in normalized for pattern in MANUAL_ONLY_PATTERNS)


def normalize_label(label: str) -> str:
    text = (label or "").strip().lower()
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = re.sub(r"[^0-9a-zA-Z가-힣]+", "", text)
    return ALIASES.get(text, text)


def _best_exact_match(label: str, candidates: Sequence[FactCandidate]) -> FactCandidate | None:
    label_key = normalize_label(label)
    for candidate in candidates:
        for candidate_label in candidate.labels_for_matching():
            if label_key and label_key == normalize_label(candidate_label):
                return candidate
    return None


def _best_fuzzy_match(label: str, candidates: Sequence[FactCandidate]) -> tuple[FactCandidate | None, float]:
    label_key = normalize_label(label)
    best_candidate: FactCandidate | None = None
    best_score = 0.0
    for candidate in candidates:
        for candidate_label in candidate.labels_for_matching():
            candidate_key = normalize_label(candidate_label)
            if not label_key or not candidate_key:
                continue
            if label_key in candidate_key or candidate_key in label_key:
                score = min(len(label_key), len(candidate_key)) / max(len(label_key), len(candidate_key))
            else:
                score = SequenceMatcher(None, label_key, candidate_key).ratio()
            if score > best_score:
                best_score = score
                best_candidate = candidate
    return best_candidate, best_score


def _candidate_match(
    requirement: TargetLabelRequirement,
    candidate: FactCandidate,
    confidence: float,
    reason: str,
) -> LabelMatch:
    return LabelMatch(
        requirement_id=requirement.requirement_id,
        target_label=requirement.label,
        status="resolved",
        candidate_id=candidate.candidate_id,
        provider=candidate.provider,
        confidence=round(float(confidence), 4),
        reason=reason,
        value=candidate.value,
        display_value=candidate.display_value or format_value(candidate.value, candidate.unit),
        unit=candidate.unit,
        source=_candidate_source_text(candidate),
    )


def _candidate_source_text(candidate: FactCandidate) -> str:
    if candidate.provider == "opendart":
        return f"OpenDART account_nm={candidate.source.get('account_nm')}, field={candidate.source.get('amount_field')}"
    if candidate.provider == "public_stock_price":
        return f"공공데이터포털 {candidate.source.get('source_field')} date={candidate.source.get('date')}"
    return candidate.provider


def _series_values(candidate: FactCandidate) -> list[int | float]:
    values: list[int | float] = []
    if not candidate.field_key:
        return values
    for bar in candidate.series:
        value = getattr(bar, candidate.field_key, None)
        if isinstance(value, (int, float)):
            values.append(value)
    return values


async def _llm_match_label(
    requirement: TargetLabelRequirement,
    candidates: Sequence[FactCandidate],
    *,
    client: AsyncOpenAI,
) -> LabelMatch | None:
    candidate_payload = [
        {
            "candidate_id": candidate.candidate_id,
            "label": candidate.label,
            "aliases": candidate.aliases[:8],
            "provider": candidate.provider,
            "period_label": candidate.period_label,
            "source": candidate.source,
        }
        for candidate in candidates[:80]
    ]
    prompt = {
        "task": "Choose the single source candidate whose label means the same thing as the target table label. Do not invent values.",
        "target_label": requirement.label,
        "table_title": requirement.table_title,
        "row_labels": requirement.row_labels,
        "column_labels": requirement.column_labels,
        "allowed_candidates": candidate_payload,
        "output_schema": {"candidate_id": "string|null", "confidence": "number 0-1", "reason": "string"},
    }
    response = await client.responses.create(
        model=os.environ["OPENAI_MODEL"],
        input=[
            {
                "role": "user",
                "content": [{"type": "input_text", "text": json.dumps(prompt, ensure_ascii=False)}],
            }
        ],
    )
    text = getattr(response, "output_text", "") or ""
    try:
        parsed: dict[str, Any] = json.loads(text)
    except json.JSONDecodeError:
        return None
    candidate_id = parsed.get("candidate_id")
    if not isinstance(candidate_id, str):
        return None
    candidate_by_id = {candidate.candidate_id: candidate for candidate in candidates}
    candidate = candidate_by_id.get(candidate_id)
    if candidate is None:
        return None
    confidence = parsed.get("confidence", 0.0)
    if not isinstance(confidence, (int, float)):
        confidence = 0.0
    reason = parsed.get("reason")
    return _candidate_match(requirement, candidate, float(confidence), str(reason or "LLM label match"))
