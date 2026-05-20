from __future__ import annotations

import asyncio
import os
import re
from datetime import date
from typing import Any

from openai import AsyncOpenAI

from llm2doc.api_facts.candidates import market_bars_to_candidates, opendart_rows_to_candidates
from llm2doc.api_facts.fact_sheet import build_api_fact_context, build_fact_sheet
from llm2doc.api_facts.label_matcher import match_label_with_optional_llm, parse_generic_calculation
from llm2doc.api_facts.models import ApiFactSheet, FactCandidate, ReportSubject
from llm2doc.api_facts.providers.opendart import OpenDartProvider
from llm2doc.api_facts.providers.public_stock_price import PublicStockPriceProvider, parse_date
from llm2doc.api_facts.target_table import build_target_label_requirements
from llm2doc.artifact.ocr import OCRArtifact
from llm2doc.context.write import WriteContext


REGEX_STOCK_CODE = re.compile(r"(?<!\d)(\d{6})(?!\d)")
REGEX_QUARTER_EN_PREFIX = re.compile(r"(?:(20)?(?P<year>\d{2})\s*)?(?P<quarter>[1-4])\s*Q", re.IGNORECASE)
REGEX_QUARTER_EN_SUFFIX = re.compile(r"(?P<quarter>[1-4])\s*Q\s*(?P<year>\d{2,4})?", re.IGNORECASE)
REGEX_QUARTER_KO = re.compile(r"(?:(?P<year>20\d{2})\s*년\s*)?(?P<quarter>[1-4])\s*분기")
REGEX_YEAR = re.compile(r"(?<!\d)(20\d{2})(?!\d)")

QUARTER_REPORT_CODES = {
    1: "11013",
    2: "11012",
    3: "11014",
    4: "11011",
}


async def run_api_fact_pipeline(
    *,
    ctx: WriteContext | None,
    target_doc: OCRArtifact,
    query: str,
    client: AsyncOpenAI | None = None,
) -> tuple[ApiFactSheet, str]:
    subject = extract_report_subject(query)
    requirements = build_target_label_requirements(target_doc, query=query)
    warnings: list[str] = []
    candidates: list[FactCandidate] = []

    await _trace(
        ctx,
        "api_facts",
        "api_target_label_requirements_created",
        {
            "requirement_count": len(requirements),
            "subject": subject.model_dump(),
        },
    )

    if not requirements:
        warnings.append(
            "no_target_table_labels: API fact pipeline skipped because no target table labels were detected."
        )
    elif subject.stock_code is None:
        warnings.append("missing_stock_code: API facts skipped because no 6-digit stock code was found in the query.")
    else:
        fetched_candidates, fetched_warnings, updated_subject = await _fetch_api_candidates(subject, requirements)
        subject = updated_subject
        candidates.extend(fetched_candidates)
        warnings.extend(fetched_warnings)

    matches = []
    for requirement in requirements:
        match = await match_label_with_optional_llm(requirement, candidates, client=client)
        matches.append(match)

    fact_sheet = build_fact_sheet(
        subject=subject,
        requirements=requirements,
        candidates=candidates,
        matches=matches,
        warnings=warnings,
    )
    context = build_api_fact_context(fact_sheet)

    _write_trace_files(ctx, fact_sheet)
    await _trace(
        ctx,
        "api_facts",
        "api_fact_sheet_created",
        {
            "candidate_count": len(candidates),
            "match_count": len(matches),
            "resolved_count": sum(1 for match in matches if match.status in {"resolved", "derived_from_label"}),
            "warning_count": len(warnings),
        },
    )
    return fact_sheet, context


async def _fetch_api_candidates(
    subject: ReportSubject,
    requirements: list[Any],
) -> tuple[list[FactCandidate], list[str], ReportSubject]:
    candidates: list[FactCandidate] = []
    warnings: list[str] = []
    updated_subject = subject

    data_go_kr_key = os.environ.get("DATA_GO_KR_SERVICE_KEY")
    if data_go_kr_key:
        try:
            market_candidates = await asyncio.to_thread(_fetch_market_candidates, data_go_kr_key, subject, requirements)
            candidates.extend(market_candidates)
        except Exception as exc:
            warnings.append(f"public_stock_price_error: {type(exc).__name__}: {exc}")
    else:
        warnings.append("missing_api_key: DATA_GO_KR_SERVICE_KEY is not set.")

    opendart_key = os.environ.get("OPENDART_API_KEY")
    if opendart_key and subject.fiscal_year is not None and subject.reprt_code is not None:
        try:
            dart_candidates, corp_code = await asyncio.to_thread(_fetch_opendart_candidates, opendart_key, subject)
            if corp_code:
                updated_subject = subject.model_copy(update={"corp_code": corp_code})
            candidates.extend(dart_candidates)
        except Exception as exc:
            warnings.append(f"opendart_error: {type(exc).__name__}: {exc}")
    elif not opendart_key:
        warnings.append("missing_api_key: OPENDART_API_KEY is not set.")
    elif subject.fiscal_year is None or subject.reprt_code is None:
        warnings.append("missing_report_period: OpenDART fetch skipped because report period was not detected.")

    return candidates, warnings, updated_subject


def _fetch_market_candidates(
    service_key: str,
    subject: ReportSubject,
    requirements: list[Any],
) -> list[FactCandidate]:
    assert subject.stock_code is not None
    provider = PublicStockPriceProvider(service_key)
    max_calendar_days, stop_after_records = _market_scan_scope(requirements)
    bars = provider.scan_bars(
        stock_code=subject.stock_code,
        end_date=parse_date(subject.as_of_date),
        max_calendar_days=max_calendar_days,
        stop_after_records=stop_after_records,
    )
    return market_bars_to_candidates(bars)


def _fetch_opendart_candidates(api_key: str, subject: ReportSubject) -> tuple[list[FactCandidate], str | None]:
    assert subject.stock_code is not None
    assert subject.fiscal_year is not None
    assert subject.reprt_code is not None
    provider = OpenDartProvider(api_key)
    corp_code = provider.find_corp_code(subject.stock_code)
    if corp_code is None:
        return [], None
    rows, fs_div = provider.fetch_financial_statement_with_fallback(
        corp_code=corp_code,
        bsns_year=subject.fiscal_year,
        reprt_code=subject.reprt_code,
    )
    for row in rows:
        row.setdefault("_resolved_fs_div", fs_div)
    return opendart_rows_to_candidates(rows), corp_code


def _market_scan_scope(requirements: list[Any]) -> tuple[int, int | None]:
    max_days = 30
    stop_after_records: int | None = 5
    for requirement in requirements:
        label = getattr(requirement, "label", "")
        calc = parse_generic_calculation(label)
        if calc is None:
            continue
        if calc.window_unit == "weeks":
            max_days = max(max_days, calc.window * 7 + 21)
            stop_after_records = None
        else:
            max_days = max(max_days, calc.window + 45)
            stop_after_records = max(stop_after_records or 0, calc.window)
    return max_days, stop_after_records


def extract_report_subject(query: str) -> ReportSubject:
    stock_code_match = REGEX_STOCK_CODE.search(query or "")
    stock_code = stock_code_match.group(1) if stock_code_match else None
    fiscal_year, fiscal_quarter = _extract_period(query or "")
    reprt_code = QUARTER_REPORT_CODES.get(fiscal_quarter) if fiscal_quarter is not None else None
    return ReportSubject(
        stock_code=stock_code,
        fiscal_year=fiscal_year,
        fiscal_quarter=fiscal_quarter,
        reprt_code=reprt_code,
        as_of_date=date.today().isoformat(),
    )


def _extract_period(text: str) -> tuple[int | None, int | None]:
    ko_match = REGEX_QUARTER_KO.search(text)
    if ko_match is not None:
        quarter = int(ko_match.group("quarter"))
        year_text = ko_match.group("year")
        year = int(year_text) if year_text else _fallback_year(text)
        return year, quarter

    en_match = REGEX_QUARTER_EN_SUFFIX.search(text) or REGEX_QUARTER_EN_PREFIX.search(text)
    if en_match is not None:
        quarter = int(en_match.group("quarter"))
        year_text = en_match.group("year")
        year = _normalize_year(year_text) if year_text else _fallback_year(text)
        return year, quarter

    year = _fallback_year(text)
    if year is not None and re.search(r"\bFY\b|연간|사업보고서", text, re.IGNORECASE):
        return year, 4
    return year, None


def _fallback_year(text: str) -> int | None:
    match = REGEX_YEAR.search(text)
    return int(match.group(1)) if match else None


def _normalize_year(year_text: str | None) -> int | None:
    if not year_text:
        return None
    if len(year_text) == 2:
        return 2000 + int(year_text)
    return int(year_text)


def _write_trace_files(ctx: WriteContext | None, fact_sheet: ApiFactSheet) -> None:
    if ctx is None:
        return
    ctx.trace_file("output/api_target_label_requirements.json", [item.model_dump() for item in fact_sheet.requirements])
    ctx.trace_file("output/api_fact_candidates.json", [_compact_candidate(item) for item in fact_sheet.candidates])
    ctx.trace_file("output/api_label_matches.json", [item.model_dump() for item in fact_sheet.matches])
    ctx.trace_file("output/api_fact_sheet.json", fact_sheet.model_dump())


def _compact_candidate(candidate: FactCandidate) -> dict[str, Any]:
    data = candidate.model_dump(exclude={"raw", "series"})
    if candidate.series:
        data["series_record_count"] = len(candidate.series)
        data["series_first_date"] = candidate.series[0].date
        data["series_last_date"] = candidate.series[-1].date
    return data


async def _trace(ctx: WriteContext | None, component: str, event: str, payload: dict[str, Any]) -> None:
    if ctx is not None:
        await ctx.trace_event(component, event, payload)
