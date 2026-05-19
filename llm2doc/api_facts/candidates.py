from __future__ import annotations

import re
from typing import Any, Iterable

from llm2doc.api_facts.models import FactCandidate, MarketBar


STOCK_FIELD_CATALOG: dict[str, dict[str, Any]] = {
    "close_price": {
        "source_field": "clpr",
        "label": "종가",
        "aliases": ["현재가", "주가", "기준가", "마감가", "close", "closing price"],
        "unit": "KRW",
    },
    "open_price": {
        "source_field": "mkp",
        "label": "시가",
        "aliases": ["장시작가", "open", "opening price"],
        "unit": "KRW",
    },
    "high_price": {
        "source_field": "hipr",
        "label": "고가",
        "aliases": ["최고가", "장중고가", "high"],
        "unit": "KRW",
    },
    "low_price": {
        "source_field": "lopr",
        "label": "저가",
        "aliases": ["최저가", "장중저가", "low"],
        "unit": "KRW",
    },
    "volume": {
        "source_field": "trqu",
        "label": "거래량",
        "aliases": ["거래 주식 수", "거래주식수", "volume", "trading volume"],
        "unit": "shares",
    },
    "trading_value": {
        "source_field": "trPrc",
        "label": "거래대금",
        "aliases": ["거래 금액", "대금", "trading value"],
        "unit": "KRW",
    },
    "listed_shares": {
        "source_field": "lstgStCnt",
        "label": "상장주식수",
        "aliases": ["상장 주식 수", "발행주식수", "listed shares"],
        "unit": "shares",
    },
    "market_cap": {
        "source_field": "mrktTotAmt",
        "label": "시가총액",
        "aliases": ["시총", "시장가치", "market cap", "market capitalization"],
        "unit": "KRW",
    },
}


def opendart_rows_to_candidates(rows: Iterable[dict[str, Any]]) -> list[FactCandidate]:
    candidates: list[FactCandidate] = []
    for row_index, row in enumerate(rows, start=1):
        label = str(row.get("account_nm") or "").strip()
        if not label:
            continue
        account_id = str(row.get("account_id") or "").strip()
        statement = str(row.get("sj_nm") or row.get("sj_div") or "").strip()
        aliases = _opendart_aliases(label, account_id)

        for amount_field, period_field in [
            ("thstrm_amount", "thstrm_nm"),
            ("thstrm_add_amount", "thstrm_nm"),
            ("frmtrm_amount", "frmtrm_nm"),
            ("bfefrmtrm_amount", "bfefrmtrm_nm"),
        ]:
            value = _parse_number(row.get(amount_field))
            if value is None:
                continue
            period_label = str(row.get(period_field) or amount_field).strip()
            candidates.append(
                FactCandidate(
                    candidate_id=f"opendart:{row_index}:{amount_field}",
                    provider="opendart",
                    candidate_type="point",
                    label=label,
                    aliases=aliases,
                    value=value,
                    display_value=_format_krw(value),
                    unit="KRW",
                    period_label=period_label,
                    field_key=account_id or None,
                    source={
                        "provider": "opendart",
                        "account_nm": label,
                        "account_id": account_id,
                        "statement": statement,
                        "amount_field": amount_field,
                    },
                    raw=row,
                )
            )
    return candidates


def market_bars_to_candidates(bars: list[MarketBar]) -> list[FactCandidate]:
    if not bars:
        return []
    latest = bars[0]
    candidates: list[FactCandidate] = []

    for field_key, meta in STOCK_FIELD_CATALOG.items():
        value = getattr(latest, field_key)
        if value is None:
            continue
        unit = str(meta["unit"])
        candidates.append(
            FactCandidate(
                candidate_id=f"public_stock_price:{latest.date}:{field_key}",
                provider="public_stock_price",
                candidate_type="point",
                label=str(meta["label"]),
                aliases=list(meta["aliases"]),
                value=value,
                display_value=format_value(value, unit),
                unit=unit,
                period_label=latest.date,
                field_key=field_key,
                source={
                    "provider": "public_stock_price",
                    "date": latest.date,
                    "source_field": meta["source_field"],
                    "stock_code": latest.stock_code,
                },
                raw=latest.raw,
            )
        )

    for field_key in ["close_price", "high_price", "low_price", "volume"]:
        meta = STOCK_FIELD_CATALOG[field_key]
        series = [bar for bar in bars if getattr(bar, field_key) is not None]
        if not series:
            continue
        candidates.append(
            FactCandidate(
                candidate_id=f"public_stock_price:series:{field_key}",
                provider="public_stock_price",
                candidate_type="timeseries_field",
                label=str(meta["label"]),
                aliases=list(meta["aliases"]),
                unit=str(meta["unit"]),
                field_key=field_key,
                source={
                    "provider": "public_stock_price",
                    "source_field": meta["source_field"],
                    "stock_code": latest.stock_code,
                    "record_count": len(series),
                },
                series=series,
            )
        )
    return candidates


def format_value(value: int | float | str | None, unit: str | None = None) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if unit == "KRW":
        return _format_krw(value)
    if unit == "shares":
        return _format_shares(value)
    if isinstance(value, float):
        return f"{value:,.2f}"
    return f"{value:,}"


def _opendart_aliases(label: str, account_id: str) -> list[str]:
    aliases = [label]
    compact = re.sub(r"\([^)]*\)", "", label).strip()
    if compact and compact != label:
        aliases.append(compact)
    for inner in re.findall(r"\(([^)]*)\)", label):
        inner = inner.strip()
        if inner:
            aliases.append(inner)
    if account_id:
        aliases.append(account_id)
    return list(dict.fromkeys(aliases))


def _parse_number(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text in {"-", "null", "None"}:
        return None
    negative = text.startswith("(") and text.endswith(")")
    text = text.strip("()").replace(",", "")
    try:
        parsed = int(float(text))
    except ValueError:
        return None
    return -parsed if negative else parsed


def _format_krw(value: int | float) -> str:
    amount = float(value)
    abs_amount = abs(amount)
    sign = "-" if amount < 0 else ""
    if abs_amount >= 1_0000_0000_0000:
        return f"{sign}{abs_amount / 1_0000_0000_0000:.1f}조원"
    if abs_amount >= 1_0000_0000:
        return f"{sign}{abs_amount / 1_0000_0000:.1f}억원"
    return f"{int(amount):,}원"


def _format_shares(value: int | float) -> str:
    amount = float(value)
    abs_amount = abs(amount)
    sign = "-" if amount < 0 else ""
    if abs_amount >= 1_0000_0000:
        return f"{sign}{abs_amount / 1_0000_0000:.1f}억주"
    if abs_amount >= 1_0000:
        return f"{sign}{abs_amount / 1_0000:.1f}만주"
    return f"{int(amount):,}주"
