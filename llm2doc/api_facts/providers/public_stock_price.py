from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Any

import requests

from llm2doc.api_facts.models import MarketBar


class PublicStockPriceProvider:
    STOCK_URL = "https://apis.data.go.kr/1160100/service/GetStockSecuritiesInfoService/getStockPriceInfo"
    INDEX_URL = "https://apis.data.go.kr/1160100/service/GetMarketIndexInfoService/getStockMarketIndex"

    def __init__(self, service_key: str, *, timeout: float = 15.0):
        self.service_key = service_key
        self.timeout = timeout

    def fetch_bar(self, *, stock_code: str, base_date: date) -> MarketBar | None:
        payload = self._request_json(
            self.STOCK_URL,
            {
                "serviceKey": self.service_key,
                "resultType": "json",
                "numOfRows": "1000",
                "pageNo": "1",
                "likeSrtnCd": stock_code,
                "basDt": base_date.strftime("%Y%m%d"),
            },
        )
        item = _first_item(payload)
        if item is None:
            return None
        return item_to_market_bar(item)

    def fetch_index_bar(self, *, index_name: str, base_date: date) -> MarketBar | None:
        payload = self._request_json(
            self.INDEX_URL,
            {
                "serviceKey": self.service_key,
                "resultType": "json",
                "numOfRows": "1000",
                "pageNo": "1",
                "idxNm": index_name,
                "basDt": base_date.strftime("%Y%m%d"),
            },
        )
        item = _first_item(payload)
        if item is None:
            return None
        return item_to_market_bar(item)

    def scan_bars(
        self,
        *,
        stock_code: str,
        end_date: date,
        max_calendar_days: int = 120,
        stop_after_records: int | None = None,
    ) -> list[MarketBar]:
        begin_date = end_date - timedelta(days=max_calendar_days - 1)
        payload = self._request_json(
            self.STOCK_URL,
            {
                "serviceKey": self.service_key,
                "resultType": "json",
                "numOfRows": str(max_calendar_days),
                "pageNo": "1",
                "likeSrtnCd": stock_code,
                "beginBasDt": begin_date.strftime("%Y%m%d"),
                "endBasDt": end_date.strftime("%Y%m%d"),
            },
        )
        items = _get_items(payload)
        bars = [item_to_market_bar(item) for item in items]
        # Sort descending by date (latest first)
        bars.sort(key=lambda x: x.date, reverse=True)

        if stop_after_records is not None:
            return bars[:stop_after_records]
        return bars

    def scan_index_bars(
        self,
        *,
        index_name: str,
        end_date: date,
        max_calendar_days: int = 120,
        stop_after_records: int | None = None,
    ) -> list[MarketBar]:
        begin_date = end_date - timedelta(days=max_calendar_days - 1)
        payload = self._request_json(
            self.INDEX_URL,
            {
                "serviceKey": self.service_key,
                "resultType": "json",
                "numOfRows": str(max_calendar_days),
                "pageNo": "1",
                "idxNm": index_name,
                "beginBasDt": begin_date.strftime("%Y%m%d"),
                "endBasDt": end_date.strftime("%Y%m%d"),
            },
        )
        items = _get_items(payload)
        bars = [item_to_market_bar(item) for item in items]
        # Sort descending by date (latest first)
        bars.sort(key=lambda x: x.date, reverse=True)

        if stop_after_records is not None:
            return bars[:stop_after_records]
        return bars

    def _request_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        response = requests.get(url, params=params, timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        return payload if isinstance(payload, dict) else {}


def item_to_market_bar(item: dict[str, Any]) -> MarketBar:
    name = str(item.get("itmsNm") or item.get("idxNm") or "") or None
    return MarketBar(
        date=str(item.get("basDt") or ""),
        stock_code=str(item.get("srtnCd") or ""),
        name=name,
        open_price=_parse_int(item.get("mkp") or item.get("clpr")),  # Index might only have clpr
        high_price=_parse_int(item.get("hipr")),
        low_price=_parse_int(item.get("lopr")),
        close_price=_parse_int(item.get("clpr")),
        volume=_parse_int(item.get("trqu")),
        trading_value=_parse_int(item.get("trPrc")),
        listed_shares=_parse_int(item.get("lstgStCnt")),
        market_cap=_parse_int(item.get("mrktTotAmt")),
        raw=item,
    )


def parse_date(value: str | None) -> date:
    if value:
        normalized = value.strip().replace("-", "")
        if len(normalized) == 8 and normalized.isdigit():
            return datetime.strptime(normalized, "%Y%m%d").date()
    return date.today()


def _first_item(payload: dict[str, Any]) -> dict[str, Any] | None:
    items = _get_items(payload)
    return items[0] if items else None


def _get_items(payload: dict[str, Any]) -> list[dict[str, Any]]:
    body = payload.get("response", {}).get("body", {}) if isinstance(payload.get("response"), dict) else {}
    items_container = body.get("items", {}) if isinstance(body, dict) else {}
    item = items_container.get("item") if isinstance(items_container, dict) else None
    if isinstance(item, list):
        return [i for i in item if isinstance(i, dict)]
    if isinstance(item, dict):
        return [item]
    return []


def _parse_int(value: Any) -> int | None:
    if value is None:
        return None
    text = str(value).strip().replace(",", "")
    if not text or text in {"-", "null", "None"}:
        return None
    try:
        return int(float(text))
    except ValueError:
        return None
