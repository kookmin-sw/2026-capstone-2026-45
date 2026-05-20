import logging
import json
import zipfile
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import requests


logger = logging.Logger(__name__)


def resolve_industry_code(code: str):
    try:
        int_code = int(code[:2])

        if int_code == 1:
            return "농업"
        elif int_code == 2:
            return "임업"
        elif int_code == 3:
            return "어업"
        elif 5 <= int_code <= 8:
            return "광업"
        elif 10 <= int_code <= 34:
            return "제조업"
        elif 41 <= int_code <= 42:
            return "건설업"
        elif 45 <= int_code <= 47:
            return "도소매업"
        elif 49 <= int_code <= 52:
            return "운수업"
        elif int_code == 55:
            return "숙박업"
        elif int_code == 56:
            return "음식점업"
        elif 58 <= int_code <= 63:
            return "정보통신업"
        elif int_code == 64:
            return "금융업"
        elif int_code == 65:
            return "보험업"
        else:
            return "기타"
    except Exception:
        logger.error("Failed to convert industry code", exc_info=True)
        return "기타"


class OpenDartProvider:
    CORP_CODE_URL = "https://opendart.fss.or.kr/api/corpCode.xml"
    FINANCIAL_STATEMENT_URL = "https://opendart.fss.or.kr/api/fnlttSinglAcntAll.json"
    COMPANY_INFO_URL = "https://opendart.fss.or.kr/api/company.json"
    FOREIGN_SHARE_URL = "https://opendart.fss.or.kr/api/foreignShareStatus.json"
    SHAREHOLDER_URL = "https://opendart.fss.or.kr/api/shareholderStatus.json"
    DIVIDEND_URL = "https://opendart.fss.or.kr/api/alotvSttus.json"

    def __init__(self, api_key: str, *, cache_dir: str | Path = ".cache/api_facts/opendart", timeout: float = 15.0):
        self.api_key = api_key
        self.cache_dir = Path(cache_dir)
        self.timeout = timeout

    def find_corp_code(self, stock_code: str) -> str | None:
        stock_code = stock_code.strip()
        if not stock_code:
            return None
        mapping = self._load_or_fetch_corp_codes()
        item = mapping.get(stock_code)
        if not isinstance(item, dict):
            return None
        corp_code = item.get("corp_code")
        return str(corp_code) if corp_code else None

    def fetch_company_info(self, corp_code: str) -> dict[str, Any]:
        return self._request_json(
            self.COMPANY_INFO_URL,
            {
                "crtfc_key": self.api_key,
                "corp_code": corp_code,
            },
        )

    def fetch_foreign_share_status(self, corp_code: str, bsns_year: int, reprt_code: str) -> list[dict[str, Any]]:
        payload = self._request_json(
            self.FOREIGN_SHARE_URL,
            {
                "crtfc_key": self.api_key,
                "corp_code": corp_code,
                "bsns_year": str(bsns_year),
                "reprt_code": reprt_code,
            },
        )
        rows = payload.get("list")
        if isinstance(rows, list) and rows:
            return [row for row in rows if isinstance(row, dict)]
        return []

    def fetch_shareholder_status(self, corp_code: str, bsns_year: int, reprt_code: str) -> list[dict[str, Any]]:
        payload = self._request_json(
            self.SHAREHOLDER_URL,
            {
                "crtfc_key": self.api_key,
                "corp_code": corp_code,
                "bsns_year": str(bsns_year),
                "reprt_code": reprt_code,
            },
        )
        rows = payload.get("list")
        if isinstance(rows, list) and rows:
            return [row for row in rows if isinstance(row, dict)]
        return []

    def fetch_dividend_status(self, corp_code: str, bsns_year: int, reprt_code: str) -> list[dict[str, Any]]:
        payload = self._request_json(
            self.DIVIDEND_URL,
            {
                "crtfc_key": self.api_key,
                "corp_code": corp_code,
                "bsns_year": str(bsns_year),
                "reprt_code": reprt_code,
            },
        )
        rows = payload.get("list")
        if isinstance(rows, list) and rows:
            return [row for row in rows if isinstance(row, dict)]
        return []

    def fetch_financial_statement(
        self,
        *,
        corp_code: str,
        bsns_year: int,
        reprt_code: str,
        fs_div: str = "CFS",
    ) -> list[dict[str, Any]]:
        payload = self._request_json(
            self.FINANCIAL_STATEMENT_URL,
            {
                "crtfc_key": self.api_key,
                "corp_code": corp_code,
                "bsns_year": str(bsns_year),
                "reprt_code": reprt_code,
                "fs_div": fs_div,
            },
        )
        rows = payload.get("list")
        if isinstance(rows, list) and rows:
            return [row for row in rows if isinstance(row, dict)]
        return []

    def fetch_financial_statement_with_fallback(
        self,
        *,
        corp_code: str,
        bsns_year: int,
        reprt_code: str,
    ) -> tuple[list[dict[str, Any]], str]:
        rows = self.fetch_financial_statement(
            corp_code=corp_code,
            bsns_year=bsns_year,
            reprt_code=reprt_code,
            fs_div="CFS",
        )
        if rows:
            return rows, "CFS"
        rows = self.fetch_financial_statement(
            corp_code=corp_code,
            bsns_year=bsns_year,
            reprt_code=reprt_code,
            fs_div="OFS",
        )
        return rows, "OFS" if rows else "CFS"

    def _load_or_fetch_corp_codes(self) -> dict[str, dict[str, str]]:
        cache_path = self.cache_dir / "corp_codes_by_stock_code.json"
        if cache_path.exists():
            try:
                loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    return loaded
            except Exception:
                pass

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        response = requests.get(self.CORP_CODE_URL, params={"crtfc_key": self.api_key}, timeout=self.timeout)
        response.raise_for_status()

        zip_path = self.cache_dir / "corpCode.zip"
        zip_path.write_bytes(response.content)
        mapping = self._parse_corp_code_zip(zip_path)
        cache_path.write_text(json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8")
        return mapping

    def _parse_corp_code_zip(self, zip_path: Path) -> dict[str, dict[str, str]]:
        with zipfile.ZipFile(zip_path) as archive:
            xml_names = [name for name in archive.namelist() if name.lower().endswith(".xml")]
            if not xml_names:
                return {}
            xml_bytes = archive.read(xml_names[0])

        root = ElementTree.fromstring(xml_bytes)
        mapping: dict[str, dict[str, str]] = {}
        for item in root.findall("list"):
            corp_code = _xml_text(item, "corp_code")
            corp_name = _xml_text(item, "corp_name")
            stock_code = _xml_text(item, "stock_code")
            modify_date = _xml_text(item, "modify_date")
            if stock_code:
                mapping[stock_code] = {
                    "corp_code": corp_code,
                    "corp_name": corp_name,
                    "stock_code": stock_code,
                    "modify_date": modify_date,
                }
        return mapping

    def _request_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        response = requests.get(url, params=params, timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        return payload if isinstance(payload, dict) else {}


def _xml_text(item: ElementTree.Element, tag: str) -> str:
    child = item.find(tag)
    if child is None or child.text is None:
        return ""
    return child.text.strip()
