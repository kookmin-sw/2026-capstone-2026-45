import os
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

from llm2doc.api_facts.providers.opendart import OpenDartProvider, resolve_industry_code
from llm2doc.api_facts.providers.public_stock_price import PublicStockPriceProvider
from llm2doc.document.template1 import (
    CompanyProfile,
    FinancialStatementSummary,
    InvestmentRating,
    MarketStatistics,
    ReportHeader,
    StockPerformance,
    Template1Data,
    ValuationMetrics,
)


class Template1Collector:
    def __init__(
        self,
        *,
        opendart_api_key: str | None = None,
        public_data_service_key: str | None = None,
    ):
        self.opendart = OpenDartProvider(opendart_api_key or os.environ.get("OPENDART_API_KEY") or "")
        self.public_stock = PublicStockPriceProvider(
            public_data_service_key or os.environ.get("DATA_GO_KR_SERVICE_KEY") or ""
        )

    def collect(
        self,
        *,
        stock_code: str,
        publish_date: date | None = None,
        analyst_name: str = "",
        analyst_email: str = "",
    ) -> Template1Data:
        publish_date = publish_date or date.today()

        # 1. Fetch Market Data
        # We need historical bars for performance calculation
        bars = self.public_stock.scan_bars(
            stock_code=stock_code,
            end_date=publish_date,
            max_calendar_days=400,  # Enough for 12m performance
        )
        latest_bar = bars[0] if bars else None

        # Fetch KOSPI index
        kospi_bars = self.public_stock.scan_index_bars(
            index_name="코스피",
            end_date=publish_date,
            max_calendar_days=400,
        )
        kospi_bar = kospi_bars[0] if kospi_bars else None

        # 2. Fetch Financials
        corp_code = self.opendart.find_corp_code(stock_code)
        financial_rows: list[dict[str, Any]] = []
        company_info: dict[str, Any] = {}
        if corp_code:
            company_info = self.opendart.fetch_company_info(corp_code)

            # Fetch latest 3 years of annual reports
            current_year = publish_date.year
            for year in range(current_year - 1, current_year - 4, -1):
                rows, _ = self.opendart.fetch_financial_statement_with_fallback(
                    corp_code=corp_code,
                    bsns_year=year,
                    reprt_code="11011",
                )
                if rows:
                    financial_rows = rows  # Just use the latest for now as per MVP
                    break

        # 3. Build Components
        sector = "섹터"
        if company_info.get("induty_code"):
            sector = resolve_industry_code(company_info["induty_code"])

        company = CompanyProfile(
            name=latest_bar.name if latest_bar and latest_bar.name else "Unknown",
            ticker=stock_code,
            sector=sector,
        )

        current_price = D(latest_bar.close_price) if latest_bar and latest_bar.close_price else D(0)
        rating = InvestmentRating(
            rating="Not Rated",
            rating_modifier="유지",
            target_price=current_price,  # Default to current price
            current_price=current_price,
            upside_potential=D(0),
        )

        market_data = MarketStatistics(
            market_cap=D(latest_bar.market_cap) / D(1_000_000_000) if latest_bar and latest_bar.market_cap else D(-1),
            shares_outstanding=D(latest_bar.listed_shares) / D(1_000_000)
            if latest_bar and latest_bar.listed_shares
            else D(-1),
            free_float_ratio=D(-1),
            foreign_ownership_ratio=D(-1),
            beta_12m=D(-1),
            price_52w_high=_find_max(bars, "high_price"),
            price_52w_low=_find_min(bars, "low_price"),
            kospi_index=D(kospi_bar.close_price) if kospi_bar and kospi_bar.close_price else D(-1),
        )

        performance = self._calculate_performance(bars, kospi_bars)

        # Financial Summary (MVP: latest actual data for forecasts)
        financial_summary = self._build_financial_summary(financial_rows)

        valuation = ValuationMetrics(
            forecast_period="26F",
            operating_profit_estimate=financial_summary.operating_profit[-1]
            if financial_summary.operating_profit
            else D(-1),
            operating_profit_consensus=D(-1),
            eps_growth=D(-1),
            market_eps_growth=D(-1),
            pe_ratio=D(-1),
            market_pe_ratio=D(-1),
        )

        chart_days = 120
        return Template1Data(
            header=ReportHeader(
                publish_date=publish_date,
                title="",
                analyst_name=analyst_name,
                analyst_email=analyst_email,
            ),
            company=company,
            rating=rating,
            valuation=valuation,
            market_data=market_data,
            performance=performance,
            chart_data={_parse_bar_date(b.date): D(b.close_price or 0) for b in reversed(bars[:chart_days])},
            kospi_data={
                _parse_bar_date(b.date): D(b.close_price or 0) for b in reversed(kospi_bars[:chart_days])
            },
            body_sections=[],
            financial_summary=financial_summary,
        )

    def _calculate_performance(self, bars: list[Any], kospi_bars: list[Any]) -> StockPerformance:
        if not bars:
            return StockPerformance(
                absolute_1m=D(-1),
                absolute_6m=D(-1),
                absolute_12m=D(-1),
                relative_1m=D(-1),
                relative_6m=D(-1),
                relative_12m=D(-1),
            )

        latest_price = D(bars[0].close_price or 0)
        latest_kospi = D(kospi_bars[0].close_price or 0) if kospi_bars else D(0)

        def get_return(target_bars: list[Any], latest_val: Decimal, days: int) -> Decimal:
            if not target_bars:
                return D(-1)
            # Approximate trading days
            target_date = _parse_bar_date(target_bars[0].date) - timedelta(days=days)
            for bar in target_bars:
                if _parse_bar_date(bar.date) <= target_date:
                    if bar.close_price:
                        old_price = D(bar.close_price)
                        return (latest_val - old_price) / old_price * D(100)
                    break
            return D(-1)

        abs_1m = get_return(bars, latest_price, 30)
        abs_6m = get_return(bars, latest_price, 180)
        abs_12m = get_return(bars, latest_price, 365)

        kospi_1m = get_return(kospi_bars, latest_kospi, 30)
        kospi_6m = get_return(kospi_bars, latest_kospi, 180)
        kospi_12m = get_return(kospi_bars, latest_kospi, 365)

        return StockPerformance(
            absolute_1m=abs_1m,
            absolute_6m=abs_6m,
            absolute_12m=abs_12m,
            relative_1m=abs_1m - kospi_1m if abs_1m != D(-1) and kospi_1m != D(-1) else D(-1),
            relative_6m=abs_6m - kospi_6m if abs_6m != D(-1) and kospi_6m != D(-1) else D(-1),
            relative_12m=abs_12m - kospi_12m if abs_12m != D(-1) and kospi_12m != D(-1) else D(-1),
        )

    def _build_financial_summary(self, rows: list[dict[str, Any]]) -> FinancialStatementSummary:
        # Extract from OpenDart rows. This is complex because we need to find specific account_nm
        # For MVP, we'll just try to find some basic ones
        periods = ["2023", "2024F", "2025F", "2026F"]  # Hardcoded for now

        def find_value(account_nm: str) -> Decimal:
            for row in rows:
                if row.get("account_nm") == account_nm:
                    val = row.get("thstrm_amount")
                    if val and val != "-":
                        return D(int(val.replace(",", ""))) / D(1_000_000_000)  # To 십억원
            return D(-1)

        rev = find_value("매출액")
        op = find_value("영업이익")
        ni = find_value("당기순이익")

        # Duplicate for forecasts as per MVP
        return FinancialStatementSummary(
            periods=periods,
            revenue=[rev] * 4,
            operating_profit=[op] * 4,
            operating_margin=[(op / rev * D(100)) if rev > 0 else D(-1)] * 4,
            net_income=[ni] * 4,
            eps=[D(-1)] * 4,
            roe=[D(-1)] * 4,
            pe=[D(-1)] * 4,
            pb=[D(-1)] * 4,
            dividend_yield=[D(-1)] * 4,
        )


def D(value: int | str | None) -> Decimal:
    if value is None:
        return Decimal("-1")

    return Decimal(value)


def _find_max(bars: list[Any], field: str) -> Decimal:
    vals = [getattr(b, field) for b in bars if getattr(b, field) is not None]
    return D(max(vals)) if vals else D(-1)


def _find_min(bars: list[Any], field: str) -> Decimal:
    vals = [getattr(b, field) for b in bars if getattr(b, field) is not None]
    return D(min(vals)) if vals else D(-1)


def _parse_bar_date(date_str: str) -> date:
    # date_str is usually YYYYMMDD
    return date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))
