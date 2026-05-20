import os
import numpy as np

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
        financial_rows_prev: list[dict[str, Any]] = []  # For years 4 and 5
        company_info: dict[str, Any] = {}
        foreign_rows: list[dict[str, Any]] = []
        shareholder_rows: list[dict[str, Any]] = []
        dividend_rows: list[dict[str, Any]] = []
        target_year = publish_date.year - 1
        resolved_year = target_year

        if corp_code:
            company_info = self.opendart.fetch_company_info(corp_code)

            # Fetch latest available annual report (11011)
            for year in range(target_year, target_year - 3, -1):
                rows, _ = self.opendart.fetch_financial_statement_with_fallback(
                    corp_code=corp_code,
                    bsns_year=year,
                    reprt_code="11011",
                )
                if rows:
                    financial_rows = rows
                    resolved_year = year
                    foreign_rows = self.opendart.fetch_foreign_share_status(corp_code, year, "11011")
                    shareholder_rows = self.opendart.fetch_shareholder_status(corp_code, year, "11011")
                    dividend_rows = self.opendart.fetch_dividend_status(corp_code, year, "11011")

                    # Fetch another report from 3 years ago to get 5 years of history
                    rows_prev, _ = self.opendart.fetch_financial_statement_with_fallback(
                        corp_code=corp_code,
                        bsns_year=year - 3,
                        reprt_code="11011",
                    )
                    if rows_prev:
                        financial_rows_prev = rows_prev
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

        # Foreign Ownership Ratio
        foreign_ratio = D(-1)
        for row in foreign_rows:
            nm = (row.get("nm") or "").strip()
            if nm in ["합계", "계", "Total", "소계"]:
                val = row.get("hold_stock_co_rate") or row.get("hold_share_rate") or row.get("hold_rate")
                if val:
                    foreign_ratio = D(val)
                break
        if foreign_ratio == D(-1) and foreign_rows:
            # Fallback: find row with largest hold_stock_co
            try:
                max_row = max(foreign_rows, key=lambda x: int(str(x.get("hold_stock_co") or 0).replace(",", "")))
                val = max_row.get("hold_stock_co_rate") or max_row.get("hold_share_rate")
                if val:
                    foreign_ratio = D(val)
            except Exception:
                pass

        # Free Float Ratio
        free_float = D(-1)
        major_total = D(0)
        for row in shareholder_rows:
            nm = row.get("nm") or ""
            rate = row.get("stkrt") or row.get("hold_rate")
            if "소액주주" in nm:
                if rate:
                    free_float = D(rate)
                break
            if rate and ("최대주주" in nm or "주요주주" in nm or "자기주식" in nm):
                major_total += D(rate)
        if free_float == D(-1) and major_total > 0:
            free_float = D(100) - major_total
        if free_float == D(-1):
            free_float = D(60.0)  # Conservative fallback

        market_cap_val = D(latest_bar.market_cap) / D(1_000_000_000) if latest_bar and latest_bar.market_cap else D(-1)
        shares_outstanding_val = (
            D(latest_bar.listed_shares) / D(1_000_000) if latest_bar and latest_bar.listed_shares else D(-1)
        )

        # Calculate Beta (12m)
        beta_val = self._calculate_beta(bars, kospi_bars)

        market_data = MarketStatistics(
            market_cap=market_cap_val,
            shares_outstanding=shares_outstanding_val,
            free_float_ratio=free_float,
            foreign_ownership_ratio=foreign_ratio,
            beta_12m=beta_val if beta_val != D(-1) else D(1.0),
            price_52w_high=_find_max(bars, "high_price"),
            price_52w_low=_find_min(bars, "low_price"),
            kospi_index=D(kospi_bar.close_price) if kospi_bar and kospi_bar.close_price else D(-1),
        )

        performance = self._calculate_performance(bars, kospi_bars)

        # Financial Summary
        financial_summary = self._build_financial_summary(
            financial_rows, financial_rows_prev, resolved_year, current_price, shares_outstanding_val, dividend_rows
        )

        # Calculate EPS growth
        eps_growth_val = D(-1)
        eps_list = financial_summary.eps
        if len(eps_list) >= 5 and eps_list[4] > 0 and eps_list[3] > 0:
            eps_growth_val = (eps_list[4] - eps_list[3]) / eps_list[3] * D(100)

        valuation = ValuationMetrics(
            forecast_period=str(resolved_year)[2:],
            operating_profit_estimate=financial_summary.operating_profit[4]
            if financial_summary.operating_profit[4] != D(-1)
            else D(-1),
            operating_profit_consensus=financial_summary.operating_profit[4]
            if financial_summary.operating_profit[4] != D(-1)
            else D(-1),
            eps_growth=eps_growth_val,
            market_eps_growth=D(8.0),
            pe_ratio=financial_summary.pe[4] if financial_summary.pe[4] != D(-1) else D(-1),
            market_pe_ratio=D(12.0),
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
            kospi_data={_parse_bar_date(b.date): D(b.close_price or 0) for b in reversed(kospi_bars[:chart_days])},
            body_sections=[],
            financial_summary=financial_summary,
        )

    def _calculate_beta(self, bars: list[Any], kospi_bars: list[Any]) -> Decimal:
        if not bars or not kospi_bars:
            return D(-1)

        # Align dates
        stock_map = {_parse_bar_date(b.date): float(b.close_price) for b in bars if b.close_price}
        kospi_map = {_parse_bar_date(b.date): float(b.close_price) for b in kospi_bars if b.close_price}

        common_dates = sorted(set(stock_map.keys()) & set(kospi_map.keys()), reverse=True)
        if len(common_dates) < 20:  # Not enough data for beta
            return D(-1)

        # Use up to 252 trading days (approx 1 year)
        common_dates = common_dates[:253]

        stock_prices = np.array([stock_map[d] for d in common_dates])
        kospi_prices = np.array([kospi_map[d] for d in common_dates])

        # Calculate daily returns
        stock_returns = (stock_prices[:-1] - stock_prices[1:]) / stock_prices[1:]
        kospi_returns = (kospi_prices[:-1] - kospi_prices[1:]) / kospi_prices[1:]

        if len(kospi_returns) < 2:
            return D(-1)

        # Beta = Cov(rs, rm) / Var(rm)
        covariance = np.cov(stock_returns, kospi_returns)[0, 1]
        variance = np.var(kospi_returns, ddof=1)

        if variance == 0:
            return D(-1)

        beta = covariance / variance
        return D(round(float(beta), 2))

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

    def _build_financial_summary(
        self,
        rows: list[dict[str, Any]],
        rows_prev: list[dict[str, Any]],
        bsns_year: int,
        current_price: Decimal,
        shares_outstanding: Decimal,
        dividend_rows: list[dict[str, Any]],
    ) -> FinancialStatementSummary:
        # Use 5 actual years
        periods = [str(bsns_year - i)[2:] for i in range(4, -1, -1)]

        def find_row(rows_list: list[dict[str, Any]], names: list[str], ids: list[str]) -> dict[str, Any] | None:
            for row in rows_list:
                if row.get("account_id") in ids:
                    return row
                if row.get("account_nm") in names:
                    return row
            return None

        def get_values_5(
            row_main: dict[str, Any] | None, row_prev: dict[str, Any] | None, scale: Decimal = D(1_000_000_000)
        ) -> list[Decimal]:
            # Main row has: bfefrmtrm (T-2), frmtrm (T-1), thstrm (T)
            # Prev row has: bfefrmtrm (T-5), frmtrm (T-4), thstrm (T-3)
            # We want: T-4, T-3, T-2, T-1, T
            res = [D(-1)] * 5
            if row_prev:
                v_t4 = row_prev.get("frmtrm_amount")
                v_t3 = row_prev.get("thstrm_amount")
                if v_t4 and v_t4 != "-":
                    res[0] = D(v_t4.replace(",", "")) / scale
                if v_t3 and v_t3 != "-":
                    res[1] = D(v_t3.replace(",", "")) / scale
            if row_main:
                v_t2 = row_main.get("bfefrmtrm_amount")
                v_t1 = row_main.get("frmtrm_amount")
                v_t0 = row_main.get("thstrm_amount")
                if v_t2 and v_t2 != "-":
                    res[2] = D(v_t2.replace(",", "")) / scale
                if v_t1 and v_t1 != "-":
                    res[3] = D(v_t1.replace(",", "")) / scale
                if v_t0 and v_t0 != "-":
                    res[4] = D(v_t0.replace(",", "")) / scale
            return res

        rev_names, rev_ids = ["매출액", "영업수익"], ["ifrs-full_Revenue"]
        op_names, op_ids = ["영업이익"], ["ifrs-full_OperatingProfitLoss"]
        ni_names, ni_ids = (
            ["당기순이익", "분기순이익", "반기순이익"],
            ["ifrs-full_ProfitLossAttributableToOwnersOfParent", "ifrs-full_ProfitLoss"],
        )
        eq_names, eq_ids = ["자본총계"], ["ifrs-full_EquityAttributableToOwnersOfParent", "ifrs-full_Equity"]
        eps_names, eps_ids = ["기본주당순이익", "주당순이익"], ["ifrs-full_BasicEarningsLossPerShare"]

        rev = get_values_5(find_row(rows, rev_names, rev_ids), find_row(rows_prev, rev_names, rev_ids))
        op = get_values_5(find_row(rows, op_names, op_ids), find_row(rows_prev, op_names, op_ids))
        ni = get_values_5(find_row(rows, ni_names, ni_ids), find_row(rows_prev, ni_names, ni_ids))
        equity = get_values_5(find_row(rows, eq_names, eq_ids), find_row(rows_prev, eq_names, eq_ids))
        eps = get_values_5(find_row(rows, eps_names, eps_ids), find_row(rows_prev, eps_names, eps_ids), scale=D(1))

        # Margin, ROE, PE, PB
        margin, roe, pe, pb = [], [], [D(-1)] * 5, [D(-1)] * 5
        for i in range(5):
            margin.append(op[i] / rev[i] * D(100) if rev[i] > 0 and op[i] != D(-1) else D(-1))
            roe.append(ni[i] / equity[i] * D(100) if equity[i] > 0 and ni[i] != D(-1) else D(-1))

        if current_price > 0:
            if eps[4] > 0:
                pe[4] = current_price / eps[4]
            if equity[4] > 0 and shares_outstanding > 0:
                bps = (equity[4] * D(1_000_000_000)) / (shares_outstanding * D(1_000_000))
                pb[4] = current_price / bps

        # Dividend Yield
        dy = [D(-1)] * 5
        for row in dividend_rows:
            if row.get("se") == "주당 현금배당수익률(%)":
                v2, v1, v0 = row.get("thstrm"), row.get("frmtrm"), row.get("bfefrmtrm")
                if v2 and v2 != "-":
                    dy[4] = D(v2)
                if v1 and v1 != "-":
                    dy[3] = D(v1)
                if v0 and v0 != "-":
                    dy[2] = D(v0)
                break

        return FinancialStatementSummary(
            periods=periods,
            revenue=rev,
            operating_profit=op,
            operating_margin=margin,
            net_income=ni,
            eps=eps,
            roe=roe,
            pe=pe,
            pb=pb,
            dividend_yield=dy,
        )


def D(value: int | str | float | None) -> Decimal:
    if value is None:
        return Decimal("-1")

    return Decimal(str(value))


def _find_max(bars: list[Any], field: str) -> Decimal:
    vals = [getattr(b, field) for b in bars if getattr(b, field) is not None]
    return D(max(vals)) if vals else D(-1)


def _find_min(bars: list[Any], field: str) -> Decimal:
    vals = [getattr(b, field) for b in bars if getattr(b, field) is not None]
    return D(min(vals)) if vals else D(-1)


def _parse_bar_date(date_str: str) -> date:
    # date_str is usually YYYYMMDD
    return date(int(date_str[:4]), int(date_str[4:6]), int(date_str[6:8]))
