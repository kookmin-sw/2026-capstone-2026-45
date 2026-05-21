from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from llm2doc.entity.stock import Stock


async def search_stock(db: AsyncSession, name: str | None = None, ticker: str | None = None) -> list[Stock]:
    if not name and not ticker:
        return []

    stocks_dict: dict[str, Stock] = {}

    if ticker:
        # Exact match for ticker
        stmt = select(Stock).where(Stock.stock_ticker == ticker).limit(10)
        result = await db.execute(stmt)
        for s in result.scalars():
            stocks_dict[s.stock_ticker] = s

    if name:
        # Exact match for name
        stmt = select(Stock).where(Stock.stock_name == name).limit(10)
        result = await db.execute(stmt)
        for s in result.scalars():
            stocks_dict[s.stock_ticker] = s

        if not stocks_dict or (name not in [s.stock_name for s in stocks_dict.values()]):
            # Partial match for name
            stmt = select(Stock).where(Stock.stock_name.like(f"%{name}%")).limit(10)
            result = await db.execute(stmt)
            for s in result.scalars():
                stocks_dict[s.stock_ticker] = s

    return list(stocks_dict.values())[:10]


async def list_stocks(db: AsyncSession) -> list[Stock]:
    stmt = select(Stock).order_by(Stock.stock_name)
    result = await db.execute(stmt)
    return list(result.scalars().all())
