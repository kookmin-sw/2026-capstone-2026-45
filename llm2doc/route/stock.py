from fastapi import APIRouter
from pydantic import BaseModel
from llm2doc.dependency import WithDB
from llm2doc.repository.stock import list_stocks

router = APIRouter(prefix="/stocks")


class StockEntry(BaseModel):
    ticker: str
    name: str


class StockListResponse(BaseModel):
    stocks: list[StockEntry]


@router.get("", response_model=StockListResponse)
async def get_stock_list_route(db: WithDB):
    stocks = await list_stocks(db)
    return StockListResponse(
        stocks=[StockEntry(ticker=s.stock_ticker, name=s.stock_name) for s in stocks]
    )
