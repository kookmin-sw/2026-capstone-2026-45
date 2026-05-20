import os
import asyncio
import dotenv

from aiohttp import ClientSession
from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import Any, Literal
from bs4 import BeautifulSoup
from pydantic import BaseModel, TypeAdapter, Field, field_validator

from llm2doc.util import read_at_most


API_URL = "https://openapi.naver.com/v1/search/news.json"


class NewsSearchItem(BaseModel):
    title: str
    original_link: str = Field(alias="originallink")
    link: str
    description: str
    pub_date: datetime = Field(alias="pubDate")

    @field_validator("pub_date", mode="before")
    @classmethod
    def parse_rfc2822_date(cls, value: Any) -> Any:
        try:
            return parsedate_to_datetime(value)
        except Exception:
            raise ValueError(f"Invalid RFC 2822 date format: {value}")


class NewsSearchResult(BaseModel):
    total: int
    start: int
    display: int
    items: list[NewsSearchItem]


async def search_naver_news_raw(
    session: ClientSession,
    query: str,
    display: int = 100,
    start: int = 1,
    sort: Literal["date"] | Literal["sim"] = "date",
):
    client_id = os.environ.get("NAVER_ID")
    client_secret = os.environ.get("NAVER_KEY")

    if not client_id or not client_secret:
        raise ValueError("NAVER_ID and NAVER_KEY environment variables are required.")

    headers = {
        "X-Naver-Client-Id": client_id,
        "X-Naver-Client-Secret": client_secret,
    }

    params = {"query": query, "display": display, "start": start, "sort": sort}

    response = await session.get(API_URL, headers=headers, params=params)
    response.raise_for_status()

    content = await read_at_most(response.content)
    data = NewsSearchResult.model_validate_json(content)

    for item in data.items:
        item.title = BeautifulSoup(item.title, "lxml").text.replace("…", "...").strip()
        item.description = BeautifulSoup(item.description, "lxml").text.replace("…", "...").strip()

    return data


async def search_naver_news(
    query: str, limit: int = 300, sort: Literal["date"] | Literal["sim"] = "date"
) -> list[NewsSearchItem]:
    all_items: list[NewsSearchItem] = []
    start = 1

    async with ClientSession() as sess:
        while len(all_items) < limit and start <= 1000:
            display = min(100, limit - len(all_items))
            result = await search_naver_news_raw(sess, query, display=display, start=start, sort=sort)

            if not result.items:
                break

            all_items.extend(result.items)

            if len(all_items) >= result.total:
                break

            start += result.display

        return all_items[:limit]


def main():
    dotenv.load_dotenv()

    adapter = TypeAdapter(list[NewsSearchItem])

    with open("debug_search.json", "wb") as f:
        content = asyncio.run(search_naver_news("하이닉스"))
        f.write(adapter.dump_json(content, indent=2))


if __name__ == "__main__":
    main()
