import os
import asyncio
import dotenv

from aiohttp import ClientSession
from typing import Literal
from bs4 import BeautifulSoup
from pydantic import TypeAdapter

from llm2doc.crawl_news._dto import NewsSearchItem, NewsSearchResult
from llm2doc.util import read_at_most


API_URL = "https://openapi.naver.com/v1/search/news.json"


async def search_naver_news_raw(
    session: ClientSession,
    query: str,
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

    params = {"query": query, "display": 100, "start": start, "sort": sort}

    response = await session.get(API_URL, headers=headers, params=params)
    response.raise_for_status()

    content = await read_at_most(response.content)
    data = NewsSearchResult.model_validate_json(content)

    for item in data.items:
        item.title = BeautifulSoup(item.title, "lxml").text.replace("…", "...").strip()
        item.description = BeautifulSoup(item.description, "lxml").text.replace("…", "...").strip()

    return data


async def search_naver_news(
    query: str, limit: int, sort: Literal["date"] | Literal["sim"] = "date"
) -> list[NewsSearchItem]:
    all_items: list[NewsSearchItem] = []
    start = 1

    async with ClientSession() as sess:
        while len(all_items) < limit and start <= 1000:
            result = await search_naver_news_raw(sess, query, start=start, sort=sort)

            if not result.items:
                break

            all_items.extend(result.items)

            if len(all_items) >= result.total:
                break

            start += result.display

    # 네이버 페이지로 나오는 것만 파싱 가능함
    filtered_items = [x for x in all_items if "n.news.naver.com" in x.link]

    return filtered_items[:limit]


def main():
    dotenv.load_dotenv()

    adapter = TypeAdapter(list[NewsSearchItem])

    with open("debug_search.json", "wb") as f:
        content = asyncio.run(search_naver_news("하이닉스", 10))
        f.write(adapter.dump_json(content, indent=2))


if __name__ == "__main__":
    main()
