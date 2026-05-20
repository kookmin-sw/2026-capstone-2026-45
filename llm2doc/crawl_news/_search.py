import os
import requests
import html
import dotenv

from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import Any, Literal
from bs4 import BeautifulSoup

from pydantic import BaseModel, Field, field_validator


API_URL = "https://openapi.naver.com/v1/search/news.json"


class SearchItem(BaseModel):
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


class SearchResult(BaseModel):
    total: int
    start: int
    display: int
    items: list[SearchItem]


class NaverNewsSearcher:
    """
    Search Naver News using the official OpenAPI.
    Requires NAVER_ID and NAVER_KEY environment variables.
    """

    def __init__(self):
        client_id = os.environ.get("NAVER_ID")
        client_secret = os.environ.get("NAVER_KEY")

        if not client_id or not client_secret:
            raise ValueError("NAVER_ID and NAVER_KEY environment variables are required.")

        self.client_id = client_id
        self.client_secret = client_secret

    def search(self, query: str, display: int = 100, start: int = 1, sort: Literal["date"] | Literal["sim"] = "date"):
        headers = {
            "X-Naver-Client-Id": self.client_id,
            "X-Naver-Client-Secret": self.client_secret,
        }

        params = {"query": query, "display": display, "start": start, "sort": sort}

        response = requests.get(API_URL, headers=headers, params=params, timeout=10)
        response.raise_for_status()

        data = SearchResult.model_validate_json(response.content)

        for item in data.items:
            item.title = BeautifulSoup(item.title, "lxml").text.replace("…", "...").strip()
            item.description = BeautifulSoup(item.description, "lxml").text.replace("…", "...").strip()

        return data

    def search_all(
        self, query: str, limit: int = 300, sort: Literal["date"] | Literal["sim"] = "date"
    ) -> list[SearchItem]:
        all_items: list[SearchItem] = []
        start = 1

        while len(all_items) < limit and start <= 1000:
            display = min(100, limit - len(all_items))
            result = self.search(query, display=display, start=start, sort=sort)

            if not result.items:
                break

            all_items.extend(result.items)

            if len(all_items) >= result.total:
                break

            start += result.display

        return all_items[:limit]


if __name__ == "__main__":
    dotenv.load_dotenv()

    with open("debug_search.json", "wt", encoding="utf-8") as f:
        f.write(NaverNewsSearcher().search("하이닉스").model_dump_json(indent=2))
