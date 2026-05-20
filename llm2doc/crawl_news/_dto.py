from datetime import datetime
from email.utils import parsedate_to_datetime
from typing import Any
from pydantic import BaseModel, Field, field_validator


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
