from datetime import datetime
from sqlalchemy import VARCHAR, Text
from sqlalchemy.orm import Mapped, mapped_column
from llm2doc.entity.base import Base


class News(Base):
    __tablename__ = "news"

    news_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(VARCHAR(512), nullable=False)
    original_link: Mapped[str] = mapped_column(Text, nullable=False)
    link: Mapped[str] = mapped_column(VARCHAR(512), nullable=False, unique=True)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    pub_date: Mapped[datetime] = mapped_column(nullable=False)
    content: Mapped[str | None] = mapped_column(Text, nullable=True)
    fetched_at: Mapped[datetime | None] = mapped_column(nullable=True)
