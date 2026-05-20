from sqlalchemy import String, Integer
from sqlalchemy.orm import Mapped, mapped_column

from .base import Base


class Stock(Base):
    __tablename__ = "stock"

    stock_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    stock_ticker: Mapped[str] = mapped_column(String(10), unique=True, nullable=False)
    stock_name: Mapped[str] = mapped_column(String(150), nullable=False)
