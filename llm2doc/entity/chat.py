from enum import IntEnum
from typing import TYPE_CHECKING, Optional, Any
from uuid import UUID
from sqlalchemy import ForeignKey, Text, JSON
from sqlalchemy.orm import Mapped, mapped_column, relationship, WriteOnlyMapped
from llm2doc.entity.base import Base
from llm2doc.entity.message import Message
from llm2doc.entity.chat_source import ChatSource

if TYPE_CHECKING:
    from llm2doc.entity.document import Document
    from llm2doc.entity.file import File


class ChatStatus(IntEnum):
    CREATED = 0
    EXTRACTING_COMPANY_INFO = 10
    AWAITING_USER_INPUT_COMPANY = 20
    GENERATING_REPORT = 30
    COMPLETED = 100
    FAILED = 999


class Chat(Base):
    __tablename__ = "chat"

    chat_id: Mapped[int] = mapped_column(primary_key=True)
    display_name: Mapped[str] = mapped_column(Text, nullable=False)
    template_id: Mapped[int] = mapped_column(nullable=False)
    status: Mapped[int] = mapped_column(default=ChatStatus.CREATED, nullable=False)
    metadata_json: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)

    hwp_file_id: Mapped[Optional[UUID]] = mapped_column(
        ForeignKey("file.file_id", onupdate="CASCADE"), nullable=True
    )
    pdf_file_id: Mapped[Optional[UUID]] = mapped_column(
        ForeignKey("file.file_id", onupdate="CASCADE"), nullable=True
    )

    source_docs: WriteOnlyMapped["ChatSource"] = relationship(
        "ChatSource",
        lazy="write_only",
        back_populates="chat",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by=ChatSource.doc_id,
    )
    hwp_file: Mapped["File"] = relationship("File", lazy="raise_on_sql", foreign_keys=[hwp_file_id])
    pdf_file: Mapped["File"] = relationship("File", lazy="raise_on_sql", foreign_keys=[pdf_file_id])
    messages: WriteOnlyMapped["Message"] = relationship(
        "Message",
        lazy="write_only",
        back_populates="chat",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by=Message.message_id,
    )
