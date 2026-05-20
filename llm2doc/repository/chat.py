from io import IOBase
from typing import Iterable
from uuid import UUID
from beartype import beartype
from fastapi import HTTPException
from sqlalchemy import select, update, delete
from sqlalchemy.exc import NoResultFound
from sqlalchemy.ext.asyncio import AsyncSession

from llm2doc.entity import Chat, ChatSource, File
from llm2doc.entity.message import Message, MessageDepth
from llm2doc.repository.file import create_file


async def create_chat(
    db: AsyncSession,
    name: str,
    template_id: int,
    source_docs: Iterable[int],
    status: int = 0,
):
    sources: list[ChatSource] = []
    for src_doc_id in source_docs:
        sources.append(ChatSource(doc_id=src_doc_id))

    chat = Chat(display_name=name, template_id=template_id, source_docs=sources, status=status)
    db.add(chat)
    await db.flush([chat])

    return chat.chat_id


async def list_chat(db: AsyncSession):
    stmt = select(Chat).order_by(Chat.chat_id.desc())

    result = await db.stream(stmt)
    async for row in result.scalars():
        yield row


@beartype
async def append_chat_message(
    db: AsyncSession,
    chat_id: int,
    depth: MessageDepth,
    text: str,
    file: str | bytes | IOBase | None = None,
    *,
    is_markdown: bool = False,
):
    if file is not None:
        file_entity = await create_file(db, file)
    else:
        file_entity = None

    msg = Message(
        chat_id=chat_id,
        depth=depth,
        content_text=text,
        content_file=file_entity,
        is_markdown=is_markdown,
    )

    db.add(msg)


async def load_chat_message_all(db: AsyncSession, chat_id: int):
    stmt = select(Message).where(Message.chat_id == chat_id).order_by(Message.message_id)

    result = await db.stream_scalars(stmt)
    async for row in result:
        yield row


async def save_chat_artifacts(db: AsyncSession, chat_id: int, hwp_file_id: UUID, pdf_file_id: UUID):
    stmt = (
        update(Chat)
        .where(Chat.chat_id == chat_id)
        .values(hwp_file_id=hwp_file_id, pdf_file_id=pdf_file_id)
    )

    await db.execute(stmt)


async def update_chat_status(db: AsyncSession, chat_id: int, status: int):
    stmt = (
        update(Chat)
        .where(Chat.chat_id == chat_id)
        .values(status=status)
    )

    await db.execute(stmt)


async def update_chat_stock_ticker(db: AsyncSession, chat_id: int, stock_ticker: str):
    stmt = (
        update(Chat)
        .where(Chat.chat_id == chat_id)
        .values(stock_ticker=stock_ticker)
    )

    await db.execute(stmt)


async def get_chat_artifact(db: AsyncSession, chat_id: int, type: str):
    try:
        chat = await db.get_one(Chat, chat_id)
    except NoResultFound:
        raise HTTPException(404, "no chat found")

    if type == "hwp":
        return chat.hwp_file_id
    if type == "pdf":
        return chat.pdf_file_id
    raise HTTPException(400, "invalid artifact type")


async def delete_chat(db: AsyncSession, chat_id: int):
    chat = await db.get(Chat, chat_id)
    if chat is None:
        raise HTTPException(404, "chat not found")

    if chat.hwp_file_id is not None:
        stmt = delete(File).where(File.file_id == chat.hwp_file_id)
        await db.execute(stmt)

    if chat.pdf_file_id is not None:
        stmt = delete(File).where(File.file_id == chat.pdf_file_id)
        await db.execute(stmt)

    await db.delete(chat)


async def rename_chat(db: AsyncSession, chat_id: int, display_name: str):
    chat = await db.get(Chat, chat_id)
    if chat is None:
        raise HTTPException(404, "chat not found")

    chat.display_name = display_name
