from typing import Sequence
from sqlalchemy import select, func
from sqlalchemy.exc import NoResultFound
from sqlalchemy.ext.asyncio import AsyncSession
from fastapi import HTTPException

from llm2doc.dto.document import DocumentListEntry
from llm2doc.entity import Document, DocumentImage, DocumentLog, File
from llm2doc.entity.document import DocumentStatus


async def list_all_documents(db: AsyncSession) -> list[DocumentListEntry]:
    pages_cnt = (
        select(func.count(DocumentImage.file_id))
        .where(DocumentImage.doc_id == Document.doc_id)
        .correlate(Document)
        .scalar_subquery()
        .label("pages_cnt")
    )

    stmt = select(Document.doc_id, Document.display_name, pages_cnt, Document.process_status).order_by(
        Document.doc_id.desc()
    )

    result: list[DocumentListEntry] = []

    async for row in await db.stream(stmt):
        result.append(
            DocumentListEntry(
                doc_id=row.doc_id,
                display_name=row.display_name,
                pages_cnt=row.pages_cnt,
                process_status=row.process_status,
            )
        )

    return result


async def check_document_exists(db: AsyncSession, doc_ids: Sequence[int]):
    stmt = select(func.count(Document.doc_id)).where(Document.doc_id.in_(doc_ids))

    result = await db.execute(stmt)
    count = result.scalar_one()

    return count == len(doc_ids)


async def load_document(db: AsyncSession, doc_id: int) -> Document:
    try:
        return await db.get_one(Document, doc_id)
    except NoResultFound:
        raise HTTPException(404, "no such document found")


async def load_document_image(db: AsyncSession, doc: Document, page: int) -> File:
    stmt = (
        select(File)
        .join(DocumentImage, File.file_id == DocumentImage.file_id)
        .where(DocumentImage.doc_id == doc.doc_id)
        .order_by(DocumentImage.display_order, DocumentImage.file_id)
        .limit(1)
        .offset(page)
    )

    result = await db.execute(stmt)
    try:
        return result.scalar_one()
    except NoResultFound:
        raise HTTPException(404, "no such page found")


async def load_document_image_all(db: AsyncSession, doc_id: int) -> Sequence[File]:
    stmt = (
        select(File)
        .join(DocumentImage, File.file_id == DocumentImage.file_id)
        .where(DocumentImage.doc_id == doc_id)
        .order_by(DocumentImage.display_order, DocumentImage.file_id)
    )

    result = await db.execute(stmt)
    try:
        return result.scalars().all()
    except NoResultFound:
        raise HTTPException(404, "no such page found")


async def is_all_documents_completed(db: AsyncSession, doc_ids: list[int]) -> bool:
    stmt = select(func.count(Document.doc_id)).where(
        Document.doc_id.in_(doc_ids), Document.process_status != DocumentStatus.COMPLETED
    )

    result = await db.execute(stmt)
    return result.scalar_one() == 0


async def rename_document(db: AsyncSession, doc_id: int, display_name: str):
    doc = await db.get_one(Document, doc_id)
    doc.display_name = display_name


async def append_document_log(db: AsyncSession, doc_id: int, msg: str):
    db.add(DocumentLog(doc_id=doc_id, content_text=msg.strip()))


async def delete_document(db: AsyncSession, doc_id: int):
    doc = await db.get_one(Document, doc_id)

    await db.execute(doc.images.delete())
    await db.delete(doc)
