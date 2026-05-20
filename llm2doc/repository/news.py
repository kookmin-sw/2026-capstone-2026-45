from datetime import datetime
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from llm2doc.entity import News
from llm2doc.crawl_news import NewsSearchItem


async def add_news_meta(db: AsyncSession, metadata: NewsSearchItem) -> News:
    try:
        async with db.begin_nested():
            news = News(
                title=metadata.title,
                original_link=metadata.original_link,
                link=metadata.link,
                description=metadata.description,
                pub_date=metadata.pub_date,
            )
            db.add(news)
            await db.flush([news])
            return news
    except IntegrityError:
        stmt = select(News).where(News.link == metadata.link).limit(1)
        result = await db.execute(stmt)
        return result.scalar_one()


async def add_news_content(db: AsyncSession, news_id: int, content: str):
    news = await db.get_one(News, news_id)
    news.content = content
    news.fetched_at = datetime.now()
