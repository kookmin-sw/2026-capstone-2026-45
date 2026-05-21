import os
import chromadb

from typing import Any, cast, Optional
from sqlalchemy.ext.asyncio import AsyncSession
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

from llm2doc.entity import News
from llm2doc.artifact.semantic import SemanticArtifactPipeline
from llm2doc.repository.artifact import load_artifact
from llm2doc.context.write import WriteContext


COLLECTION_NAME = "unified_evidence_v1"


class EvidenceManager:
    def __init__(self, ctx: Optional[WriteContext] = None):
        self.ctx = ctx
        self.client = chromadb.PersistentClient(path="file/chromadb")
        self.embedding_function = OpenAIEmbeddingFunction(
            api_key=os.environ["OPENAI_EMBED_API_KEY"],
            api_base=os.environ["OPENAI_EMBED_BASE_URL"],
            model_name=os.environ["OPENAI_EMBED_MODEL"],
        )

    def get_collection(self):
        return self.client.get_or_create_collection(
            name=COLLECTION_NAME, embedding_function=cast(Any, self.embedding_function)
        )

    async def sync_document(self, db: "AsyncSession", doc_id: int, ticker: str):
        collection = self.get_collection()

        # Deduplication check
        existing = collection.get(where={"$and": [{"source_id": f"doc:{doc_id}"}, {"ticker": ticker}]}, limit=1)
        if existing["ids"]:
            return

        if self.ctx:
            await self.ctx.append_trace(
                {
                    "type": "syncing_document",
                    "component": "EvidenceManager",
                    "doc_id": doc_id,
                }
            )

        semantic_data = await load_artifact(db, doc_id, SemanticArtifactPipeline)
        if not semantic_data:
            return

        ids = []
        docs = []
        metadatas = []

        for passage in semantic_data.passages:
            ids.append(f"doc:{doc_id}:{passage.passage_id}")
            docs.append(passage.retrieval_text)
            metadatas.append(
                {
                    "source_id": f"doc:{doc_id}",
                    "ticker": ticker,
                    "doc_id": doc_id,
                }
            )

        if ids:
            collection.add(ids=ids, documents=docs, metadatas=metadatas)

    async def sync_news(self, ticker: str, news_items: list[News]):
        collection = self.get_collection()

        if self.ctx:
            await self.ctx.append_trace(
                {
                    "type": "syncing_news",
                    "component": "EvidenceManager",
                    "news_count": len(news_items),
                }
            )

        ids = []
        docs = []
        metadatas = []
        seen_source_ids = set()

        for news in news_items:
            source_id = f"news:{news.news_id}"
            if source_id in seen_source_ids:
                continue
            seen_source_ids.add(source_id)

            # Deduplication check (per ticker)
            existing = collection.get(where={"$and": [{"source_id": source_id}, {"ticker": ticker}]}, limit=1)
            if existing["ids"]:
                continue

            for i, summary_segment in enumerate(news.description.split("...")):
                text = f"{news.title}\n{summary_segment}"
                if not text.strip():
                    continue

                ids.append(f"{source_id}:{i}")
                docs.append(text)
                metadatas.append(
                    {
                        "source_id": source_id,
                        "ticker": ticker,
                        "doc_id": -1,
                        "pub_date": news.pub_date.isoformat(),
                    }
                )

        if ids:
            collection.add(ids=ids, documents=docs, metadatas=metadatas)
