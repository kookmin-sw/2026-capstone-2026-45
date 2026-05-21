import json
import logging
from datetime import datetime
from typing import Any, List, Dict, Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from llm2doc.artifact.semantic import SemanticArtifactPipeline
from llm2doc.bm25_search import BM25Document, LocalBM25SearchClient
from llm2doc.crawl_news._fetch import fetch_page_with_proxy, parse_naver_news
from llm2doc.document.evidence import EvidenceManager
from llm2doc.entity import News
from llm2doc.repository.artifact import load_artifact
from llm2doc.context.write import WriteContext


logger = logging.getLogger(__name__)


class ResearcherTools:
    def __init__(self, ctx: WriteContext, db: AsyncSession, ticker: str, doc_ids: Sequence[int]):
        self.ctx = ctx
        self.db = db
        self.ticker = ticker
        self.doc_ids = doc_ids
        self.evidence_manager = EvidenceManager(ctx=ctx)

    async def search_evidence(self, query: str) -> str:
        """
        Hybrid search for evidence (documents and news).
        """
        try:
            await self.ctx.append_trace(
                {
                    "type": "searching_evidence",
                    "component": "ResearcherTools",
                    "query": query,
                }
            )
            collection = self.evidence_manager.get_collection()

            # Vector Search (News have doc_id = -1)
            vector_results = collection.query(
                query_texts=[query],
                n_results=15,
                where={"ticker": self.ticker},
                include=["documents", "metadatas", "distances"],
            )

            # BM25 Search
            # Fetch all relevant items for the ticker to build a local BM25 index
            all_relevant = collection.get(
                where={"ticker": self.ticker},
                include=["documents", "metadatas"],
            )

            bm25_docs = []
            ids = all_relevant.get("ids")
            metadatas = all_relevant.get("metadatas")
            documents = all_relevant.get("documents")

            if ids and metadatas and documents:
                for i in range(len(ids)):
                    m = metadatas[i]
                    if not m:
                        continue
                    source_id = m.get("source_id")
                    if not isinstance(source_id, str):
                        continue

                    bm25_docs.append(
                        BM25Document(
                            record_id=ids[i],
                            document_id=source_id,
                            page_id=0,
                            block_id="",
                            text=documents[i] or "",
                        )
                    )

            if bm25_docs:
                bm25_client = LocalBM25SearchClient(bm25_docs)
                bm25_hits = bm25_client.search(query, docs=[], top_k=15)
            else:
                bm25_hits = []

            # Combine results using RRF (Reciprocal Rank Fusion)
            k = 60
            scores: Dict[str, float] = {}
            doc_map: Dict[str, Dict[str, Any]] = {}

            v_ids = vector_results.get("ids")
            v_metadatas = vector_results.get("metadatas")
            v_documents = vector_results.get("documents")

            # Process Vector Results
            if v_ids and v_metadatas and v_documents:
                v_ids_first = v_ids[0]
                v_metadatas_first = v_metadatas[0]
                v_documents_first = v_documents[0]
                if v_ids_first and v_metadatas_first and v_documents_first:
                    for rank, rid in enumerate(v_ids_first):
                        scores[rid] = scores.get(rid, 0.0) + 1.0 / (rank + 1 + k)
                        m = v_metadatas_first[rank]
                        if not m:
                            continue
                        item = {
                            "source_id": m.get("source_id"),
                            "content": v_documents_first[rank],
                        }
                        pub_date = m.get("pub_date")
                        if isinstance(pub_date, str):
                            item["date"] = pub_date[:10]
                        doc_map[rid] = item

            # Process BM25 Results
            for rank, hit in enumerate(bm25_hits):
                rid = hit.record_id
                scores[rid] = scores.get(rid, 0.0) + 1.0 / (rank + 1 + k)
                if rid not in doc_map and ids and metadatas and documents:
                    # Find in all_relevant
                    try:
                        idx = ids.index(rid)
                        m = metadatas[idx]
                        if not m:
                            continue
                        item = {
                            "source_id": m.get("source_id"),
                            "content": documents[idx],
                        }
                        pub_date = m.get("pub_date")
                        if isinstance(pub_date, str):
                            item["date"] = pub_date[:10]
                        doc_map[rid] = item
                    except (ValueError, IndexError):
                        continue

            # Sort by RRF score
            sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)

            self.ctx.trace_file(
                "search/hybrid_search_fusion.json",
                {
                    "query": query,
                    "vector_count": len(v_ids[0]) if (v_ids and v_ids[0]) else 0,
                    "bm25_count": len(bm25_hits),
                    "fused_count": len(sorted_ids),
                    "top_scores": {rid: scores[rid] for rid in sorted_ids[:10]},
                },
            )

            output = []
            for rid in sorted_ids[:12]:
                output.append(doc_map[rid])

            return json.dumps(output, ensure_ascii=False, indent=2)

        except Exception as e:
            logger.exception("Search evidence failed")
            return f"Error: Fetch failed: {str(e)}"

    async def fetch_content(self, source_id: str) -> str:
        """
        Fetch full content for a document or news item.
        """
        try:
            if source_id.startswith("doc:"):
                doc_id_str = source_id.split(":")[1]
                doc_id = int(doc_id_str)
                semantic_data = await load_artifact(self.db, doc_id, SemanticArtifactPipeline)
                if not semantic_data:
                    return f"Error: Document {doc_id} not found or semantic artifact missing."

                # Combine all passages for full content
                passages_text = []
                for p in semantic_data.passages:
                    passages_text.append(f"## {p.title}\n\n{p.retrieval_text}")

                return "\n\n".join(passages_text)

            elif source_id.startswith("news:"):
                news_id_str = source_id.split(":")[1]
                news_id = int(news_id_str)

                stmt = select(News).where(News.news_id == news_id)
                result = await self.db.execute(stmt)
                news = result.scalar_one_or_none()

                if not news:
                    return f"Error: News {news_id} not found."

                if news.content:
                    return news.content

                # Fetch and parse
                html_text = await fetch_page_with_proxy(news.link)
                content = parse_naver_news(html_text)

                # Update DB
                news.content = content
                news.fetched_at = datetime.now()
                await self.db.flush([news])

                return content

            else:
                return f"Error: Unknown source_id format '{source_id}'"

        except Exception as e:
            logger.exception("Fetch content failed")
            return f"Error: Fetch failed: {str(e)}"

    def get_tool_definitions(self) -> List[Dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_evidence",
                    "description": "Search for relevant evidence (news or document passages) based on a query. Returns snippets with source_id and date (for news items).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query (e.g. 'recent earnings growth', 'competitor analysis')",
                            },
                        },
                        "required": ["query"],
                        "additionalProperties": False,
                    },
                    "strict": True,
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "fetch_content",
                    "description": "Fetch the full content of a source using its source_id (e.g. 'doc:123', 'news:456'). Use this when you find a relevant snippet in search_evidence and need more detail.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "source_id": {
                                "type": "string",
                                "description": "The source_id to fetch content for.",
                            },
                        },
                        "required": ["source_id"],
                        "additionalProperties": False,
                    },
                    "strict": True,
                },
            },
        ]
