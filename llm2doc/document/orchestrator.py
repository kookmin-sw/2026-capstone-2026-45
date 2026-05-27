import logging
import asyncio
import tempfile
import os
import fitz

from llm2doc.context.write import WriteContext
from llm2doc.crawl_news import search_naver_news
from llm2doc.document.collector import Template1Collector
from llm2doc.document.evidence import EvidenceManager
from llm2doc.document.step_select_company import step_resolve_company_for_chat
from llm2doc.document.step_write import StepWriteReport, REGEX_CITE
from llm2doc.document.step_validate import validate_hallucinations
from llm2doc.document.tools import ResearcherTools
from llm2doc.document.template1 import ReportBodySection
from llm2doc.document.fill_template import fill_template
from llm2doc.entity.chat import Chat, ChatStatus
from llm2doc.repository.chat import append_chat_message, save_chat_artifacts, update_chat_status, MessageDepth
from llm2doc.repository.news import add_news_meta
from llm2doc.repository.file import create_file
from llm2doc.util import validate_type

logger = logging.getLogger(__name__)


async def run_orchestrator(ctx: WriteContext, query: str):
    """
    Main entry point for document orchestration.
    Dispatches steps based on current chat status.
    """
    async with ctx.pipeline_ctx.with_db() as db:
        chat = await db.get(Chat, ctx.chat_id)
        if not chat:
            return
        status = ChatStatus(chat.status)

    if status in (ChatStatus.EXTRACTING_COMPANY_INFO, ChatStatus.AWAITING_USER_INPUT_COMPANY):
        new_status = await step_resolve_company_for_chat(ctx, query, status)
        async with ctx.pipeline_ctx.with_db() as db:
            await update_chat_status(db, ctx.chat_id, new_status)
            await db.commit()
        status = new_status

    if status == ChatStatus.GENERATING_REPORT:
        # Fetch Ticker again (it might have been updated in the previous step)
        async with ctx.pipeline_ctx.with_db() as db:
            chat = await db.get(Chat, ctx.chat_id)
            if chat is None or chat.stock_ticker is None:
                raise ValueError(f"stock_ticker missing for chat {ctx.chat_id}")
            stock_ticker = chat.stock_ticker

        if ctx.template_id == 1:
            await step_run_template1_pipeline(ctx, stock_ticker, query)
        else:
            # Future templates can be added here
            logger.warning(f"No pipeline implemented for template_id={ctx.template_id}")


async def step_run_template1_pipeline(ctx: WriteContext, stock_ticker: str, query: str):
    """
    The full generation pipeline for Template-1 reports.
    """
    await ctx.append_trace(
        {
            "type": "run_started",
            "component": "step_run_template1_pipeline",
            "template_id": ctx.template_id,
        }
    )

    # 1. Collect Numerical Data
    await ctx.append_trace(
        {
            "type": "collecting_numerical_data",
            "component": "step_run_template1_pipeline",
            "ticker": stock_ticker,
        }
    )
    collector = Template1Collector()
    data = await asyncio.to_thread(collector.collect, stock_code=stock_ticker)
    ctx.trace_file("output/template1_data_initial.json", data.model_dump(mode="json"))
    logger.info("Numerical data collected.")

    # 2. Index Evidence
    await ctx.append_trace(
        {
            "type": "indexing_evidence_started",
            "component": "step_run_template1_pipeline",
            "doc_count": len(ctx.source_doc_ids),
        }
    )
    evidence_manager = EvidenceManager(ctx=ctx)
    async with ctx.pipeline_ctx.with_db() as db:
        await append_chat_message(
            db,
            ctx.chat_id,
            MessageDepth.ASSISTANT,
            f"{data.company.name} ({stock_ticker})에 대해 리포트를 작성할게요.",
        )

        # Index Documents
        for doc_id in ctx.source_doc_ids:
            await evidence_manager.sync_document(db, doc_id, stock_ticker)

        # Index News
        try:
            await ctx.append_trace(
                {
                    "type": "searching_news",
                    "component": "step_run_template1_pipeline",
                    "ticker": stock_ticker,
                }
            )
            news_items = await search_naver_news(query=data.company.name, limit=10000)

            await ctx.append_trace(
                {
                    "type": "indexing_news",
                    "component": "step_run_template1_pipeline",
                    "news_count": len(news_items),
                }
            )
            saved_news = []
            for item in news_items:
                news_entity = await add_news_meta(db, item)
                saved_news.append(news_entity)

            await evidence_manager.sync_news(stock_ticker, saved_news)
        except Exception as e:
            logger.warning(f"Failed to index news: {e}")

    await ctx.append_trace(
        {
            "type": "indexing_evidence_completed",
            "component": "step_run_template1_pipeline",
        }
    )

    # 3. Generate Narrative
    await ctx.append_trace(
        {
            "type": "generating_narrative",
            "component": "step_run_template1_pipeline",
        }
    )

    writer = StepWriteReport(
        ctx=ctx,
        ticker=stock_ticker,
        company_name=data.company.name,
        doc_ids=ctx.source_doc_ids,
        query=query,
    )

    for _ in range(5):
        try:
            async with ctx.pipeline_ctx.with_db() as db:
                tools = ResearcherTools(ctx, db, stock_ticker, ctx.source_doc_ids)
                title, body_sections = await writer.generate(db=db)

                # 4. Hallucination Validation
                if not await validate_hallucinations(ctx, db, writer, tools, title, body_sections):
                    continue

                # Strip citations after validation
                data.header.title = REGEX_CITE.sub("", title).strip()
                data.body_sections = [
                    ReportBodySection(
                        heading=REGEX_CITE.sub("", s.heading).strip(),
                        content=REGEX_CITE.sub("", s.content).strip(),
                    )
                    for s in body_sections
                ]
                ctx.trace_file("output/template1_data_final.json", data.model_dump(mode="json"))
        except Exception as e:
            logger.warning("Unable to generate report", exc_info=e)
            writer.clear()
            continue

        # 5. Fill Template
        await ctx.append_trace(
            {
                "type": "filling_template",
                "component": "step_run_template1_pipeline",
                "template_id": 1,
            }
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            hwp_path = os.path.join(tmp_dir, "output.hwp")
            pdf_path = os.path.join(tmp_dir, "output.pdf")

            await asyncio.to_thread(fill_template, [hwp_path, pdf_path], 1, data)

            # Persistence
            await ctx.append_trace(
                {
                    "type": "saving_artifacts",
                    "component": "step_run_template1_pipeline",
                }
            )

            if 1 < await asyncio.to_thread(count_pdf_pages, pdf_path):
                await ctx.append_trace(
                    {
                        "type": "page_overflow",
                        "component": "step_run_template1_pipeline",
                        "template_id": ctx.template_id,
                    }
                )
                writer.flag_shorter = True
                writer.clear()
                continue

            async with ctx.pipeline_ctx.with_db() as db:

                def open_file(p):
                    return open(p, "rb")

                hwp_file_io = await asyncio.to_thread(open_file, hwp_path)
                pdf_file_io = await asyncio.to_thread(open_file, pdf_path)

                try:
                    hwp_file = await create_file(db, hwp_file_io, mime_type="application/x-hwp", extension=".hwp")
                    pdf_file = await create_file(db, pdf_file_io, mime_type="application/pdf", extension=".pdf")

                    await save_chat_artifacts(db, ctx.chat_id, hwp_file.file_id, pdf_file.file_id)
                    await update_chat_status(db, ctx.chat_id, ChatStatus.COMPLETED)
                    await db.commit()
                finally:
                    hwp_file_io.close()
                    pdf_file_io.close()

        await ctx.append_trace(
            {
                "type": "run_completed",
                "component": "step_run_template1_pipeline",
                "template_id": ctx.template_id,
            }
        )

        # Successful
        return

    raise ValueError("Retry max count reached")


def count_pdf_pages(path: str):
    with fitz.open(path, filetype="PDF") as doc:
        return validate_type(doc.page_count, int)
