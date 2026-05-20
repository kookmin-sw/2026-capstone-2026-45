import logging
from sqlalchemy import select
from llm2doc.context.write import WriteContext
from llm2doc.entity.message import Message, MessageDepth
from llm2doc.entity.chat import ChatStatus
from llm2doc.company_detection import detect_company, MessageDict
from llm2doc.repository.stock import search_stock
from llm2doc.repository.chat import (
    update_chat_stock_ticker,
    append_chat_message,
)

logger = logging.getLogger(__name__)


async def step_resolve_company_for_chat(ctx: WriteContext, query: str | None, status: ChatStatus) -> ChatStatus:
    """
    Analyzes history and query to identify the target company (ticker).
    Updates chat status and UI messages accordingly.
    """
    await ctx.append_trace(
        {
            "type": "extracting_company_info",
            "component": "step_select_company",
            "query": query,
            "status": status.name,
        }
    )

    # Load history (last 10 messages)
    history: list[MessageDict] = []
    async with ctx.pipeline_ctx.with_db() as db:
        stmt = (
            select(Message)
            .where(
                Message.chat_id == ctx.chat_id,
                Message.depth < MessageDepth.THRESHOLD_VISIBLE_DEFAULT,
            )
            .order_by(Message.message_id.desc())
            .limit(10)
        )
        result = await db.execute(stmt)
        msgs = list(result.scalars().all())
        msgs.reverse()
        for m in msgs:
            role = "user" if m.depth == MessageDepth.USER else "assistant"
            history.append({"role": role, "content": m.content_text})

    info = await detect_company(query or "", history=history)

    ctx.trace_file(
        "output/company_detection.json",
        {
            "query": query,
            "detected": info.model_dump(mode="json"),
            "history_count": len(history),
        },
    )

    await ctx.append_trace(
        {
            "type": "company_detection_result",
            "component": "step_select_company",
            "detected_name": info.company_name,
            "detected_ticker": info.ticker,
        }
    )

    async with ctx.pipeline_ctx.with_db() as db:
        if info.company_name or info.ticker:
            stocks = await search_stock(db, name=info.company_name, ticker=info.ticker)

            await ctx.append_trace(
                {
                    "type": "stock_search_result",
                    "component": "step_select_company",
                    "match_count": len(stocks),
                }
            )

            if len(stocks) == 1:
                stock = stocks[0]
                await update_chat_stock_ticker(db, ctx.chat_id, stock.stock_ticker)
                await append_chat_message(
                    db,
                    ctx.chat_id,
                    MessageDepth.ASSISTANT,
                    f"기업 {stock.stock_name} ({stock.stock_ticker})에 대해 리포트를 작성할게요.",
                )
                return ChatStatus.GENERATING_REPORT
            elif len(stocks) > 1:
                # Multiple matches
                candidate_list = "\n".join(
                    [f"{i + 1}. {s.stock_name} ({s.stock_ticker})" for i, s in enumerate(stocks)]
                )
                await append_chat_message(
                    db,
                    ctx.chat_id,
                    MessageDepth.ASSISTANT,
                    f"여러 개의 기업이 검색되었습니다. 하나를 선택해주세요:\n{candidate_list}",
                )
                return ChatStatus.AWAITING_USER_INPUT_COMPANY
            else:
                # 0 matches
                await append_chat_message(
                    db,
                    ctx.chat_id,
                    MessageDepth.ASSISTANT,
                    "검색된 기업이 없습니다. 기업명이나 종목코드를 정확히 입력해주세요.",
                )
                return ChatStatus.AWAITING_USER_INPUT_COMPANY
        else:
            # No info found: wait for user input
            await append_chat_message(
                db,
                ctx.chat_id,
                MessageDepth.ASSISTANT,
                "기업명/종목코드를 감지할 수 없어요. 다시 입력해주세요.",
            )
            return ChatStatus.AWAITING_USER_INPUT_COMPANY
