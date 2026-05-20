import logging
from beartype import beartype
from llm2doc.context.write import WriteContext
from llm2doc.document.orchestrator import run_orchestrator

logger = logging.getLogger(__name__)


@beartype
async def create_document(
    ctx: WriteContext,
    query: str | None,
):
    """
    Main entry point for document generation.
    Delegates all orchestration logic to the document domain orchestrator.
    """
    await run_orchestrator(ctx, query)
