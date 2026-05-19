import asyncio
import os
import tempfile
from uuid import UUID

from llm2doc.context.write import WriteContext
from llm2doc.repository.chat import save_chat_artifacts
from llm2doc.repository.file import create_file
from llm2doc.template._template_1 import Template1Data


async def export_hwp_and_pdf(ctx: WriteContext, template_id: int, data: Template1Data) -> tuple[UUID, UUID]:
    if template_id != 1:
        raise ValueError("only template_id=1 is supported")

    with tempfile.TemporaryDirectory(prefix=f"llm2doc-chat-{ctx.chat_id}-") as temp_dir:
        hwp_path = os.path.join(temp_dir, "output.hwp")
        pdf_path = os.path.join(temp_dir, "output.pdf")

        def fill_outputs():
            from llm2doc.template._fill import fill_template

            fill_template([hwp_path, pdf_path], template_id, data)

        await asyncio.to_thread(fill_outputs)

        with open(hwp_path, "rb") as hwp_file, open(pdf_path, "rb") as pdf_file:
            async with ctx.pipeline_ctx.with_db() as db:
                hwp_entity = await create_file(db, hwp_file, mime_type="application/x-hwp")
                pdf_entity = await create_file(db, pdf_file, mime_type="application/pdf")
                await save_chat_artifacts(db, ctx.chat_id, hwp_entity.file_id, pdf_entity.file_id)

        return hwp_entity.file_id, pdf_entity.file_id
