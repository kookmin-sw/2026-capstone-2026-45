import logging
import re
import os
import asyncio
from typing import List, Tuple, Dict, Literal
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession
from openai import AsyncOpenAI

from llm2doc.context.write import WriteContext
from llm2doc.document.step_write import REGEX_CITE, StepWriteReport
from llm2doc.document.template1 import ReportBodySection
from llm2doc.document.tools import ResearcherTools
from llm2doc.repository.chat import append_chat_message, MessageDepth
from llm2doc.util import parse_json_from_llm

logger = logging.getLogger(__name__)

Severity = Literal["GOOD", "WARN", "CRITICAL"]


class JudgeResponse(BaseModel):
    reason: str = Field(description="The reason for the assigned severity.")
    severity: Severity = Field(description="The severity level of the hallucination.")


class ValidationResult(BaseModel):
    severity: Severity
    chunk_text: str
    reason: str


JUDGE_SYSTEM_PROMPT = """
You are a rigorous fact-checker for financial reports.
Your task is to verify if a given sentence (chunk) is supported by the provided source text.
Take extra care on verifing numbers and claims.

Ranking criteria:
- GOOD: The sentence is fully supported by the source text.
- WARN: The sentence is mostly supported, but contains minor embellishments, or lacks important detail present in the source.
- CRITICAL: The sentence contains information not found in the source, contradicts the source, or makes significant claims that are unsupported.

Output ONLY a JSON object with following structure:
{
    "reason": "...",
    "severity": "GOOD" | "WARN" | "CRITICAL"
}

Note that reason must come before than severty.
""".strip()


JUDGE_USER_PROMPT = """
# Sentence to Verify
{chunk_text}

# Source Text
{source_text}
""".strip()


def chunk_text_by_citation(text: str) -> List[Tuple[str, List[str]]]:
    chunks = []
    last_end = 0
    cites = list(re.finditer(REGEX_CITE, text))

    i = 0
    while i < len(cites):
        cite = cites[i]
        text_before = text[last_end : cite.start()].strip()

        # Collect this citation and any immediately following ones
        current_source_ids = [cite.group(1)]
        j = i + 1
        while j < len(cites) and cites[j].start() == cites[j - 1].end():
            current_source_ids.append(cites[j].group(1))
            j += 1

        if text_before:
            chunks.append((text_before, current_source_ids))

        last_end = cites[j - 1].end()
        i = j

    return chunks


async def validate_hallucinations(
    ctx: WriteContext,
    db: AsyncSession,
    writer: StepWriteReport,
    tools: ResearcherTools,
    title: str,
    body_sections: List[ReportBodySection],
) -> bool:
    """
    Validates the generated report for hallucinations using an LLM-as-judge.
    Returns True if valid, False if a critical hallucination is detected (requiring retry).
    """
    await ctx.append_trace({"type": "validation_started", "component": "validate_hallucinations"})

    client = AsyncOpenAI(
        api_key=os.environ["OPENAI_LITE_API_KEY"],
        base_url=os.environ.get("OPENAI_LITE_BASE_URL"),
    )
    model = os.environ["OPENAI_LITE_MODEL"]

    source_cache: Dict[str, str] = {}

    async def get_source_text(source_ids: List[str]) -> str:
        texts = []
        for i, sid in enumerate(source_ids):
            if sid not in source_cache:
                source_cache[sid] = await tools.fetch_content(sid)
            texts.append(f"## Source #{i + 1}\n{source_cache[sid]}")
        return "\n\n".join(texts)

    all_chunks: List[Tuple[str, List[str]]] = []
    # Collect all chunks from title and sections
    all_chunks.extend(chunk_text_by_citation(title))
    for section in body_sections:
        all_chunks.extend(chunk_text_by_citation(section.heading))
        all_chunks.extend(chunk_text_by_citation(section.content))

    if not all_chunks:
        logger.info("No chunks with citations found to validate.")
        return True

    results = []

    # We can run these in parallel, but to be safe and avoid rate limits, maybe batch them.
    # For now, let's do them concurrently.
    async def check_chunk(idx: int, chunk_text: str, source_ids: List[str]) -> ValidationResult:
        source_text = await get_source_text(source_ids)

        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": JUDGE_USER_PROMPT.format(source_text=source_text, chunk_text=chunk_text)},
            ],
            response_format={"type": "json_object"},
        )

        message = response.choices[0].message
        ctx.trace_file(
            f"llm/judge_turn_{writer.message_turn}_chunk_{idx}_response.json", message.model_dump(mode="json")
        )

        judge_res = parse_json_from_llm(message.content or "{}", JudgeResponse)
        return ValidationResult(severity=judge_res.severity, chunk_text=chunk_text, reason=judge_res.reason)

    tasks = [check_chunk(idx, text, ids) for idx, (text, ids) in enumerate(all_chunks)]
    results: List[ValidationResult] = list(await asyncio.gather(*tasks))

    warns = [r for r in results if r.severity == "WARN"]
    criticals = [r for r in results if r.severity == "CRITICAL"]

    if warns:
        await ctx.append_trace({"type": "validation_warning", "warnings": [r.model_dump(mode="json") for r in warns]})

    if criticals:
        hallucinated_sentences = [r.chunk_text for r in criticals]
        rewrite_instruction = "Hallucination detected in following sentences. Rewrite them:\n" + "\n".join(
            f"- Sentence: {r.chunk_text}\n  Reason: {r.reason}" for r in criticals
        )

        writer.messages.append({"role": "user", "content": rewrite_instruction})

        await ctx.append_trace(
            {
                "type": f"validation_critical_{writer.message_turn}",
                "criticals": [r.model_dump(mode="json") for r in criticals],
            }
        )
        logger.warning(f"Critical hallucinations detected: {hallucinated_sentences}")
        return False

    if warns:
        warn_msg = "주의: 작성된 내용 중 일부가 출처와 정확히 일치하지 않을 수 있습니다. 수동 확인을 권장합니다."
        await append_chat_message(db, ctx.chat_id, MessageDepth.ASSISTANT, warn_msg)

    return True
