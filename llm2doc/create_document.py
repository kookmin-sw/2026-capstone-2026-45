import os
import re
import json
import asyncio
import time
import tempfile
from pathlib import Path
from pydantic import BaseModel
from PIL import Image
from openai import AsyncOpenAI
from beartype import beartype
from bs4 import BeautifulSoup
from typing import Sequence, Any, cast


from llm2doc.artifact.ocr import OCRArtifact, OCRArtifactPipeline
from llm2doc.artifact.style import StyleArtifact, StyleArtifactPipeline
from llm2doc.artifact.semantic import SemanticArtifact, SemanticArtifactPipeline
from llm2doc.artifact.run import build_artifact, get_or_build_artifact
from llm2doc.context.write import WriteContext
from llm2doc.entity.message import MessageDepth
from llm2doc.render_image import render_document, render_page, RenderedPage
from llm2doc.tool_fetch_source_document import ToolFetchSourceDocument
from llm2doc.tool_search_source_document import ToolSearchSourceDocument
from llm2doc.repository.document import load_document, load_document_image_all
from llm2doc.repository.file import get_file_path, create_file
from llm2doc.repository.chat import save_chat_artifacts, save_rendered_document
from llm2doc.template._fill import fill_template
from llm2doc.template._template_1 import EXAMPLE_1


PROMPT_WRITE = """
You are an automated document writer.

# Task
You will be given a user query, a set of source documents, and a target document.

You have to write in the style and layout of the target document, but with materials from the source documents, respecting the user query.
In other words, keep the positions (divs) and structure of the target, but populate with source content.
You should follow the narrative flow of the target document.

Depending on the user query and/or style and layout of the target document, some of these source documents might be useless.
Use the language of target document, unless the user query says otherwise.

Source document is not present on this query directly, so use `search_source_document` tool to discover first-stage candidates.
The query should be in natural language. (e.g. "What best describes the document?")
The search tool returns candidate blocks, not final evidence. Use those candidates to decide which document/page to inspect next.

Once discovered, source document can be fetched using `fetch_source_document` tool.

## Tips
* NEVER fabricate a new information on your own. Everything MUST be from the source document.
* Strictly preserve the micro-formatting of the target block you are filling.
  * Examples:
  * If the target block is a continuous text paragraph, write a continuous text paragraph.
  * If the target is a bulleted list, write a bulleted list.
  * If the source is a paragraph but the target is a table, you must extract the data into a table.
  * Match the tone (말투) of the target block. For instance, do not modify "-음." into "-입니다." or vise versa.
* The goal is to fill the same amount of 'real estate' on each block. Use the target as a template for length, but don't feel obligated to hit an exact line count if the flow is better slightly shorter or longer.
* Match the logical progression and rhetorical purpose of the target document. Keep the argument structure (e.g., Claim -> Evidence -> Summary) of the target.
* Because both source and target are processed with OCR, it may contain typos or inconsistent line breaks. Try to mitigate them.
* Understand that *contents* of the target document has nothing to do with what needs to be written. They are solely for style reference.

## Tools
When using search tool, use natural language to query. For instance, "What is lorem ipsum?" is better than "loerm ipsum origin root description".

Think again after each tool call, and especially before you write your final answer.

# Input format
The user query decides what the user wants.
This can be vague, and if so, you need to figure out what to write given the documents.

*Source* documents are what the user gave us as the source materials. Each source document will have a unique identifier (e.g., id="1").
You need to decide if each source documents are relevant to the user query individually.

# Output format
Write the new document as a single HTML-ish document, in same style and layout of *target* document.
You may use images present in any (source or target) document.
Wrap the output in <document id="output">...</document> tag just like the target document. The attribute `id` on div will be used to map them. Strictly keep the `output-page-x-block-y` format.
You can omit an div if you want to reuse what's in the source document. Reusing is resource-friendly, so try to reuse blocks whenever possible (as long as it doesn't affect the task).

Do not add any filler text, or they will be treated as part of the document you wrote.

## Hydration
In order to render each element, they will *individually* will go into hydration process.
1. The div is wrapped with a body tag to form full HTML document.
2. font-size of html tag is set to that of target document, so that 1rem = font size in target document.
3. The body size is set to appropriate pixel.
4. The div is set to have take full height and width.

Therefore, you should style the element to best match the target document.
Use inline style attribute. Tailwind does NOT work.
Examples include:
* Setting color of the text.
* 'text-align' to center the text.
* Flexbox to vertically center the text or table.

# Actual input
Now this is the end of the guide.
Here is the actual input. Each input is wrapped inside <document>...</document> tag.

Each div block is positioned on the page via attribute `data-bbox`. It has format of [xmin, ymin, xmax, ymax] in 0-1000 relative scale. Each page has independent coordinates.

## Stylesheet
While the text below is not a complete HTML document (and should be not treated as such), here is the basic stylesheet for the document.

```css
document > page > div {{
  position: absolute;  /* Position and size is derived from the attribute `data-bbox` */
}}

document > page > div > p {{
  white-space: pre-wrap;
}}

table {{
  width: 100%;
}}
```

## User query
<query>
{query}
</query>

## Target document
{target}
"""

# target-page-1-block-1
REGEX_DIV_ID = re.compile(r"^(?:target-|output-)?page-([0-9]+)-block-([0-9]+)$")
REGEX_DOCUMENT_BLOCK = re.compile(r"<document\b[^>]*>.*?</document>", re.IGNORECASE | re.DOTALL)
REGEX_PAGE_BLOCK = re.compile(r"<page\b[^>]*>.*?</page>", re.IGNORECASE | re.DOTALL)
REGEX_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)

PROMPT_ANALYZE_TRACE = """
You have finished collecting evidence and are about to write the final document.

Output only a single JSON object. Do not use markdown fences.
Use exactly these top-level keys:
- query: string
- user_intent: string
- source_documents: array of {{document_id: string, used: boolean, reason: string}}
- evidence: array of {{document_id: string, page_id: integer, block_id: string, matched_via: array of strings, used_for: string, why_selected: string}}
- writing_strategy: array of strings
- uncertainties: array of strings

Rules:
- Use only information that appeared in search results or fetched source pages.
- Use exact document_id/page_id/block_id values when available.
- matched_via must include every retrieval channel that actually contributed.
- matched_via may contain only "semantic", "bm25", "entity", "block", "window", or "section".
- If you are uncertain, record it under uncertainties instead of inventing details.
- Include every provided source document in source_documents, even if it was not used.

Available source documents:
{source_documents}
""".strip()

PROMPT_FINAL_DOCUMENT = (
    "You have finished tool use. Now output only the final document as a single "
    '<document id="output">...</document> block. '
    "Do not call more tools. Do not add explanations, markdown fences, "
    "or any text before or after the document."
)

PROMPT_FINAL_DOCUMENT_RETRY = (
    "Your previous reply did not contain a valid <document>...</document> block. "
    'Output only the final document as a single <document id="output">...</document> block. '
    'The response must start with <document id="output"> and end with </document>. '
    "If you currently have only <page> blocks, wrap them in the required <document> block yourself. "
    "Do not call more tools. Do not add explanations, markdown fences, or any extra text."
)


def pydantic_encoder(obj):
    """Pydantic 모델을 debug JSON 파일로 저장할 수 있게 변환한다."""
    if isinstance(obj, BaseModel):
        return obj.model_dump()  # converts the model to a standard dict
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def extract_document_block(text: str) -> str | None:
    """응답 텍스트 안에서 가장 먼저 등장한 `<document>` 블록을 추출한다."""
    match = REGEX_DOCUMENT_BLOCK.search(text)
    if match is None:
        json_payload = extract_json_object(text)
        if isinstance(json_payload, dict):
            for key in ("document", "output", "content", "html"):
                candidate = json_payload.get(key)
                if isinstance(candidate, str) and candidate.strip():
                    extracted = extract_document_block(candidate)
                    if extracted is not None:
                        return extracted

        soup = BeautifulSoup(text, "lxml")
        document = soup.find("document")
        if document is not None:
            return str(document)

        pages = soup.find_all("page")
        if pages:
            page_html = "\n".join(str(page) for page in pages)
            return f'<document id="output">\n{page_html}\n</document>'

        page_matches = REGEX_PAGE_BLOCK.findall(text)
        if page_matches:
            return '<document id="output">\n' + "\n".join(page_matches) + "\n</document>"

        return None
    return match.group(0)


def response_to_jsonable(response: Any) -> Any:
    try:
        return json.loads(response.model_dump_json())
    except Exception:
        return {"output_text": getattr(response, "output_text", "")}


def extract_response_text(response: Any) -> str:
    """Extracts the actual text content from the Response object, handling reasoning blocks properly."""
    try:
        if hasattr(response, "choices") and len(response.choices) > 0:
            content = response.choices[0].message.content
            if content:
                return content.strip()
    except Exception:
        pass

    try:
        parts = []
        if hasattr(response, "output") and isinstance(response.output, list):
            for item in response.output:
                if getattr(item, "type", "") == "message" and getattr(item, "content", None) is not None:
                    for c in item.content:
                        if getattr(c, "type", "") == "output_text" and getattr(c, "text", None) is not None:
                            parts.append(c.text)

        text = "".join(parts).strip()
        if text:
            return text
    except Exception:
        pass

    return getattr(response, "output_text", "").strip()


def extract_json_object(text: str) -> dict[str, Any] | None:
    stripped = text.strip()
    fence_match = REGEX_JSON_FENCE.fullmatch(stripped)
    if fence_match is not None:
        stripped = fence_match.group(1).strip()

    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for index, char in enumerate(stripped):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(stripped[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed

    return None


def _coerce_str(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if value is None:
        return ""
    return str(value).strip()


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return False


def _coerce_int(value: Any) -> int:
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return 0
    return 0


def _coerce_str_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    result = [_coerce_str(item) for item in value]
    return [item for item in result if item]


def _normalize_matched_via(value: Any) -> list[str]:
    if isinstance(value, str):
        values = [_coerce_str(value)]
    else:
        values = _coerce_str_list(value)

    deduped: list[str] = []
    seen: set[str] = set()
    for item in values:
        if not item or item in seen:
            continue
        seen.add(item)
        deduped.append(item)
    return deduped


def normalize_analysis_payload(
    payload: dict[str, Any] | None,
    *,
    query: str,
    source_doc_ids: Sequence[str],
) -> dict[str, Any]:
    payload = payload or {}

    parsed_source_documents: dict[str, dict[str, Any]] = {}
    for item in payload.get("source_documents", []):
        if not isinstance(item, dict):
            continue
        document_id = _coerce_str(item.get("document_id"))
        if not document_id:
            continue
        parsed_source_documents[document_id] = {
            "document_id": document_id,
            "used": _coerce_bool(item.get("used")),
            "reason": _coerce_str(item.get("reason")),
        }

    source_documents: list[dict[str, Any]] = []
    for document_id in source_doc_ids:
        source_documents.append(
            parsed_source_documents.get(
                document_id,
                {
                    "document_id": document_id,
                    "used": False,
                    "reason": "",
                },
            )
        )

    evidence: list[dict[str, Any]] = []
    for item in payload.get("evidence", []):
        if not isinstance(item, dict):
            continue
        document_id = _coerce_str(item.get("document_id"))
        block_id = _coerce_str(item.get("block_id"))
        if not document_id or not block_id:
            continue
        evidence.append(
            {
                "document_id": document_id,
                "page_id": _coerce_int(item.get("page_id")),
                "block_id": block_id,
                "matched_via": _normalize_matched_via(item.get("matched_via")),
                "used_for": _coerce_str(item.get("used_for")),
                "why_selected": _coerce_str(item.get("why_selected")),
            }
        )

    return {
        "query": _coerce_str(payload.get("query")) or query,
        "user_intent": _coerce_str(payload.get("user_intent")),
        "source_documents": source_documents,
        "evidence": evidence,
        "writing_strategy": _coerce_str_list(payload.get("writing_strategy")),
        "uncertainties": _coerce_str_list(payload.get("uncertainties")),
    }


async def maybe_generate_analysis(
    ctx: WriteContext,
    client: AsyncOpenAI,
    input_items: list[Any],
    query: str,
    *,
    component: str,
) -> dict[str, Any] | None:
    await ctx.append_trace(
        {
            "type": "analysis_requested",
            "component": component,
            "source_documents": ctx.source_doc_ids,
        }
    )
    analysis_prompt = PROMPT_ANALYZE_TRACE.format(source_documents=", ".join([str(x) for x in ctx.source_doc_ids]))
    response = await client.chat.completions.create(
        model=os.environ["OPENAI_MODEL"],
        messages=input_items
        + [
            {
                "role": "user",
                "content": analysis_prompt,
            }
        ],
    )
    await ctx.append_log("analysis_response", response.model_dump_json())
    ctx.trace_file("llm/analysis_response.json", response_to_jsonable(response))
    await ctx.append_log(
        "llm/analysis_response.json", file=json.dumps(response_to_jsonable(response), ensure_ascii=False, indent=2)
    )

    analysis = normalize_analysis_payload(
        extract_json_object(extract_response_text(response)),
        query=query,
        source_doc_ids=[str(x) for x in ctx.source_doc_ids],
    )
    ctx.trace_file("output/generation_notes.json", analysis)
    await ctx.append_log("analysis.json", file=json.dumps(analysis, ensure_ascii=False, indent=2))
    await ctx.append_trace(
        {
            "type": "analysis_saved",
            "component": component,
            "source_document_count": len(analysis["source_documents"]),
            "evidence_count": len(analysis["evidence"]),
        }
    )
    return analysis


async def request_final_document(
    ctx: WriteContext,
    client: AsyncOpenAI,
    input_items: list[Any],
    *,
    component: str,
) -> str:
    final_input: list[Any] = list(input_items)
    prompt_text = PROMPT_FINAL_DOCUMENT
    last_output_text = ""

    for attempt in range(1, 6):
        await ctx.append_trace({"type": "final_document_requested", "component": component, "attempt": attempt})
        final_input.append(
            {
                "role": "user",
                "content": prompt_text,
            }
        )
        response = await client.chat.completions.create(
            model=os.environ["OPENAI_MODEL"],
            messages=final_input,
        )
        response_payload = response_to_jsonable(response)
        ctx.trace_file(f"llm/final_document_response_attempt_{attempt:03d}.json", response_payload)
        ctx.trace_file("llm/final_document_response.json", response_payload)
        await ctx.append_log(
            "llm/final_document_response.json",
            file=json.dumps(response_payload, ensure_ascii=False, indent=2),
        )

        output_text = extract_response_text(response)
        last_output_text = output_text
        ctx.trace_file("output/final_document_response.html", output_text)
        await ctx.append_log("write_output", file=output_text)

        extracted_document = extract_document_block(output_text)
        if extracted_document is not None:
            await ctx.append_trace(
                {
                    "type": "final_document_saved",
                    "component": component,
                    "attempt": attempt,
                    "chars": len(extracted_document),
                }
            )
            return extracted_document

        await ctx.append_trace(
            {
                "type": "final_document_invalid",
                "component": component,
                "attempt": attempt,
                "preview": output_text[:500],
            }
        )
        final_input.append(response.choices[0].message.model_dump(exclude_unset=True))
        prompt_text = PROMPT_FINAL_DOCUMENT_RETRY

    await ctx.append_log("write_output", file=last_output_text)
    raise RuntimeError("LLM did not return a valid <document> block after retries.")


@beartype
async def write_document(
    ctx: WriteContext,
    client: AsyncOpenAI,
    query: str,
    src_docs: Sequence[OCRArtifact],
    target_doc: OCRArtifact,
    *,
    semantic_artifacts: Sequence[SemanticArtifact | None] | None = None,
    source_doc_infos: Sequence[dict[str, Any]] | None = None,
    component: str,
) -> str:
    """LLM과 도구 호출 루프를 돌며 최종 문서 블록을 생성한다."""
    imagine_prompt = PROMPT_WRITE.strip().format(
        query=query.strip().replace("&", "&amp;").replace("<", "&gt;").replace(">", "&lt;"),
        target=target_doc.to_sturctured_html(doc_id="target"),
    )

    await ctx.append_log("imagine_prompt", file=imagine_prompt)

    # 모델이 사용할 수 있는 도구는 "원문 검색"과 "특정 페이지 조회" 두 종류다.
    tools: list[Any] = [
        ToolFetchSourceDocument(src_docs, ctx=ctx, source_doc_infos=source_doc_infos),
        ToolSearchSourceDocument(
            src_docs,
            client=client,
            ctx=ctx,
            semantic_artifacts=semantic_artifacts,
        ),
    ]

    fulfiled_tool_calls: set[str] = set()

    input: list[Any] = [
        {
            "role": "user",
            "content": imagine_prompt,
        }
    ]
    loop_idx = 0

    while True:
        loop_idx += 1
        ctx.trace_file(f"llm/tool_loop_request_{loop_idx:03d}.json", input)
        await ctx.append_log("llm_api_response", json.dumps(input, ensure_ascii=False, indent=2))

        response = await client.chat.completions.create(
            model=os.environ["OPENAI_MODEL"],
            messages=input,
            tools=[x.description for x in tools],
            tool_choice="auto",
        )

        ctx.trace_file(f"llm/tool_loop_response_{loop_idx:03d}.json", response_to_jsonable(response))
        await ctx.append_log("llm_api_response", response.model_dump_json())

        message = response.choices[0].message
        reasoning = getattr(message, "reasoning_content", None)
        if reasoning:
            await ctx.append_message(MessageDepth.REASONING, reasoning)

        input.append(message.model_dump(exclude_unset=True))

        tool_calls = message.tool_calls or []
        pending_calls = [tc for tc in tool_calls if tc.id not in fulfiled_tool_calls]

        if not pending_calls:
            break

        # 모델이 요청한 도구를 실제 파이썬 객체에 매핑해 실행한다.
        for tool_call in pending_calls:
            if tool_call.type != "function":
                continue
            
            await ctx.append_trace(
                {
                    "type": "tool_requested",
                    "component": component,
                    "tool": tool_call.function.name,
                    "call_id": tool_call.id,
                    "arguments": tool_call.function.arguments,
                }
            )
            found = False
            for tool in tools:
                if tool_call.function.name == tool.description["function"]["name"]:
                    found = True
                    break

            fulfiled_tool_calls.add(tool_call.id)

            tool_started = time.perf_counter()
            if found:
                raw_result = await tool.invoke(tool_call.function.arguments, tool_call.id)
                content = raw_result.get("output", "") if isinstance(raw_result, dict) else str(raw_result)
                result = {
                    "role": "tool",
                    "content": content,
                    "tool_call_id": tool_call.id,
                }
                input.append(result)
            else:
                result = {
                    "role": "tool",
                    "content": "Error: No such tool found.",
                    "tool_call_id": tool_call.id,
                }
                input.append(result)
            tool_duration_ms = (time.perf_counter() - tool_started) * 1000

            await ctx.append_message(
                MessageDepth.TOOL_CALL,
                json.dumps({"arguments": tool_call.function.arguments, "output": result}, ensure_ascii=False),
            )

            await ctx.append_trace(
                {
                    "type": "tool_result",
                    "component": component,
                    "tool": tool_call.function.name,
                    "call_id": tool_call.id,
                    "duration_ms": tool_duration_ms,
                    "output_preview": str(result.get("content", ""))[:500],
                }
            )

    await maybe_generate_analysis(
        ctx,
        client,
        input,
        query,
        component=component,
    )
    final_document_text = await request_final_document(
        ctx,
        client,
        input,
        component=component,
    )

    await ctx.append_log(
        "debug_write_input", file=json.dumps(input, ensure_ascii=False, indent=2, default=pydantic_encoder)
    )
    await ctx.append_log("debug_write_output", file=final_document_text)

    print("Generation finished successfully.")

    return final_document_text


async def create_document(
    ctx: WriteContext,
    query: str | None,
):
    """문서 생성부터 결과 HWP/PDF 저장까지 수행한다."""
    run_started = time.perf_counter()
    if query is None:
        query = "소스 문서 내용을 기반으로 작성해줘."

    await ctx.append_message(MessageDepth.USER, query, is_markdown=True)

    await ctx.append_trace(
        {
            "type": "run_started",
            "component": "create_document",
            "query": query,
            "template_id": ctx.template_id,
        }
    )

    # 1. Data Source: Use hardcoded EXAMPLE_1 for now
    data = EXAMPLE_1

    # 2. HWP Filling & 3. PDF Conversion
    async with ctx.trace_step("generation", "generate_artifacts"):
        with tempfile.TemporaryDirectory() as tmp_dir:
            hwp_path = os.path.join(tmp_dir, "output.hwp")
            pdf_path = os.path.join(tmp_dir, "output.pdf")

            # fill_template currently uses data/template_1.hwp hardcoded
            # It can take a list of paths to save as
            await asyncio.to_thread(fill_template, [hwp_path, pdf_path], ctx.template_id, data)

            # 4. Artifact Persistence
            async with ctx.pipeline_ctx.with_db() as db:

                def open_file(p):
                    return open(p, "rb")

                hwp_file_io = await asyncio.to_thread(open_file, hwp_path)
                pdf_file_io = await asyncio.to_thread(open_file, pdf_path)

                try:
                    hwp_file = await create_file(
                        db, hwp_file_io, mime_type="application/x-hwp", extension=".hwp"
                    )
                    pdf_file = await create_file(
                        db, pdf_file_io, mime_type="application/pdf", extension=".pdf"
                    )

                    await save_chat_artifacts(db, ctx.chat_id, hwp_file.file_id, pdf_file.file_id)
                finally:
                    hwp_file_io.close()
                    pdf_file_io.close()

    total_duration_ms = (time.perf_counter() - run_started) * 1000
    if ctx.tracer is not None:
        ctx.tracer.update_summary(
            status="completed",
            completed_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            total_duration_ms=total_duration_ms,
        )
    await ctx.append_trace(
        {
            "type": "run_completed",
            "component": "create_document",
            "duration_ms": total_duration_ms,
            "template_id": ctx.template_id,
        }
    )
