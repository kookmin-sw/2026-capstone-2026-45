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


from llm2doc.api_facts.pipeline import run_api_fact_pipeline
from llm2doc.artifact.ocr import OCRArtifact, OCRArtifactPipeline
from llm2doc.artifact.style import StyleArtifact, StyleArtifactPipeline
from llm2doc.artifact.semantic import SemanticArtifact, SemanticArtifactPipeline
from llm2doc.artifact.run import build_artifact, get_or_build_artifact
from llm2doc.context.write import WriteContext
from llm2doc.entity.message import Message, MessageDepth
from llm2doc.number_guard import build_number_guard_report, extract_source_evidence_text, sanitize_unsupported_numbers
from llm2doc.passage_plan import build_target_passage_prompt_context
from llm2doc.passage_visual_report import PassageVisualDocument, write_passage_visual_report
from llm2doc.entity.chat import Chat, ChatStatus
from llm2doc.render_image import render_document, render_page, RenderedPage
from llm2doc.table_retrieval import run_table_retrieval_preflight
from llm2doc.tool_fetch_source_document import ToolFetchSourceDocument
from llm2doc.tool_search_source_document import ToolSearchSourceDocument
from llm2doc.repository.document import load_document, load_document_image_all
from llm2doc.repository.file import get_file_path, create_file
from llm2doc.repository.chat import (
    save_chat_artifacts,
    update_chat_status,
    update_chat_stock_ticker,
    append_chat_message,
)
from llm2doc.template._fill import fill_template
from llm2doc.template._template_1 import EXAMPLE_1
from llm2doc.company_detection import detect_company, MessageDict
from llm2doc.repository.stock import search_stock
from sqlalchemy import select


def env_flag_enabled(name: str, default: bool = True) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off", "disabled"}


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
The search tool returns candidate passages, not final evidence. Use those candidates to decide which document/page to inspect next.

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
* Use the Target Passage Plan, when provided, as the unit for planning evidence and writing.
* Output divs are fixed-position slots. For multi-block passages, distribute text across the consecutive output blocks so each paragraph_or_meta block is visibly filled according to its target_text_chars/fill_requirement hint.
* Do not create artificial vertical gaps inside a block. Avoid empty paragraphs, repeated <br>, margin-top/padding-top, fixed heights, or flex/space-between layouts.
* Do not use target_excluded_blocks for source retrieval queries. They are still output blocks that may need to be emptied, rewritten, or kept for the new document.
* Do not blindly preserve stale target template text in excluded blocks.
* Because both source and target are processed with OCR, it may contain typos or inconsistent line breaks. Try to mitigate them.
* Understand that *contents* of the target document has nothing to do with what needs to be written. They are solely for style reference.
* If an API Fact Sheet Context is provided, use only its resolved or derived_from_label values for matching target table labels.
  Do not invent values for missing or manual_required API facts.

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
REGEX_TARGET_PAGE_ID = re.compile(r"^target-page-([0-9]+)$")
REGEX_TARGET_DIV_ID = re.compile(r"^target-page-([0-9]+)-block-([0-9]+)$")
REGEX_DOCUMENT_BLOCK = re.compile(r"<document\b[^>]*>.*?</document>", re.IGNORECASE | re.DOTALL)
REGEX_PAGE_BLOCK = re.compile(r"<page\b[^>]*>.*?</page>", re.IGNORECASE | re.DOTALL)
REGEX_JSON_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
DISALLOWED_RENDER_STYLE_PROPERTIES = {
    "align-content",
    "align-items",
    "bottom",
    "display",
    "flex",
    "flex-direction",
    "flex-flow",
    "flex-wrap",
    "gap",
    "height",
    "justify-content",
    "left",
    "margin",
    "margin-bottom",
    "margin-left",
    "margin-right",
    "margin-top",
    "max-height",
    "min-height",
    "padding",
    "padding-bottom",
    "padding-left",
    "padding-right",
    "padding-top",
    "position",
    "right",
    "top",
}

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
    "Every generated page id must use output-page-x, and every generated div id must use output-page-x-block-y. "
    "Do not reuse target-page-* ids in the final document. "
    "Do not call more tools. Do not add explanations, markdown fences, "
    "or any text before or after the document."
)

PROMPT_FINAL_DOCUMENT_RETRY = (
    "Your previous reply did not contain a valid <document>...</document> block. "
    'Output only the final document as a single <document id="output">...</document> block. '
    'The response must start with <document id="output"> and end with </document>. '
    "Every generated page id must use output-page-x, and every generated div id must use output-page-x-block-y. "
    "Do not reuse target-page-* ids in the final document. "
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


def normalize_generated_block_html(block_html: str) -> str:
    soup = BeautifulSoup(f"<root>{block_html}</root>", "lxml")
    root = soup.find("root")
    if root is None:
        return block_html

    for tag in list(root.find_all(True)):
        if tag.name == "p" and not tag.get_text(strip=True) and tag.find(["img", "table"]) is None:
            tag.decompose()
            continue

        style = tag.get("style")
        if isinstance(style, str):
            kept: list[str] = []
            for declaration in style.split(";"):
                if ":" not in declaration:
                    continue
                name, value = declaration.split(":", 1)
                prop = name.strip().lower()
                if prop in DISALLOWED_RENDER_STYLE_PROPERTIES:
                    continue
                kept.append(f"{prop}: {value.strip()}")
            if kept:
                tag["style"] = "; ".join(kept)
            else:
                del tag["style"]

    return "".join(str(child) for child in root.contents)


async def _load_document_page_images(ctx: WriteContext, doc_id: int) -> list[Image.Image]:
    async with ctx.pipeline_ctx.with_db() as db:
        file_entities = await load_document_image_all(db, doc_id)
        file_ids = [x.file_id for x in file_entities]

    def load_images() -> list[Image.Image]:
        images: list[Image.Image] = []
        for file_id in file_ids:
            with Image.open(get_file_path(file_id)) as image:
                images.append(image.copy())
        return images

    return await asyncio.to_thread(load_images)


async def _write_passage_visual_debug(
    ctx: WriteContext,
    *,
    target_doc_info: dict[str, Any],
    source_doc_infos: Sequence[dict[str, Any]],
    target_semantic_artifact: SemanticArtifact,
    source_semantic_artifacts: Sequence[SemanticArtifact],
    target_page_images: Sequence[Image.Image],
    source_page_images_by_doc_id: dict[int, Sequence[Image.Image]],
) -> None:
    if ctx.tracer is None:
        return

    source_info_by_doc_id = {
        int(info["doc_id"]): info
        for info in source_doc_infos
        if isinstance(info, dict) and info.get("doc_id") is not None
    }

    documents: list[PassageVisualDocument] = [
        PassageVisualDocument(
            role="target",
            doc_id=ctx.target_doc_id,
            display_name=str(target_doc_info.get("display_name") or ctx.target_doc_id),
            semantic_artifact=target_semantic_artifact,
            page_images=target_page_images,
        )
    ]

    for doc_id, semantic_artifact in zip(ctx.source_doc_ids, source_semantic_artifacts):
        info = source_info_by_doc_id.get(int(doc_id), {})
        documents.append(
            PassageVisualDocument(
                role="source",
                doc_id=int(doc_id),
                display_name=str(info.get("display_name") or doc_id),
                semantic_artifact=semantic_artifact,
                page_images=source_page_images_by_doc_id.get(int(doc_id), []),
            )
        )

    try:
        paths = await asyncio.to_thread(write_passage_visual_report, ctx.tracer.root, documents)
    except Exception as exc:
        await ctx.append_trace(
            {
                "type": "passage_visual_report_failed",
                "component": "semantic_debug",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
        )
        return

    ctx.tracer.update_summary(passage_visual_report=paths[0] if paths else None)
    await ctx.append_trace(
        {
            "type": "passage_visual_report_created",
            "component": "semantic_debug",
            "paths": paths,
        }
    )


def normalize_output_document_ids(document_html: str) -> tuple[str, dict[str, int]]:
    """Normalize model output ids from target-page-* to output-page-*.

    The target document uses target-page-* ids as a template reference, but the
    generated document must expose output-page-* ids so validation/debug tools
    can reliably distinguish output blocks from template blocks.
    """
    soup = BeautifulSoup(document_html, "lxml")
    document = soup.find("document")
    if document is None:
        return document_html, {"page_id_rewrite_count": 0, "block_id_rewrite_count": 0}

    page_rewrites = 0
    block_rewrites = 0
    for page in document.find_all("page"):
        page_id = str(page.get("id") or "")
        page_match = REGEX_TARGET_PAGE_ID.match(page_id)
        if page_match is not None:
            page["id"] = f"output-page-{page_match.group(1)}"
            page_rewrites += 1

    for block in document.find_all("div"):
        block_id = str(block.get("id") or "")
        block_match = REGEX_TARGET_DIV_ID.match(block_id)
        if block_match is not None:
            block["id"] = f"output-page-{block_match.group(1)}-block-{block_match.group(2)}"
            block_rewrites += 1

    return str(document), {
        "page_id_rewrite_count": page_rewrites,
        "block_id_rewrite_count": block_rewrites,
    }


def response_to_jsonable(response: Any) -> Any:
    try:
        return json.loads(response.model_dump_json())
    except Exception:
        return {"output_text": getattr(response, "output_text", "")}


def _response_item_get(item: Any, key: str, default: Any = None) -> Any:
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def _coerce_tool_arguments(arguments: Any) -> str:
    if isinstance(arguments, str):
        return arguments
    if arguments is None:
        return "{}"
    try:
        return json.dumps(arguments, ensure_ascii=False)
    except TypeError:
        return str(arguments)


def _extract_response_message_text(item: Any) -> str:
    parts: list[str] = []
    content = _response_item_get(item, "content", None)
    if isinstance(content, list):
        for content_item in content:
            content_type = _response_item_get(content_item, "type", "")
            text = _response_item_get(content_item, "text", None)
            if content_type in {"output_text", "input_text", "text"} and isinstance(text, str):
                parts.append(text)
    elif isinstance(content, str):
        parts.append(content)

    return "".join(parts)


def sanitize_response_output_for_input(response: Any) -> list[dict[str, Any]]:
    """Convert response output items into minimal valid input history items.

    Handles both OpenAI ChatCompletion (HEAD) and OpenAI Responses API (2afafaa).
    """

    sanitized: list[dict[str, Any]] = []

    # Handle ChatCompletion
    if hasattr(response, "choices") and len(response.choices) > 0:
        message = response.choices[0].message
        msg_dict: dict[str, Any] = {"role": message.role}

        content = message.content
        if content:
            msg_dict["content"] = content

        if message.tool_calls:
            msg_dict["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in message.tool_calls
            ]

        # reasoning_content is used by some models
        reasoning = getattr(message, "reasoning_content", None)
        if reasoning:
            msg_dict["reasoning_content"] = reasoning

        return [msg_dict]

    # Handle Responses API
    output = _response_item_get(response, "output", [])
    if not isinstance(output, list):
        return sanitized

    for item in output:
        item_type = _response_item_get(item, "type", "")
        if item_type == "message":
            text = _extract_response_message_text(item)
            if text.strip():
                role = _response_item_get(item, "role", "assistant") or "assistant"
                if role not in {"assistant", "user", "system", "developer"}:
                    role = "assistant"
                sanitized.append({"role": role, "content": text})
            continue

        if item_type == "function_call":
            name = _response_item_get(item, "name", None)
            call_id = _response_item_get(item, "call_id", None)
            if isinstance(name, str) and isinstance(call_id, str):
                sanitized.append(
                    {
                        "type": "function_call",
                        "name": name,
                        "call_id": call_id,
                        "arguments": _coerce_tool_arguments(_response_item_get(item, "arguments", None)),
                    }
                )

    return sanitized


def sanitize_response_input_history(input_items: Sequence[Any]) -> list[Any]:
    sanitized: list[Any] = []
    for item in input_items:
        if not isinstance(item, dict):
            sanitized.append(item)
            continue

        item_type = item.get("type")
        if item_type == "message":
            text = _extract_response_message_text(item)
            role = item.get("role") or "assistant"
            if role not in {"assistant", "user", "system", "developer"}:
                role = "assistant"
            sanitized.append({"role": role, "content": text})
            continue

        if item_type == "function_call":
            name = item.get("name")
            call_id = item.get("call_id")
            if isinstance(name, str) and isinstance(call_id, str):
                sanitized.append(
                    {
                        "type": "function_call",
                        "name": name,
                        "call_id": call_id,
                        "arguments": _coerce_tool_arguments(item.get("arguments")),
                    }
                )
            continue

        if item_type == "function_call_output":
            output = item.get("output", "")
            if not isinstance(output, str):
                output = json.dumps(output, ensure_ascii=False)
            sanitized.append(
                {
                    "type": "function_call_output",
                    "call_id": item.get("call_id"),
                    "output": output,
                }
            )
            continue

        sanitized.append(item)

    return sanitized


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
    source_evidence_text: str = "",
    analysis: dict[str, Any] | None = None,
    component: str,
) -> str:
    final_input: list[Any] = list(input_items)
    prompt_text = PROMPT_FINAL_DOCUMENT
    last_output_text = ""

    for attempt in range(1, 6):
        await ctx.append_trace({"type": "final_document_requested", "component": component, "attempt": attempt})
        final_input = sanitize_response_input_history(final_input)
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

        extracted_document = extract_document_block(output_text)
        if extracted_document is not None:
            ctx.trace_file("output/final_document_response_model_raw.html", extracted_document)
            normalized_document, normalization_summary = normalize_output_document_ids(extracted_document)
            if normalization_summary["page_id_rewrite_count"] or normalization_summary["block_id_rewrite_count"]:
                await ctx.append_trace(
                    {
                        "type": "final_document_ids_normalized",
                        "component": component,
                        **normalization_summary,
                    }
                )
            ctx.trace_file("output/final_document_response_raw.html", normalized_document)
            if env_flag_enabled("NUMBER_GUARD_ENABLED", True):
                sanitized_document, uncertainty_details, number_guard_summary = sanitize_unsupported_numbers(
                    normalized_document,
                    source_evidence_text,
                )
            else:
                sanitized_document = normalized_document
                uncertainty_details = []
                number_guard_summary = {
                    "source_number_count": 0,
                    "source_supported_number_count": 0,
                    "source_number_alias_count": 0,
                    "checked_item_count": 0,
                    "blocked_item_count": 0,
                    "unsupported_number_count": 0,
                    "skipped": True,
                    "reason": "NUMBER_GUARD_ENABLED is false",
                }

            if analysis is not None:
                existing_details = analysis.get("uncertainty_details")
                if not isinstance(existing_details, list):
                    existing_details = []
                analysis["uncertainty_details"] = [*existing_details, *uncertainty_details]
                ctx.trace_file("output/generation_notes.json", analysis)

            for detail in uncertainty_details:
                await ctx.append_trace(
                    {
                        "type": "unsupported_number_blocked",
                        "component": component,
                        **detail,
                    }
                )
            await ctx.append_trace(
                {
                    "type": "unsupported_number_validation_completed",
                    "component": component,
                    **number_guard_summary,
                }
            )
            ctx.trace_file(
                "output/number_guard_summary.json",
                build_number_guard_report(number_guard_summary, uncertainty_details),
            )
            ctx.trace_file("output/final_document_response.html", sanitized_document)
            await ctx.append_log("write_output", file=sanitized_document)
            await ctx.append_trace(
                {
                    "type": "final_document_saved",
                    "component": component,
                    "attempt": attempt,
                    "chars": len(sanitized_document),
                }
            )
            return sanitized_document

        await ctx.append_trace(
            {
                "type": "final_document_invalid",
                "component": component,
                "attempt": attempt,
                "preview": output_text[:500],
            }
        )
        final_input += sanitize_response_output_for_input(response)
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
    target_semantic_artifact: SemanticArtifact | None = None,
    source_doc_infos: Sequence[dict[str, Any]] | None = None,
    component: str,
    api_fact_context: str | None = None,
) -> str:
    """LLM과 도구 호출 루프를 돌며 최종 문서 블록을 생성한다."""
    imagine_prompt = PROMPT_WRITE.strip().format(
        query=query.strip().replace("&", "&amp;").replace("<", "&gt;").replace(">", "&lt;"),
        target=target_doc.to_sturctured_html(doc_id="target"),
    )

    await ctx.append_log("imagine_prompt", file=imagine_prompt)

    # 모델이 사용할 수 있는 도구는 "원문 검색"과 "특정 페이지 조회" 두 종류다.
    fetch_tool = ToolFetchSourceDocument(src_docs, ctx=ctx, source_doc_infos=source_doc_infos)
    search_tool = ToolSearchSourceDocument(
        src_docs,
        client=client,
        ctx=ctx,
        semantic_artifacts=semantic_artifacts,
        source_doc_infos=source_doc_infos,
    )
    tools: list[Any] = [fetch_tool, search_tool]

    fulfiled_tool_calls: set[str] = set()

    input: list[Any] = [
        {
            "role": "user",
            "content": imagine_prompt,
        }
    ]
    if target_semantic_artifact is not None:
        target_passage_context = build_target_passage_prompt_context(target_semantic_artifact)
        if target_passage_context.strip():
            ctx.trace_file("output/target_passage_plan_context.txt", target_passage_context)
            input.append(
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": target_passage_context}],
                }
            )
    if api_fact_context and api_fact_context.strip():
        ctx.trace_file("output/api_fact_context.txt", api_fact_context)
        input.append(
            {
                "role": "user",
                "content": [{"type": "input_text", "text": api_fact_context}],
            }
        )
    table_retrieval_report = await run_table_retrieval_preflight(
        ctx=ctx,
        query=query,
        target_doc=target_doc,
        src_docs=src_docs,
        search_tool=search_tool,
        source_doc_infos=source_doc_infos,
        component=component,
    )
    ctx.trace_file(
        "output/table_retrieval_summary.json",
        {key: value for key, value in table_retrieval_report.items() if key != "context_text"},
    )
    table_retrieval_context = table_retrieval_report.get("context_text")
    if isinstance(table_retrieval_context, str) and table_retrieval_context.strip():
        ctx.trace_file("output/table_retrieval_context.txt", table_retrieval_context)
        input.append(
            {
                "role": "user",
                "content": [{"type": "input_text", "text": table_retrieval_context}],
            }
        )
    loop_idx = 0

    while True:
        loop_idx += 1
        input = sanitize_response_input_history(input)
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

        input += sanitize_response_output_for_input(response)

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

    analysis = await maybe_generate_analysis(
        ctx,
        client,
        input,
        query,
        component=component,
    )
    if analysis is not None and table_retrieval_report.get("table_coverage"):
        analysis["table_coverage"] = table_retrieval_report["table_coverage"]
        ctx.trace_file("output/generation_notes.json", analysis)
    source_evidence_text = extract_source_evidence_text(input)
    final_document_text = await request_final_document(
        ctx,
        client,
        input,
        source_evidence_text=source_evidence_text,
        analysis=analysis,
        component=component,
    )

    await ctx.append_log(
        "debug_write_input", file=json.dumps(input, ensure_ascii=False, indent=2, default=pydantic_encoder)
    )
    await ctx.append_log("debug_write_output", file=final_document_text)

    print("Generation finished successfully.")

    return final_document_text


async def _handle_extracting_company_info(
    ctx: WriteContext, query: str | None, status: ChatStatus
) -> ChatStatus:
    await ctx.append_trace(
        {
            "type": "extracting_company_info",
            "component": "create_document",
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

    if info.company_name or info.ticker:
        async with ctx.pipeline_ctx.with_db() as db:
            stocks = await search_stock(db, name=info.company_name, ticker=info.ticker)

        if len(stocks) == 1:
            stock = stocks[0]
            async with ctx.pipeline_ctx.with_db() as db:
                await update_chat_stock_ticker(db, ctx.chat_id, stock.stock_ticker)
                await update_chat_status(db, ctx.chat_id, ChatStatus.GENERATING_REPORT)
                await append_chat_message(
                    db,
                    ctx.chat_id,
                    MessageDepth.ASSISTANT,
                    f"기업 {stock.stock_name} ({stock.stock_ticker})에 대해 리포트를 작성할게요.",
                )
                await db.commit()
            return ChatStatus.GENERATING_REPORT
        elif len(stocks) > 1:
            # Multiple matches
            candidate_list = "\n".join(
                [f"{i+1}. {s.stock_name} ({s.stock_ticker})" for i, s in enumerate(stocks)]
            )
            async with ctx.pipeline_ctx.with_db() as db:
                await update_chat_status(db, ctx.chat_id, ChatStatus.AWAITING_USER_INPUT_COMPANY)
                await append_chat_message(
                    db,
                    ctx.chat_id,
                    MessageDepth.ASSISTANT,
                    f"여러 개의 기업이 검색되었습니다. 하나를 선택해주세요:\n{candidate_list}",
                )
                await db.commit()
            return ChatStatus.AWAITING_USER_INPUT_COMPANY
        else:
            # 0 matches
            async with ctx.pipeline_ctx.with_db() as db:
                await update_chat_status(db, ctx.chat_id, ChatStatus.AWAITING_USER_INPUT_COMPANY)
                await append_chat_message(
                    db,
                    ctx.chat_id,
                    MessageDepth.ASSISTANT,
                    "검색된 기업이 없습니다. 기업명이나 종목코드를 정확히 입력해주세요.",
                )
                await db.commit()
            return ChatStatus.AWAITING_USER_INPUT_COMPANY
    else:
        # No info found: wait for user input
        async with ctx.pipeline_ctx.with_db() as db:
            await update_chat_status(db, ctx.chat_id, ChatStatus.AWAITING_USER_INPUT_COMPANY)
            await append_chat_message(
                db,
                ctx.chat_id,
                MessageDepth.ASSISTANT,
                "기업명/종목코드를 감지할 수 없어요. 다시 입력해주세요.",
            )
            await db.commit()
        return ChatStatus.AWAITING_USER_INPUT_COMPANY


async def _handle_generating_report(
    ctx: WriteContext, run_started: float, stock_ticker: str | None
) -> None:
    await ctx.append_trace(
        {
            "type": "run_started",
            "component": "create_document",
            "template_id": ctx.template_id,
        }
    )

    # 1. Data Source: Use EXAMPLE_1 and inject stock details
    data = EXAMPLE_1.model_copy(deep=True)
    if stock_ticker:
        async with ctx.pipeline_ctx.with_db() as db:
            stocks = await search_stock(db, ticker=stock_ticker)
            if stocks:
                data.company.name = stocks[0].stock_name
                data.company.ticker = stocks[0].stock_ticker

    # 2. HWP Filling & 3. PDF Conversion
    async with ctx.trace_step("generation", "generate_artifacts"):
        with tempfile.TemporaryDirectory() as tmp_dir:
            hwp_path = os.path.join(tmp_dir, "output.hwp")
            pdf_path = os.path.join(tmp_dir, "output.pdf")

            try:
                await asyncio.to_thread(fill_template, [hwp_path, pdf_path], ctx.template_id, data)
            except Exception as e:
                async with ctx.pipeline_ctx.with_db() as db:
                    await update_chat_status(db, ctx.chat_id, ChatStatus.FAILED)
                    await append_chat_message(
                        db,
                        ctx.chat_id,
                        MessageDepth.ASSISTANT,
                        f"리포트 생성 중 오류가 발생했습니다: {str(e)}",
                    )
                    await db.commit()
                raise

            # 4. Artifact Persistence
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


async def create_document(
    ctx: WriteContext,
    query: str | None,
):
    """문서 생성부터 결과 HWP/PDF 저장까지 수행한다."""
    run_started = time.perf_counter()

    async with ctx.pipeline_ctx.with_db() as db:
        chat = await db.get(Chat, ctx.chat_id)
        if not chat:
            return
        status = ChatStatus(chat.status)
        stock_ticker = chat.stock_ticker

    if status in (ChatStatus.EXTRACTING_COMPANY_INFO, ChatStatus.AWAITING_USER_INPUT_COMPANY):
        status = await _handle_extracting_company_info(ctx, query, status)

    if status == ChatStatus.GENERATING_REPORT:
        await _handle_generating_report(ctx, run_started, stock_ticker)
