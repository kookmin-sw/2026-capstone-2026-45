import json
import os
import re
from typing import Any

from openai import AsyncOpenAI
from pydantic import ValidationError

from llm2doc.template._template_1 import Template1Data


REGEX_JSON_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)
ALLOWED_BODY_TAGS = {"b", "u"}


def _extract_response_text(response: Any) -> str:
    parts: list[str] = []
    try:
        if hasattr(response, "output") and isinstance(response.output, list):
            for item in response.output:
                if getattr(item, "type", "") != "message":
                    continue
                for content in getattr(item, "content", []) or []:
                    if getattr(content, "type", "") == "output_text" and getattr(content, "text", None) is not None:
                        parts.append(content.text)
    except Exception:
        pass

    text = "".join(parts).strip()
    if text:
        return text
    return getattr(response, "output_text", "").strip()


def _extract_json_object(text: str) -> dict[str, Any]:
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

    raise ValueError("response does not contain a JSON object")


def _validate_template_contract(data: Template1Data):
    if len(data.body_sections) < 1:
        raise ValueError("body_sections must contain at least one item")

    illegal_tags: list[str] = []
    tag_regex = re.compile(r"</?\s*([a-zA-Z][a-zA-Z0-9]*)\b[^>]*>")
    for section in data.body_sections:
        for match in tag_regex.finditer(section.content):
            tag = match.group(1).lower()
            if tag not in ALLOWED_BODY_TAGS:
                illegal_tags.append(tag)
    if illegal_tags:
        raise ValueError(f"body_sections.content only allows <b> and <u> tags; found {sorted(set(illegal_tags))}")

    periods_len = len(data.financial_summary.periods)
    for field in (
        "revenue",
        "operating_profit",
        "operating_margin",
        "net_income",
        "eps",
        "roe",
        "pe",
        "pb",
        "dividend_yield",
    ):
        values = getattr(data.financial_summary, field)
        if len(values) != periods_len:
            raise ValueError(f"financial_summary.{field} length must match financial_summary.periods length")


def _validate_payload(payload: dict[str, Any]) -> Template1Data:
    data = Template1Data.model_validate(payload)
    _validate_template_contract(data)
    return data


async def _request_template_json(client: AsyncOpenAI, prompt: str) -> str:
    response = await client.responses.create(
        model=os.environ["OPENAI_MODEL"],
        input=[
            {
                "role": "system",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "You convert generated reports into strict JSON for a HWP template. "
                            "Return JSON only. Do not include markdown fences or explanations."
                        ),
                    }
                ],
            },
            {"role": "user", "content": [{"type": "input_text", "text": prompt}]},
        ],
    )
    return _extract_response_text(response)


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def _build_generation_prompt(query: str, final_document: str, api_fact_context: Any) -> str:
    schema = Template1Data.model_json_schema()
    return f"""
Create a Template1Data JSON object for template_id=1.

Rules:
- Output only one JSON object.
- Dates must use YYYY-MM-DD.
- Numbers must be JSON numbers without commas.
- Missing nullable fields must be null.
- Missing non-null numeric fields must be 0.
- body_sections must contain at least one item.
- Every financial_summary list must have the same length as financial_summary.periods.
- body_sections.content may contain only <b> and <u> tags. No other HTML tags are allowed.
- Prefer facts from the final document and API fact context. Do not invent unsupported facts.

Template1Data JSON schema:
{_json_dumps(schema)}

User query:
{query}

API fact context:
{_json_dumps(api_fact_context)}

Final generated document:
{final_document}
""".strip()


def _build_repair_prompt(
    query: str,
    final_document: str,
    api_fact_context: Any,
    raw_json: str,
    error: str,
) -> str:
    return f"""
The previous Template1Data JSON was invalid. Return one corrected JSON object only.

Validation error:
{error}

Rules:
- Output only one JSON object.
- Dates must use YYYY-MM-DD.
- Numbers must be JSON numbers without commas.
- Missing nullable fields must be null.
- Missing non-null numeric fields must be 0.
- body_sections must contain at least one item.
- Every financial_summary list must have the same length as financial_summary.periods.
- body_sections.content may contain only <b> and <u> tags. No other HTML tags are allowed.

User query:
{query}

API fact context:
{_json_dumps(api_fact_context)}

Final generated document:
{final_document}

Invalid JSON/output:
{raw_json}
""".strip()


async def generate_template1_data_from_document(
    client: AsyncOpenAI,
    query: str,
    final_document: str,
    api_fact_context: Any,
) -> Template1Data:
    raw = await _request_template_json(client, _build_generation_prompt(query, final_document, api_fact_context))
    try:
        return _validate_payload(_extract_json_object(raw))
    except (ValueError, ValidationError) as exc:
        repair_raw = await _request_template_json(
            client,
            _build_repair_prompt(
                query=query,
                final_document=final_document,
                api_fact_context=api_fact_context,
                raw_json=raw,
                error=str(exc),
            ),
        )
        try:
            return _validate_payload(_extract_json_object(repair_raw))
        except (ValueError, ValidationError) as repair_exc:
            raise ValueError(
                "failed to generate valid Template1Data after one repair attempt\n"
                f"initial_error={exc}\nrepair_error={repair_exc}\nraw={raw}\nrepair_raw={repair_raw}"
            ) from repair_exc
