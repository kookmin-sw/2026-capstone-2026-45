import os
import re
import json
import logging
from datetime import datetime
from typing import Sequence, Tuple, List

from sqlalchemy.ext.asyncio import AsyncSession
from openai import AsyncOpenAI

from llm2doc.document.template1 import ReportBodySection
from llm2doc.document.tools import ResearcherTools
from llm2doc.context.write import WriteContext


logger = logging.getLogger(__name__)

REGEX_CITE = re.compile(r"\[cite=[^\]]*\]")


async def step_generate_report_narrative(
    ctx: WriteContext,
    db: AsyncSession,
    ticker: str,
    company_name: str,
    doc_ids: Sequence[int],
    query: str,
) -> Tuple[str, List[ReportBodySection]]:
    """
    Runs the LLM Researcher agent to generate a professional report title and body sections.
    Returns (title, body_sections).
    """
    client = AsyncOpenAI(
        api_key=os.environ["OPENAI_API_KEY"],
        base_url=os.environ.get("OPENAI_BASE_URL"),
    )
    tools = ResearcherTools(ctx, db, ticker, doc_ids)
    tool_definitions = tools.get_tool_definitions()

    date_fmt = datetime.now().strftime("%Y-%m-%d")

    system_prompt = f"""
You are a professional equity researcher.

# Intro
Today is {date_fmt}.
Your task is to write the narrative sections of an investment report for {company_name} ({ticker}).

You MUST use the provided tools to search for evidence and fetch full content when needed.
Ground all your findings in the evidence. Do NOT fabricate information.

# Sources
Use `search_evidence` tool to search for evidences to use, and use `fetch_content` tool to fetch the actual content of that source.

**[Important]** We have very strict grounding policy: you MUST NOT ground your report on search result.
You MUST ground your report on fetched content, not the search result.
Failing to comply will lead to report being removed.

# Citation
You MUST cite all factual text you write. Use `[cite=source:id]` format.
You MUST leave NO blank between text and cite.

Example:
```
Lorem ipsum[cite=news:1] dolor sit amet.
```

# Output requirements
1. A short title, composed of 2-5 words. Must not contain company (stock) name.
2. 2-3 body sections.
3. Each section must have a 'heading' and 'content'.
4. Content for each section must be 3-4 sentences.
4. Highlight important text with underline using <u>...</u>.
5. Use professional tone (e.g., '-다.').

When you are ready, output ONLY a JSON object with the following structure:
{{
  "title": "...",
  "body_sections": [
    {{
      "heading": "...",
      "content": "..."
    }},
    ...
  ]
}}
""".strip()

    ctx.trace_file("llm/narrative_system_prompt.txt", system_prompt)

    user_prompt = (
        query if query else f"Write a research report for {company_name} ({ticker}) based on available evidence."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    model = os.environ["OPENAI_MODEL"]

    # Tool Loop (max 100 turns)
    for turn in range(100):
        await ctx.append_trace(
            {
                "type": "narrative_generation_turn",
                "component": "step_generate_report_narrative",
                "turn": turn + 1,
            }
        )
        response = await client.chat.completions.create(
            model=model,
            messages=messages,  # type: ignore
            tools=tool_definitions,  # type: ignore
            tool_choice="auto",
        )

        message = response.choices[0].message
        messages.append(message)  # type: ignore

        # Log Model Output to trace_file
        ctx.trace_file(f"llm/narrative_turn_{turn + 1}_response.json", message.model_dump(mode="json"))

        if not message.tool_calls:
            break

        for tool_call in message.tool_calls:
            if tool_call.type != "function":
                continue

            if tool_call.function.name == "search_evidence":
                args = json.loads(tool_call.function.arguments)
                await ctx.append_trace(
                    {
                        "type": "tool_call",
                        "component": "step_generate_report_narrative",
                        "tool": "search_evidence",
                        "query": args["query"],
                    }
                )
                result = await tools.search_evidence(args["query"])
                ctx.trace_file(
                    f"llm/narrative_turn_{turn + 1}_tool_search_evidence_{tool_call.id}.json", json.loads(result)
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    }
                )
            elif tool_call.function.name == "fetch_content":
                args = json.loads(tool_call.function.arguments)
                await ctx.append_trace(
                    {
                        "type": "tool_call",
                        "component": "step_generate_report_narrative",
                        "tool": "fetch_content",
                        "source_id": args["source_id"],
                    }
                )
                result = await tools.fetch_content(args["source_id"])
                ctx.trace_file(f"llm/narrative_turn_{turn + 1}_tool_fetch_content_{tool_call.id}.txt", result)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": result,
                    }
                )

    # Parse final response
    last_content = messages[-1]["content"] if isinstance(messages[-1], dict) else messages[-1].content

    # Try to extract JSON
    try:
        # Simple extraction if it's wrapped in markdown
        if "```json" in last_content:
            json_str = last_content.split("```json")[1].split("```")[0].strip()
        elif "```" in last_content:
            json_str = last_content.split("```")[1].split("```")[0].strip()
        else:
            json_str = last_content.strip()

        result_json = json.loads(json_str)
        ctx.trace_file("llm/narrative_parsed_result.json", result_json)
        title = result_json.get("title", f"{company_name} 리포트")
        title = REGEX_CITE.sub("", title)
        body_sections = [
            ReportBodySection(
                heading=REGEX_CITE.sub("", s["heading"]).strip(),
                content=REGEX_CITE.sub("", s["content"]).strip(),
            )
            for s in result_json.get("body_sections", [])
        ]
        return title, body_sections
    except Exception as e:
        logger.error(f"Failed to parse LLM response: {e}\nContent: {last_content}")
        return f"{company_name} 분석 리포트", [
            ReportBodySection(heading="분석 개요", content="리포트 본문 생성 중 오류가 발생했습니다.")
        ]
