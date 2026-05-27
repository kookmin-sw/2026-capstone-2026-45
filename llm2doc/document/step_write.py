import os
import re
import json
import logging

from datetime import datetime
from typing import Sequence, MutableSequence
from sqlalchemy.ext.asyncio import AsyncSession
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam

from llm2doc.document.template1 import ReportBodySection
from llm2doc.document.tools import ResearcherTools
from llm2doc.context.write import WriteContext
from llm2doc.util import validate_type


logger = logging.getLogger(__name__)

REGEX_CITE = re.compile(r"\[cite=([^\]]*)\]")
DAY_OF_WEEKS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


class StepWriteReport:
    def __init__(self, ctx: WriteContext, ticker: str, company_name: str, doc_ids: Sequence[int], query: str):
        self.ctx = ctx
        self.ticker = ticker
        self.company_name = company_name
        self.doc_ids = doc_ids
        self.query = query

        self.message_turn = 0
        self.messages: MutableSequence[ChatCompletionMessageParam] = []
        self.flag_shorter = False

        self.clear()

    def clear(self):
        system_prompt = self._system_prompt()
        self.ctx.trace_file("llm/narrative_system_prompt.txt", system_prompt)
        self.messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": self.query},
        ]

    def _system_prompt(self):
        curr_time = datetime.now()
        date_fmt = curr_time.strftime("%Y-%m-%d")
        day_of_week = DAY_OF_WEEKS[curr_time.weekday()]

        return f"""
    You are a professional equity researcher.

    # Intro
    Today is {date_fmt} ({day_of_week}).
    Your task is to write the narrative sections of an investment report for {self.company_name} ({self.ticker}).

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
    Lorem ipsum[cite=news:1][cite=news:2] dolor sit amet.
    ```

    # Output requirements
    1. A short title, composed of 2-5 words. Must not contain company (stock) name.
    2. {"2-3" if not self.flag_shorter else "2"} body sections.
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

    async def generate(self, db: AsyncSession) -> tuple[str, list[ReportBodySection]]:
        """
        Runs the LLM agent to generate a professional report title and body sections.
        Returns (title, body_sections).
        """
        client = AsyncOpenAI(
            api_key=os.environ["OPENAI_API_KEY"],
            base_url=os.environ.get("OPENAI_BASE_URL"),
        )
        tools = ResearcherTools(self.ctx, db, self.ticker, self.doc_ids)
        tool_definitions = tools.get_tool_definitions()

        model = os.environ["OPENAI_MODEL"]

        # Tool Loop (max 100 turns)
        for _ in range(100):
            self.message_turn += 1

            await self.ctx.append_trace(
                {
                    "type": "narrative_generation_turn",
                    "component": "step_generate_report_narrative",
                    "turn": self.message_turn,
                }
            )

            response = await client.chat.completions.create(
                model=model,
                messages=self.messages,
                tools=tool_definitions,  # type: ignore
                tool_choice="auto",
            )

            message = response.choices[0].message
            self.messages.append(message.model_dump(mode="json"))  # type: ignore

            # Log Model Output to trace_file
            self.ctx.trace_file(
                f"llm/narrative_turn_{self.message_turn}_response.json", message.model_dump(mode="json")
            )

            if not message.tool_calls:
                break

            for tool_call in message.tool_calls:
                if tool_call.type != "function":
                    continue

                if tool_call.function.name == "search_evidence":
                    args = json.loads(tool_call.function.arguments)
                    await self.ctx.append_trace(
                        {
                            "type": "tool_call",
                            "component": "step_generate_report_narrative",
                            "tool": "search_evidence",
                            "query": args["query"],
                        }
                    )
                    result = await tools.search_evidence(args["query"])
                    self.ctx.trace_file(
                        f"llm/narrative_turn_{self.message_turn}_tool_search_evidence_{tool_call.id}.json",
                        json.loads(result),
                    )
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": result,
                        }
                    )
                elif tool_call.function.name == "fetch_content":
                    args = json.loads(tool_call.function.arguments)
                    await self.ctx.append_trace(
                        {
                            "type": "tool_call",
                            "component": "step_generate_report_narrative",
                            "tool": "fetch_content",
                            "source_id": args["source_id"],
                        }
                    )
                    result = await tools.fetch_content(args["source_id"])
                    self.ctx.trace_file(
                        f"llm/narrative_turn_{self.message_turn}_tool_fetch_content_{tool_call.id}.txt", result
                    )
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": result,
                        }
                    )

        # Parse final response
        last_content = validate_type(self.messages[-1]["content"], str)  # type: ignore

        # Try to extract JSON
        try:
            if "```json" in last_content:
                json_str = last_content.split("```json")[1].split("```")[0].strip()
            elif "```" in last_content:
                json_str = last_content.split("```")[1].split("```")[0].strip()
            else:
                json_str = last_content.strip()

            result_json = json.loads(json_str)
            self.ctx.trace_file("llm/narrative_parsed_result.json", result_json)
            title = result_json.get("title", f"{self.company_name} 리포트")
            body_sections = [
                ReportBodySection(
                    heading=s["heading"].strip(),
                    content=s["content"].strip(),
                )
                for s in result_json.get("body_sections", [])
            ]
            return title, body_sections
        except Exception:
            self.messages.append(
                {
                    "role": "user",
                    "content": "Error: unable to parse response as JSON. Write JSON in proper schema, and make sure not to write any extra text.\n\nPlease write final response again in proper schema.",
                }
            )
            raise
