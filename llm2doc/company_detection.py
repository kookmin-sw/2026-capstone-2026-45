import os
from typing import TypedDict
from openai import AsyncOpenAI
from pydantic import BaseModel
from llm2doc.util import parse_json_from_llm


class CompanyInfo(BaseModel):
    company_name: str | None = None
    ticker: str | None = None


class MessageDict(TypedDict):
    role: str
    content: str


PROMPT_DETECT_COMPANY = """
You are an assistant that extracts company information from a user query in Korean.
You will be provided with the a short history of the conversation and current user query.

Extract 'company_name' and/or 'ticker' (stock code) from the query.
Use the conversation history to resolve any ambiguities.

Do not use any external memory to fill in the blank. If not explicitly stated in user message, leave it null.
Output MUST be a valid JSON object.
Example output: {"company_name": "삼성전자", "ticker": "005930"}
""".strip()


async def detect_company(query: str, history: list[MessageDict] | None = None) -> CompanyInfo:
    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    model = os.environ.get("OPENAI_LITE_MODEL")

    assert model is not None

    messages = [{"role": "system", "content": PROMPT_DETECT_COMPANY}]
    if history:
        for msg in history:
            messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": query})

    response = await client.chat.completions.create(
        model=model,
        messages=messages,  # type: ignore
        response_format={"type": "json_object"},
    )

    content = response.choices[0].message.content
    if not content:
        return CompanyInfo(company_name=None, ticker=None)

    try:
        return parse_json_from_llm(content, CompanyInfo)
    except Exception:
        return CompanyInfo(company_name=None, ticker=None)
