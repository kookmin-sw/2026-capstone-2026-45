import os
from openai import AsyncOpenAI
from pydantic import BaseModel

class CompanyInfo(BaseModel):
    company_name: str | None = None
    ticker: str | None = None

PROMPT_DETECT_COMPANY = """
You are an assistant that extracts company information from a user query in Korean.
Extract 'company_name' and/or 'ticker' (stock code) solely from user query.
Do not use any external memory to fill in the blank. If not explicitly stated in user query, leave it null.
Output MUST be a valid JSON object.
Example output: {"company_name": "삼성전자", "ticker": "012345"}
""".strip()

async def detect_company(query: str) -> CompanyInfo:
    client = AsyncOpenAI(api_key=os.environ["OPENAI_API_KEY"])
    model = os.environ.get("OPENAI_LITE_MODEL", "gpt-4o-mini")

    response = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": PROMPT_DETECT_COMPANY},
            {"role": "user", "content": query},
        ],
        response_format={"type": "json_object"},
    )

    content = response.choices[0].message.content
    if not content:
        return CompanyInfo(company_name=None, ticker=None)

    try:
        return CompanyInfo.model_validate_json(content)
    except Exception:
        return CompanyInfo(company_name=None, ticker=None)
