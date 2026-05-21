import os
import re
import datetime

from aiohttp import ClientSession
from bs4 import BeautifulSoup


REGEX_NEWLINE = re.compile(r"\s*[\n\r]\s*")
REGEX_EMAIL = re.compile(r"[A-Za-z0-9.]+@[A-Za-z0-9.]+")
REGEXS_REPORTER = [
    re.compile(r"[가-힣 ]+ [A-Za-z0-9.]+@[A-Za-z0-9.]+"),
    re.compile(r"[가-힣 ]+\([A-Za-z0-9.]+@[A-Za-z0-9.]+\)"),
]


async def fetch_page_with_proxy(url: str):
    """
    Fetches HTML from the given URL and saves it to a file for debugging.
    """

    proxy_url = os.environ["NAVER_PROXY"]

    headers = {
        "X-Https": "1",
        "Accept-Language": "ko,en;q=0.9,en-US;q=0.8",
        "Accept-Encoding": "gzip, deflate, br, zstd",
        "Referer": "https://www.naver.com/",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-User": "?1",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "same-origin",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/148.0.0.0 Safari/537.36 Edg/148.0.0.0",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Ch-Ua-Platform": '"Windows"',
        "Sec-Ch-Ua-Mobile": "?0",
        "Sec-Ch-Ua": '"Chromium";v="148", "Microsoft Edge";v="148", "Not/A)Brand";v="99"',
        "Connection": "keep-alive",
    }

    # 어차피 프록시 회전때문에 새 세션 열어야 함
    async with ClientSession(proxy=proxy_url) as sess:
        response = await sess.get(
            url,
            headers=headers,
        )
        response.raise_for_status()
        text = await response.text()

    return text


def parse_naver_news(html: str):
    soup = BeautifulSoup(html, "lxml")

    article = soup.select_one("#dic_areas article")

    # Fallback
    if article is None:
        article = soup.select_one("#newsct_article article")
    if article is None:
        article = soup.select_one("#contents article")
    if article is None:
        date_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(f"debug_unparsed_{date_str}.html", "wt", encoding="utf-8") as f:
            f.write(html)
        raise ValueError("Unable to find news article")

    for elem in soup.find_all(["p", "div", "br", "h1", "h2", "h3", "h4", "h5", "h6"]):
        elem.replace_with(elem.text + "\n")

    text = REGEX_NEWLINE.sub("\n\n", article.text)

    for r in REGEXS_REPORTER:
        text = r.sub("", text)

    text = REGEX_EMAIL.sub("", text)

    text = text.strip()
    return text
