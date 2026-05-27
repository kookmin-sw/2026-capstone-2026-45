import base64
import asyncio

from aiohttp import StreamReader
from threading import Thread
from io import BytesIO
from typing import Type, TypeVar, Any, cast
from PIL import Image
from pydantic import BaseModel
from beartype import beartype
from beartype.door import die_if_unbearable


T = TypeVar("T")
M = TypeVar("M", bound=BaseModel)


IMAGE_EXTENSIONS = {"bmp", "jpeg", "jpg", "png", "tif", "tiff", "webp"}


def validate_type(obj: Any, hint: type[T]) -> T:
    die_if_unbearable(obj, hint)
    return cast(T, obj)


@beartype
def image_as_data_uri(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, "png")

    s = base64.standard_b64encode(buf.getvalue()).decode()

    return "data:image/png;base64," + s


async def join_thread_async(thread: Thread):
    backoff = 0.001

    while thread.is_alive():
        time_to_sleep = backoff if 0.01 <= backoff else 0
        backoff = min(0.5, backoff * 2)

        await asyncio.sleep(time_to_sleep)

    thread.join(timeout=0)


async def read_at_most(reader: StreamReader, n_bytes: int = 4194304):
    buf_len = 0
    bufs: list[bytes] = []

    while buf_len < n_bytes:
        buf = await reader.read(4096)
        if len(buf) == 0:
            break

        bufs.append(buf)
        buf_len += len(buf)

    return b"".join(bufs)


def parse_json_from_llm(text: str, model: Type[M]) -> M:
    text = text.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[3:-3]
        if text.startswith("json\n"):
            text = text[4:]
        text = text.strip()

    return model.model_validate_json(text)
