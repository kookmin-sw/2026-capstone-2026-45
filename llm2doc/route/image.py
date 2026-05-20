from fastapi import APIRouter
from fastapi.responses import FileResponse

from llm2doc.font import PathToFontFamily

router = APIRouter(prefix="/images")
font_family = PathToFontFamily()


@router.get("/template/template_1.png")
async def template_jacket():
    return FileResponse("data/template_1.png")
