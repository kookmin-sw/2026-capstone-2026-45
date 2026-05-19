from __future__ import annotations

import re

from bs4 import BeautifulSoup
from bs4.element import Tag

from llm2doc.artifact.ocr import OCRArtifact
from llm2doc.api_facts.models import TargetLabelRequirement
from llm2doc.table_retrieval import TableProfile, build_table_inventory


REGEX_PERIOD_ONLY = re.compile(
    r"^(?:"
    r"\d{2,4}"
    r"|(?:\d{2,4}[./-])?\d{1,2}Q"
    r"|[1-4]Q\d{0,4}"
    r"|\d{4}년"
    r"|\d{4}년\s*[1-4]분기"
    r"|[1-4]분기"
    r"|FY\d{0,4}"
    r"|20\d{2}[EP]?"
    r")$",
    re.IGNORECASE,
)

GENERIC_TABLE_LABELS = {
    "구분",
    "항목",
    "내용",
    "단위",
    "분류",
    "계정",
    "계정명",
    "비고",
    "주석",
    "-",
    "n/a",
    "N/A",
}


def build_target_label_requirements(target_doc: OCRArtifact, query: str = "") -> list[TargetLabelRequirement]:
    profiles = build_table_inventory(target_doc, query=query)
    requirements: list[TargetLabelRequirement] = []
    seen: set[tuple[str, str, str]] = set()

    for profile in profiles:
        for label in profile.row_labels:
            _append_requirement(requirements, seen, profile, label, "row")
        for label in profile.column_labels:
            _append_requirement(requirements, seen, profile, label, "column")

    _append_raw_table_requirements(target_doc, requirements, seen)

    return requirements


def _append_raw_table_requirements(
    target_doc: OCRArtifact,
    requirements: list[TargetLabelRequirement],
    seen: set[tuple[str, str, str]],
) -> None:
    for page_index, page in enumerate(target_doc.pages, start=1):
        for block_index, block in enumerate(page.blocks, start=1):
            if block.label != "table" and "<table" not in (block.content or "").lower():
                continue
            target_block_id = f"target-page-{page_index}-block-{block_index}"
            output_block_id = f"output-page-{page_index}-block-{block_index}"
            row_labels, column_labels = _extract_table_labels(block.content)
            profile = TableProfile(
                target_block_id=target_block_id,
                output_block_id=output_block_id,
                page_id=page_index,
                block_index=block_index,
                title_hint="",
                row_labels=row_labels,
                column_labels=column_labels,
                query_terms=[],
                primary_query="",
            )
            for label in row_labels:
                _append_requirement(requirements, seen, profile, label, "row")
            for label in column_labels:
                _append_requirement(requirements, seen, profile, label, "column")


def _append_requirement(
    requirements: list[TargetLabelRequirement],
    seen: set[tuple[str, str, str]],
    profile: TableProfile,
    label: str,
    axis: str,
) -> None:
    clean_label = _clean_label(label)
    if not _is_candidate_label(clean_label):
        return

    key = (profile.target_block_id, axis, _label_key(clean_label))
    if key in seen:
        return
    seen.add(key)

    requirements.append(
        TargetLabelRequirement(
            requirement_id=f"{profile.target_block_id}:{axis}:{len(requirements) + 1}",
            target_block_id=profile.target_block_id,
            output_block_id=profile.output_block_id,
            page_id=profile.page_id,
            table_title=profile.title_hint,
            label=clean_label,
            axis=axis,  # type: ignore[arg-type]
            row_labels=profile.row_labels,
            column_labels=profile.column_labels,
        )
    )


def _is_candidate_label(label: str) -> bool:
    if not label:
        return False
    if label in GENERIC_TABLE_LABELS:
        return False
    if REGEX_PERIOD_ONLY.match(label):
        return False
    if len(_label_key(label)) < 2:
        return False
    return True


def _clean_label(label: str) -> str:
    return re.sub(r"\s+", " ", label or "").strip()


def _label_key(label: str) -> str:
    return re.sub(r"[^0-9A-Za-z가-힣]+", "", label or "").lower()


def _extract_table_labels(content: str) -> tuple[list[str], list[str]]:
    soup = BeautifulSoup(content or "", "lxml")
    table = soup.find("table")
    if table is None:
        return [], []
    rows = table.find_all("tr")
    if not rows:
        return [], []

    row_cells = [_row_cell_texts(row) for row in rows]
    column_labels = row_cells[0] if row_cells else []
    row_labels = [cells[0] for cells in row_cells[1:] if cells]
    return _dedupe(row_labels), _dedupe(column_labels)


def _row_cell_texts(row: Tag) -> list[str]:
    return [
        _clean_label(cell.get_text(" ", strip=True))
        for cell in row.find_all(["th", "td"], recursive=False)
        if isinstance(cell, Tag)
    ]


def _dedupe(labels: list[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for label in labels:
        key = _label_key(label)
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(label)
    return result
