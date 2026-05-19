from __future__ import annotations

import json

from llm2doc.api_facts.models import (
    ApiFactSheet,
    BlockFactSheet,
    LabelMatch,
    ReportSubject,
    ResolvedCell,
    TargetLabelRequirement,
    FactCandidate,
)


def build_fact_sheet(
    *,
    subject: ReportSubject,
    requirements: list[TargetLabelRequirement],
    candidates: list[FactCandidate],
    matches: list[LabelMatch],
    warnings: list[str] | None = None,
) -> ApiFactSheet:
    requirement_by_id = {requirement.requirement_id: requirement for requirement in requirements}
    blocks: dict[str, BlockFactSheet] = {}

    for match in matches:
        requirement = requirement_by_id.get(match.requirement_id)
        if requirement is None:
            continue
        block = blocks.setdefault(
            requirement.target_block_id,
            BlockFactSheet(target_block_id=requirement.target_block_id, output_block_id=requirement.output_block_id),
        )
        block.resolved_cells.append(
            ResolvedCell(
                target_label=match.target_label,
                target_column=None,
                value=match.display_value if match.display_value is not None else _display_raw(match.value),
                source=match.source,
                status=match.status,
                confidence=match.confidence,
                reason=match.reason,
            )
        )

    return ApiFactSheet(
        subject=subject,
        requirements=requirements,
        candidates=candidates,
        matches=matches,
        blocks=list(blocks.values()),
        warnings=warnings or [],
    )


def build_api_fact_context(fact_sheet: ApiFactSheet) -> str:
    if not fact_sheet.requirements:
        return ""

    payload = {
        "subject": fact_sheet.subject.model_dump(),
        "blocks": [block.model_dump() for block in fact_sheet.blocks],
        "warnings": fact_sheet.warnings,
    }
    return "\n".join(
        [
            "# API Fact Sheet Context",
            "",
            "This context was generated from API source tables and target table labels before writing.",
            "Use only resolved or derived_from_label values below. Do not invent missing/manual_required values.",
            "API values are source candidates selected by label matching; preserve their labels, units, and source notes.",
            "",
            json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        ]
    ).strip()


def _display_raw(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return f"{value:,}"
    return str(value)
