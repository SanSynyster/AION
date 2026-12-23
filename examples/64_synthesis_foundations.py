"""Offline deterministic synthesis demonstration using synthetic fixtures only."""

from __future__ import annotations

from datetime import UTC, datetime

from aion.evidence import make_evidence_record
from aion.retrieval.documents import ContentSection, InspectedSource, SourceReference
from aion.synthesis import (
    ResearchResponseContent,
    ResponseFinding,
    SynthesisLimits,
    build_synthesis_context,
    render_markdown,
    validate_response,
)


def fixture(
    case: str,
    passages: tuple[tuple[str, str, int | None], ...],
    *,
    unsupported=(),
    assessment=("valid",),
    termination="normal_completion",
):
    evidence, sources = [], []
    for i, (section, text, page) in enumerate(passages):
        ref = SourceReference(
            provider="synthetic",
            provider_source_id=f"fixture-{i}",
            title=f"Synthetic source {i + 1} (not real)",
            canonical_url=f"https://example.invalid/{i}",
        )
        content = ContentSection(
            section_id=section,
            section_type="document_text" if page else "article_section",
            text=text,
            page_start=page,
            page_end=page,
            source_location_url=ref.canonical_url if page else None,
        )
        inspected = InspectedSource(
            source=ref,
            inspected_at=datetime(2026, 1, 1, tzinfo=UTC),
            retrieval_method="manual_entry",
            content_availability="partial_document_content",
            sections=(content,),
            document_content_complete=False,
        )
        evidence.append(
            make_evidence_record(
                inspected,
                content,
                0,
                len(content.text),
                acquisition_method="application_section",
                registered_at=datetime(2026, 1, 1, tzinfo=UTC),
            )
        )
        sources.append(
            {
                "source_id": f"synthetic:fixture-{i}",
                "title": ref.title,
                "canonical_url": ref.canonical_url,
                "publication_year": None,
                "authors": None,
                "doi": None,
                "revision_id": None,
            }
        )
    state = {
        "original_question": f"Synthetic question for {case}",
        "objectives": [{"objective_id": "o1", "description": "synthetic objective"}],
        "unsupported_objectives": list(unsupported),
        "evidence_ledger": {
            "evidence": [x.model_dump(mode="json") for x in evidence],
            "claims": [],
        },
        "source_workspace": {"sources": sources},
        "proposed_claims": [
            {"claim_id": "c1", "statement": "Synthetic proposal only; not evidence."}
        ],
        "assessment_history": []
        if assessment[0] != "valid"
        else [{"synthetic_valid_assessment": True}],
        "trajectory": [
            {
                "stage": "assessment",
                "status": assessment[0],
                "detail": "synthetic assessment outcome",
            }
        ],
        "limitations": [assessment[1]] if len(assessment) > 1 else [],
        "unresolved_gaps": [
            {"objective_id": "o2", "reason": "Synthetic unresolved objective"}
        ]
        if case == "S02"
        else [],
        "termination_reason": termination,
        "execution_outcomes": [],
    }
    return state


def show(label, state, aliases=None, limits=None):
    context = build_synthesis_context(state, limits=limits)
    refs = aliases or tuple(context.evidence_aliases)
    content = ResearchResponseContent(
        findings=tuple(
            ResponseFinding(
                text=f"Synthetic finding supported by {a}.",
                kind="evidence",
                evidence_aliases=(a,),
            )
            for a in refs
        )
    )
    response = validate_response(context, content, state)
    print(
        f"\n{label}: included={context.included_evidence_ids}; omitted={context.omitted_evidence_ids}; aliases={context.evidence_aliases}"
    )
    print(render_markdown(response))
    return context, response


def main():
    print(
        "64A offline demonstration; every source and passage is synthetic. No model or retrieval calls.\n"
    )
    show(
        "S01 multiple findings",
        fixture(
            "S01",
            (
                ("section-a", "Synthetic evidence about part A.", None),
                ("section-b", "Synthetic evidence about part B.", None),
            ),
        ),
    )
    show(
        "S02 partial evidence",
        fixture("S02", (("section-a", "Synthetic evidence for objective one.", None),)),
        aliases=("E1",),
    )
    show(
        "S03 PDF page",
        fixture(
            "S03",
            (("pdf-page-7", "Synthetic page seven supports this demonstration.", 7),),
        ),
    )
    state4 = fixture("S04", ())
    state4["execution_outcomes"] = [
        {
            "action": "calculate_mean",
            "status": "completed",
            "output": {"output_type": "numerical_result", "value": 12.0},
        }
    ]
    ctx4 = build_synthesis_context(state4)
    content4 = ResearchResponseContent(
        findings=(
            ResponseFinding(
                text="Synthetic executed mean is 12.",
                kind="numerical",
                numerical_result_ids=("N1",),
            ),
        )
    )
    print(
        "\nS04 numerical dependency: "
        + validate_response(ctx4, content4, state4).content.findings[0].text
    )
    show(
        "S05 unsupported meta-analysis",
        fixture(
            "S05",
            (("related", "Synthetic related descriptive evidence.", None),),
            unsupported=("o-meta",),
        ),
        aliases=("E1",),
    )
    show(
        "S06 rejected assessment and no evidence",
        fixture(
            "S06",
            (),
            assessment=(
                "unavailable",
                "Assessment rejected; no valid coverage assessment.",
            ),
            termination="execution_failure",
        ),
    )
    bounded = fixture(
        "boundary",
        (
            ("long", "Synthetic long passage. " * 30, None),
            ("omitted", "Synthetic omitted passage.", None),
        ),
    )
    ctx = build_synthesis_context(
        bounded,
        limits=SynthesisLimits(
            max_passages=1, max_passage_characters=80, max_context_characters=500
        ),
    )
    print(
        f"\nBoundary checks: truncated={ctx.truncated_evidence_ids}; omitted={ctx.omitted_evidence_ids}; estimated={ctx.estimated_characters} chars"
    )
    try:
        validate_response(
            ctx,
            ResearchResponseContent(
                findings=(
                    ResponseFinding(
                        text="invalid", kind="evidence", evidence_aliases=("E99",)
                    ),
                )
            ),
            bounded,
        )
    except ValueError as exc:
        print(f"Invalid alias rejected: {exc}")


if __name__ == "__main__":
    main()
