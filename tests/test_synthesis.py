import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "synthesis_example",
    Path(__file__).parents[1] / "examples/64_synthesis_foundations.py",
)
_EXAMPLE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_EXAMPLE)
fixture = _EXAMPLE.fixture

from aion.synthesis import (
    ResearchResponseContent,
    ResponseFinding,
    SynthesisLimits,
    SynthesisValidationError,
    build_synthesis_context,
    render_markdown,
    validate_response,
)


def test_aliases_resolve_reuse_and_markdown_is_stable():
    state = fixture(
        "x", (("a", "Synthetic passage A.", None), ("b", "Synthetic passage B.", None))
    )
    ctx = build_synthesis_context(state)
    content = ResearchResponseContent(
        findings=(
            ResponseFinding(
                text="First.", kind="evidence", evidence_aliases=("E1", "E2")
            ),
            ResponseFinding(text="Again.", kind="evidence", evidence_aliases=("E1",)),
        )
    )
    response = validate_response(ctx, content, state)
    rendered = render_markdown(response)
    assert [c.number for c in response.citations] == [1, 2]
    assert "First.[1][2]" in rendered and "Again.[1]" in rendered
    assert render_markdown(response) == rendered
    assert response.serialise() == response.model_dump_json(indent=2)


def test_context_bounds_and_invalid_alias_rejection():
    state = fixture(
        "x",
        (
            ("a", "Long synthetic text. " * 20, None),
            ("b", "Another synthetic passage.", None),
        ),
    )
    ctx = build_synthesis_context(
        state,
        limits=SynthesisLimits(
            max_passages=1, max_passage_characters=30, max_context_characters=500
        ),
    )
    assert ctx.truncated_evidence_ids and ctx.omitted_evidence_ids
    bad = ResearchResponseContent(
        findings=(
            ResponseFinding(text="bad", kind="evidence", evidence_aliases=("E2",)),
        )
    )
    try:
        validate_response(ctx, bad, state)
    except SynthesisValidationError:
        pass
    else:
        raise AssertionError("omitted alias accepted")


def test_no_evidence_preserves_rejection_and_unsupported_objective():
    state = fixture(
        "x",
        (),
        unsupported=("o-meta",),
        assessment=("unavailable", "assessment rejected"),
    )
    ctx = build_synthesis_context(state)
    response = validate_response(ctx, ResearchResponseContent(), state)
    rendered = render_markdown(response)
    assert not response.citations
    assert "assessment rejected" in rendered
    assert "o-meta" in rendered


def test_evidence_finding_requires_reference():
    state = fixture("x", ())
    ctx = build_synthesis_context(state)
    try:
        validate_response(
            ctx,
            ResearchResponseContent(
                findings=(ResponseFinding(text="bare", kind="evidence"),)
            ),
            state,
        )
    except SynthesisValidationError:
        pass
    else:
        raise AssertionError("ungrounded finding accepted")


def test_only_completed_numerical_outcomes_are_resolvable():
    state = fixture("x", ())
    state["execution_outcomes"] = [
        {
            "action": "calculate_mean",
            "status": "completed",
            "output": {"output_type": "numerical_result", "value": 4.0},
        },
        {"action": "calculate_accuracy", "status": "failed", "output": {}},
    ]
    ctx = build_synthesis_context(state)
    assert [x["result_id"] for x in ctx.numerical_results] == ["N1"]
    content = ResearchResponseContent(
        findings=(
            ResponseFinding(
                text="mean", kind="numerical", numerical_result_ids=("N2",)
            ),
        )
    )
    try:
        validate_response(ctx, content, state)
    except SynthesisValidationError:
        pass
    else:
        raise AssertionError("failed or unexecuted numeric operation accepted")


def test_pdf_request_without_page_evidence_and_omissions_are_visible():
    state = fixture("x", (("a", "A passage.", None),))
    state["original_question"] = (
        "Read actual PDF pages and summarize the requested work."
    )
    ctx = build_synthesis_context(state, limits=SynthesisLimits(max_passages=0))
    response = validate_response(ctx, ResearchResponseContent(), state)
    rendered = render_markdown(response)
    assert "PDF-page evidence is not present" in rendered
    assert "omitted" in rendered.casefold()
