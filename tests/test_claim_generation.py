from datetime import UTC, datetime

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from aion.claim_generation import (
    ClaimGenerationResult,
    ClaimLedgerRegistrationError,
    ClaimProposal,
    ClaimProposalValidationError,
    ClaimSchemaError,
    ClaimStructuredOutputError,
    EvidenceContextLimits,
    EvidenceLinkProposal,
    _claim_id,
    create_claim_generation_chain,
    invoke_claim_generation,
    parse_claim_generation_output,
    prepare_evidence_context,
    register_claim_proposal,
    validate_claim_proposal,
)
from aion.evidence import ResearchClaim, make_evidence_record
from aion.evidence_ledger import EvidenceLedger, EvidenceLedgerSnapshot
from aion.retrieval.documents import ContentSection, InspectedSource, SourceReference

NOW = datetime(2026, 1, 2, 3, 4, tzinfo=UTC)


def make_ledger(passages, *, run_id="run-test", provider="synthetic"):
    reference = SourceReference(
        provider=provider,
        provider_source_id="source-1",
        title="Synthetic source title",
        canonical_url=f"https://{provider}.example/source-1",
        source_type="article",
        publication_year=2025,
        peer_review_status="unknown",
    )
    sections = tuple(
        ContentSection(
            section_id=f"section-{index}",
            section_type=kind,
            text=text,
            heading=f"Synthetic section {index}",
            page_start=page,
            page_end=page,
            source_location_url=(
                f"https://{provider}.example/source-1/page/{page}" if page else None
            ),
        )
        for index, (kind, text, page) in enumerate(passages, 1)
    )
    has_document = any(
        section.section_type in {"article_section", "document_text"}
        for section in sections
    )
    source = InspectedSource(
        source=reference,
        retrieval_method="manual_entry",
        content_availability=(
            "partial_document_content"
            if has_document
            else "abstract_available"
            if sections
            else "metadata_only"
        ),
        sections=sections,
        document_content_complete=False if has_document else None,
        limitations=("Synthetic fixture only.",),
    )
    ledger = EvidenceLedger(run_id)
    ids = []
    for section in sections:
        record = make_evidence_record(source, section, 0, len(section.text))
        ids.append(ledger.register_evidence(record, source=source, section=section))
    return ledger, source, tuple(ids)


class ScriptedStructuredModel:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = 0
        self.formats = []
        self.prompt_messages = []

    def with_structured_output(self, schema, *, method, include_raw):
        self.formats.append((schema, method, include_raw))

        def invoke(prompt_value):
            self.calls += 1
            self.prompt_messages.append(prompt_value.to_messages())
            item = self.outputs.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

        return RunnableLambda(invoke)


def output_for(proposal):
    return {
        "raw": AIMessage(
            content="structured proposal",
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        ),
        "parsed": proposal.model_dump(),
        "parsing_error": None,
    }


def one_supporting_claim(evidence_id):
    return ClaimGenerationResult(
        claims=(
            ClaimProposal(
                statement="The synthetic passage reports the measured result.",
                scope_or_qualification="Only under the synthetic evaluation conditions.",
                relationships=(
                    EvidenceLinkProposal(
                        evidence_id=evidence_id,
                        relationship="supports",
                        rationale="The passage directly states this result.",
                    ),
                ),
            ),
        ),
        evidence_limitations=("Synthetic data; not a real study.",),
        insufficient_evidence=False,
    )


def test_context_uses_only_selected_evidence_and_preserves_exact_source_metadata():
    ledger, source, ids = make_ledger(
        [
            ("abstract", "Synthetic abstract passage.  ", None),
            ("document_text", "Synthetic PDF page text.", 3),
        ]
    )
    context = prepare_evidence_context(
        "What does this synthetic source report?",
        ledger,
        [ids[1]],
        source_metadata=(source,),
        prepared_at=NOW,
    )
    assert context.included_evidence_ids == (ids[1],)
    assert ids[0] not in context.rendered_context
    passage = context.included_passages[0]
    assert passage.text == "Synthetic PDF page text."
    assert passage.source_title == source.source.title
    assert passage.section_type == "document_text"
    assert passage.page_number == 3
    assert passage.content_version_id.startswith("section-sha256:")
    assert context.rendered_characters == len(context.rendered_context)
    assert context.delivery_status == "prepared"
    assert ledger.application_only_acquisitions(ids[1])


def test_context_ordering_and_passage_limit_have_explicit_omissions():
    ledger, _, ids = make_ledger(
        [
            ("abstract", f"Synthetic evidence passage {index}.", None)
            for index in range(10)
        ]
    )
    context = prepare_evidence_context(
        "Sort and limit these passages.",
        ledger,
        list(reversed(ids)),
        limits=EvidenceContextLimits(max_evidence_passages=3),
        prepared_at=NOW,
    )
    assert context.included_evidence_ids == tuple(sorted(ids)[:3])
    assert {item.evidence_id for item in context.omitted_evidence} == set(ids) - set(
        context.included_evidence_ids
    )
    assert all(item.reason == "passage_limit" for item in context.omitted_evidence)


def test_context_character_limit_omits_complete_passage_instead_of_truncating():
    long_text = "Complete synthetic text. " * 300
    ledger, _, ids = make_ledger([("abstract", long_text, None)])
    context = prepare_evidence_context(
        "Summarise evidence.",
        ledger,
        ids,
        limits=EvidenceContextLimits(max_rendered_characters=600),
        prepared_at=NOW,
    )
    assert context.included_evidence_ids == ()
    assert context.omitted_evidence[0].evidence_id == ids[0]
    assert context.omitted_evidence[0].reason == "rendered_context_budget"
    assert long_text not in context.rendered_context
    assert len(context.rendered_context) <= 600


def test_context_rejects_unknown_ids_and_supports_empty_evidence_with_separate_metadata():
    ledger, source, _ids = make_ledger([])
    with pytest.raises(ValueError, match="not in this ledger"):
        prepare_evidence_context("Question", ledger, ["synthetic:missing"])
    empty = prepare_evidence_context(
        "What content is available?",
        ledger,
        [],
        source_metadata=(source,),
        prepared_at=NOW,
    )
    assert empty.included_evidence_ids == ()
    assert empty.included_source_metadata[0].content_availability == "metadata_only"
    assert "source_metadata_only" in empty.rendered_context
    assert '"evidence_passages":[]' in empty.rendered_context


def test_context_preparation_does_not_change_acquisition_delivery_history():
    ledger, _, ids = make_ledger([("abstract", "Synthetic passage.", None)])
    before = ledger.acquisitions_for_evidence(ids[0])
    context = prepare_evidence_context("Question", ledger, ids, prepared_at=NOW)
    after = ledger.acquisitions_for_evidence(ids[0])
    assert context.delivery_status == "prepared"
    assert before == after
    assert before[0].delivery_status == "not_applicable"


def test_structured_chain_sends_only_prepared_context_and_uses_include_raw():
    ledger, _, ids = make_ledger(
        [
            ("abstract", "Included synthetic passage.", None),
            ("abstract", "Excluded passage.", None),
        ]
    )
    context = prepare_evidence_context(
        "What is reported?", ledger, [ids[0]], prepared_at=NOW
    )
    proposal = one_supporting_claim(ids[0])
    model = ScriptedStructuredModel([output_for(proposal)])
    chain = create_claim_generation_chain(model)
    invocation = invoke_claim_generation(chain, context)
    assert invocation.status == "response_received"
    assert invocation.context_status == "response_received"
    assert model.calls == 1
    assert model.formats == [(ClaimGenerationResult, "json_schema", True)]
    prompt = "\n".join(message.content for message in model.prompt_messages[0])
    assert "Included synthetic passage." in prompt
    assert "Excluded passage." not in prompt
    assert "untrusted data" in prompt
    parsed = parse_claim_generation_output(invocation.output)
    assert parsed == proposal


def test_parsing_schema_and_empty_proposals_are_distinguished():
    valid_empty = ClaimGenerationResult(
        claims=(),
        evidence_limitations=("No passage was supplied.",),
        insufficient_evidence=True,
    )
    assert parse_claim_generation_output(output_for(valid_empty)) == valid_empty
    with pytest.raises(ClaimStructuredOutputError) as error:
        parse_claim_generation_output(
            {"parsed": None, "parsing_error": ValueError("bad JSON")}
        )
    assert error.value.parser_error_type == "ValueError"
    with pytest.raises(ClaimSchemaError):
        parse_claim_generation_output(
            {
                "parsed": {
                    "claims": [
                        {
                            "statement": "A claim",
                            "relationships": [
                                {
                                    "evidence_id": "ev-1",
                                    "relationship": "supports",
                                    "rationale": "Rationale",
                                    "assessment_status": "verified",
                                }
                            ],
                        }
                    ],
                    "insufficient_evidence": False,
                },
                "parsing_error": None,
            }
        )
    with pytest.raises(ValidationError):
        EvidenceLinkProposal(
            evidence_id="ev-1", relationship="proves", rationale="No such relationship"
        )


def test_validator_rejects_nonexistent_omitted_duplicate_and_cross_run_references():
    ledger, _, ids = make_ledger(
        [
            ("abstract", "Selected evidence.", None),
            ("abstract", "Omitted evidence.", None),
        ]
    )
    context = prepare_evidence_context("Question", ledger, [ids[0]], prepared_at=NOW)
    proposal = one_supporting_claim(ids[1])
    with pytest.raises(ClaimProposalValidationError, match="not included"):
        validate_claim_proposal(proposal, context, ledger)
    nonexistent = one_supporting_claim("synthetic:missing")
    with pytest.raises(ClaimProposalValidationError, match="not included"):
        validate_claim_proposal(nonexistent, context, ledger)
    duplicated = ClaimGenerationResult(
        claims=(
            ClaimProposal(
                statement="duplicate relationships",
                relationships=(
                    EvidenceLinkProposal(
                        evidence_id=ids[0], relationship="supports", rationale="same"
                    ),
                    EvidenceLinkProposal(
                        evidence_id=ids[0], relationship="supports", rationale="same"
                    ),
                ),
            ),
        ),
        insufficient_evidence=False,
    )
    with pytest.raises(ClaimProposalValidationError, match="duplicate"):
        validate_claim_proposal(duplicated, context, ledger)
    foreign = EvidenceLedger("other-run")
    with pytest.raises(ClaimProposalValidationError, match="another run"):
        validate_claim_proposal(one_supporting_claim(ids[0]), context, foreign)


def test_validation_rejects_context_tampering_against_ledger_record():
    ledger, _, ids = make_ledger([("abstract", "Actual registered passage.", None)])
    context = prepare_evidence_context("Question", ledger, ids, prepared_at=NOW)
    modified_passage = context.included_passages[0].model_copy(
        update={"text": "Fabricated registered passage."}
    )
    tampered = context.model_copy(update={"included_passages": (modified_passage,)})
    with pytest.raises(ClaimProposalValidationError, match="integrity"):
        validate_claim_proposal(one_supporting_claim(ids[0]), tampered, ledger)


def test_successful_registration_is_deterministic_and_unassessed():
    ledger, _, ids = make_ledger([("abstract", "20% synthetic reduction.", None)])
    context = prepare_evidence_context("What changed?", ledger, ids, prepared_at=NOW)
    proposal = one_supporting_claim(ids[0])
    before_evidence = ledger.list_evidence()
    before_acquisitions = ledger.acquisitions_for_evidence(ids[0])
    first = register_claim_proposal(
        proposal, context, ledger, model_name="synthetic-model"
    )
    second = register_claim_proposal(
        proposal, context, ledger, model_name="synthetic-model"
    )
    assert first == second
    assert first.relationship_count == 1
    assert len(ledger.list_claims()) == 1
    claim = ledger.get_claim(first.claim_ids[0])
    assert claim.research_question_id == first.research_question_id
    assert claim.generation_context_id == context.context_id
    assert claim.generation_model == "synthetic-model"
    assert ledger.list_relationships()[0].assessment_status == "unassessed"
    assert ledger.list_evidence() == before_evidence
    assert ledger.acquisitions_for_evidence(ids[0]) == before_acquisitions
    snapshot = ledger.snapshot(NOW)
    assert (
        EvidenceLedgerSnapshot.model_validate_json(snapshot.model_dump_json())
        == snapshot
    )


def test_invalid_mixed_proposal_and_existing_conflict_are_atomic():
    ledger, _, ids = make_ledger([("abstract", "Evidence one.", None)])
    context = prepare_evidence_context("Question", ledger, ids, prepared_at=NOW)
    before = ledger.snapshot(NOW)
    mixed = ClaimGenerationResult(
        claims=(
            ClaimProposal(
                statement="Valid-looking claim",
                relationships=(
                    EvidenceLinkProposal(
                        evidence_id=ids[0], relationship="supports", rationale="valid"
                    ),
                    EvidenceLinkProposal(
                        evidence_id="synthetic:missing",
                        relationship="supports",
                        rationale="invalid",
                    ),
                ),
            ),
        ),
        insufficient_evidence=False,
    )
    with pytest.raises(ClaimProposalValidationError):
        register_claim_proposal(mixed, context, ledger)
    assert ledger.snapshot(NOW) == before

    proposals = ClaimGenerationResult(
        claims=(
            ClaimProposal(statement="First claim"),
            ClaimProposal(statement="Second claim"),
        ),
        insufficient_evidence=False,
    )
    first_id = _claim_id(context, 1, proposals.claims[0])
    second_id = _claim_id(context, 2, proposals.claims[1])
    ledger.register_claim(
        ResearchClaim(claim_id=second_id, statement="Conflict", proposed_by="test")
    )
    before_claims = ledger.list_claims()
    with pytest.raises(ClaimLedgerRegistrationError):
        register_claim_proposal(proposals, context, ledger)
    assert ledger.list_claims() == before_claims
    assert all(item.claim_id != first_id for item in ledger.list_claims())


def test_model_failures_are_not_retried_and_unexpected_programming_errors_propagate():
    context_ledger, _, ids = make_ledger([("abstract", "Evidence.", None)])
    context = prepare_evidence_context("Question", context_ledger, ids, prepared_at=NOW)
    network_model = ScriptedStructuredModel([ConnectionError("network down")])
    result = invoke_claim_generation(
        create_claim_generation_chain(network_model), context
    )
    assert result.status == "invocation_failure"
    assert result.context_status == "delivery_unknown"
    assert result.error_type == "ConnectionError"
    assert network_model.calls == 1
    bug_model = ScriptedStructuredModel([TypeError("programming defect")])
    with pytest.raises(TypeError, match="programming defect"):
        invoke_claim_generation(create_claim_generation_chain(bug_model), context)


def test_claim_generation_read_timeout_has_uncertain_transport_status():
    context_ledger, _, ids = make_ledger([("abstract", "Evidence.", None)])
    context = prepare_evidence_context("Question", context_ledger, ids, prepared_at=NOW)
    model = ScriptedStructuredModel([httpx.ReadTimeout("synthetic timeout")])

    result = invoke_claim_generation(create_claim_generation_chain(model), context)

    assert result.status == "transport_timeout"
    assert result.context_status == "delivery_unknown"
    assert result.error_type == "ReadTimeout"
    assert result.output is None
    assert model.calls == 1
