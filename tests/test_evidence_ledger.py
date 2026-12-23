from datetime import UTC, datetime

import pytest
from langchain_core.messages import ToolMessage
from pydantic import ValidationError

from aion.evidence import EvidenceLink, ResearchClaim, make_evidence_record
from aion.evidence_ledger import (
    EvidenceConflictError,
    EvidenceLedger,
    EvidenceLedgerSnapshot,
    EvidenceReferenceError,
    UnknownClaimError,
    UnknownEvidenceError,
)
from aion.retrieval.documents import (
    ContentSection,
    InspectedSource,
    SourceLocation,
    SourceReference,
)
from aion.retrieval.errors import UnknownSectionError
from aion.retrieval.inspection_tools import create_inspection_retrieval_tools
from aion.retrieval.workspace import SourceWorkspace
from aion.tool_execution import execute_tool_call


class FakeProvider:
    def __init__(self, provider):
        self.provider = provider

    def search(self, _request):
        raise AssertionError("the read-only tool fixture must not search")


class FakeInspector:
    def __init__(self, provider):
        self.provider = provider

    def inspect(self, _reference):
        raise AssertionError("the read-only tool fixture must not inspect")


def inspected_source(sections=None, *, version="r17", provider="wikipedia"):
    reference = SourceReference(
        provider=provider,
        provider_source_id="source-1",
        title="Synthetic source",
        canonical_url=f"https://{provider}.example/source-1",
    )
    sections = tuple(
        sections
        or (
            ContentSection(
                section_id="intro",
                section_type="article_section",
                text="Synthetic passage starts here; continuation follows. " * 8,
                heading="Introduction",
                source_location_url=reference.canonical_url,
            ),
            ContentSection(
                section_id="methods",
                section_type="article_section",
                text="A separate synthetic method section.",
                heading="Methods",
                source_location_url=reference.canonical_url,
            ),
        )
    )
    return InspectedSource(
        source=reference,
        revision_id=version,
        retrieval_method="provider_inspection",
        content_availability="partial_document_content",
        sections=sections,
        document_content_complete=False,
        limitations=("Synthetic fixture only.",),
    )


def workspace_for(source=None, *, run_id="run-a"):
    source = source or inspected_source()
    workspace = SourceWorkspace(run_id=run_id)
    key = workspace.seed(source.source, "synthetic test fixture")
    entry = workspace.resolve(key)
    workspace.replace_inspection(entry, source)
    return workspace


def read_tool_result(
    workspace, *, section_ids, offsets=None, max_chars=6000, call_id="call-1"
):
    tools = create_inspection_retrieval_tools(
        workspace=workspace,
        wikipedia_provider=FakeProvider("wikipedia"),
        scholarly_provider=FakeProvider("openalex"),
        wikipedia_inspector=FakeInspector("wikipedia"),
        openalex_inspector=FakeInspector("openalex"),
        document_fetcher=object(),
    )
    tool_map = {tool.name: tool for tool in tools}
    message = execute_tool_call(
        {
            "name": "read_source_sections",
            "args": {
                "source_id": "wikipedia:source-1",
                "section_ids": section_ids,
                "offsets": offsets or {},
                "max_chars": max_chars,
            },
            "id": call_id,
            "type": "tool_call",
        },
        tool_map,
    )
    assert isinstance(message, ToolMessage)
    return message


def test_empty_independent_ledgers_and_snapshot_ownership():
    left = EvidenceLedger("run-a")
    right = EvidenceLedger("run-b")
    assert left.snapshot().evidence == ()
    assert left.snapshot().run_id != right.snapshot().run_id
    claim = ResearchClaim(
        claim_id="c1", statement="Synthetic claim", proposed_by="test"
    )
    left.register_claim(claim)
    snapshot = left.snapshot(datetime(2026, 1, 1, tzinfo=UTC))
    dumped = snapshot.model_dump()
    dumped["claims"] = ()
    assert left.get_claim("c1") == claim
    assert right.list_claims() == ()
    assert (
        EvidenceLedgerSnapshot.model_validate_json(snapshot.model_dump_json())
        == snapshot
    )


def test_registers_and_deduplicates_exact_application_evidence():
    source = inspected_source()
    section = source.sections[0]
    record = make_evidence_record(source, section, 0, 18)
    ledger = EvidenceLedger("run-a")
    first = ledger.register_evidence(record, source=source, section=section)
    again = ledger.register_evidence(record, source=source, section=section)
    assert first == again == record.evidence_id
    assert len(ledger.list_evidence()) == 1
    assert len(ledger.acquisitions_for_evidence(first)) == 1
    assert ledger.application_only_acquisitions(first)


def test_rejects_mismatched_source_section_version_text_and_atomic_batch():
    source = inspected_source()
    section = source.sections[0]
    record = make_evidence_record(source, section, 0, 18)
    ledger = EvidenceLedger("run-a")
    other_source = inspected_source(provider="openalex")
    with pytest.raises(EvidenceReferenceError, match="source"):
        ledger.register_evidence(record, source=other_source, section=section)
    changed = section.model_copy(update={"text": "changed text with same section ID"})
    changed_source = source.model_copy(update={"sections": (changed,)})
    with pytest.raises(EvidenceReferenceError, match="does not match"):
        ledger.register_evidence(record, source=changed_source, section=changed)
    other_version = source.model_copy(update={"revision_id": "r18"})
    with pytest.raises(EvidenceReferenceError, match="version"):
        ledger.register_evidence(record, source=other_version, section=section)

    valid = make_evidence_record(source, section, 20, 28)
    inconsistent = record.model_copy(update={"text": "fabricated passage"})
    with pytest.raises(EvidenceReferenceError):
        ledger.register_evidence_batch(
            (
                (valid, source, section, None),
                (inconsistent, source, section, None),
            )
        )
    assert ledger.list_evidence() == ()


def test_conflicting_reuse_of_deterministic_evidence_id_is_rejected():
    source = inspected_source()
    section = source.sections[0]
    record = make_evidence_record(source, section, 0, 18)
    ledger = EvidenceLedger("run-a")
    ledger.register_evidence(record, source=source, section=section)
    different = make_evidence_record(source, section, 18, 28).model_copy(
        update={"evidence_id": record.evidence_id}
    )
    with pytest.raises(EvidenceConflictError, match="conflicts"):
        ledger.register_evidence(different, source=source, section=section)


def test_identical_text_from_different_sources_and_versions_remains_distinct():
    one = inspected_source(version="v1")
    two = one.model_copy(update={"revision_id": "v2"})
    section = one.sections[0]
    first = make_evidence_record(one, section, 0, 18)
    second = make_evidence_record(two, section, 0, 18)
    other_source = inspected_source(provider="openalex", version="v1")
    third = make_evidence_record(other_source, other_source.sections[0], 0, 18)
    ledger = EvidenceLedger("run-a")
    for record, source in ((first, one), (second, two), (third, other_source)):
        ledger.register_evidence(record, source=source, section=source.sections[0])
    assert len(ledger.list_evidence()) == 3


def test_registers_abstract_and_pdf_page_with_provenance():
    abstract_section = ContentSection(
        section_id="abstract-1",
        section_type="abstract",
        text="Synthetic scholarly abstract passage.",
    )
    abstract_reference = SourceReference(
        provider="openalex",
        provider_source_id="W-abstract",
        title="Synthetic abstract source",
        canonical_url="https://openalex.example/W-abstract",
    )
    abstract_source = InspectedSource(
        source=abstract_reference,
        retrieval_method="provider_inspection",
        content_availability="abstract_available",
        sections=(abstract_section,),
    )
    abstract_ledger = EvidenceLedger("abstract-run")
    abstract_record = make_evidence_record(abstract_source, abstract_section, 0, 9)
    abstract_id = abstract_ledger.register_evidence(
        abstract_record, source=abstract_source, section=abstract_section
    )
    assert abstract_ledger.get_evidence(abstract_id).passage.section_type == "abstract"

    location = SourceLocation(
        url="https://repository.example/submitted.pdf",
        location_type="repository_copy",
        expected_format="pdf",
        version="submitted_manuscript",
        provenance="synthetic repository record",
    )
    page = ContentSection(
        section_id="pdf-page-2",
        section_type="document_text",
        text="Synthetic PDF page evidence.",
        page_start=2,
        page_end=2,
        source_location_url=location.url,
    )
    pdf_source = inspected_source(
        (page,), provider="openalex", version=None
    ).model_copy(
        update={
            "document_format": "pdf",
            "document_page_count": 2,
            "document_pages_processed": 2,
            "locations": (location,),
        }
    )
    pdf_ledger = EvidenceLedger("pdf-run")
    pdf_record = make_evidence_record(pdf_source, page, 0, len(page.text))
    pdf_id = pdf_ledger.register_evidence(pdf_record, source=pdf_source, section=page)
    pdf_reference = pdf_ledger.get_evidence(pdf_id).passage
    assert pdf_reference.page_number == 2
    assert pdf_reference.source_location_url == location.url
    assert pdf_reference.content_version_kind == "reported_document_version"


def test_repeated_tool_read_observations_deduplicate_without_overwrite():
    source = inspected_source()
    workspace = workspace_for(source)
    ledger = EvidenceLedger(workspace.run_id)
    tool_result = read_tool_result(
        workspace, section_ids=["intro"], max_chars=350, call_id="call-read-1"
    )
    assert tool_result.status == "success"
    assert len(tool_result.artifact["passages"]) == 1
    ref = tool_result.artifact["passages"][0]
    assert ref["offset_start"] == 0
    assert ref["offset_end"] < ref["total_characters"]
    ids = ledger.register_section_read_result(
        workspace,
        content=tool_result.content,
        artifact=tool_result.artifact,
        tool_call_id=tool_result.tool_call_id,
        expected_tool_call_id="call-read-1",
        observed_at=datetime(2026, 1, 1, tzinfo=UTC),
    )
    repeated = ledger.register_section_read_result(
        workspace,
        content=tool_result.content,
        artifact=tool_result.artifact,
        tool_call_id=tool_result.tool_call_id,
        expected_tool_call_id="call-read-1",
        observed_at=datetime(2026, 1, 2, tzinfo=UTC),
    )
    assert repeated == ids
    assert len(ledger.list_evidence()) == 1
    acquisitions = ledger.acquisitions_for_evidence(ids[0])
    assert len(acquisitions) == 1
    assert acquisitions[0].content_prepared_for_model
    assert acquisitions[0].delivery_status == "unknown"
    assert not acquisitions[0].presented_to_model
    assert acquisitions[0].delivery_unconfirmed
    assert not acquisitions[0].application_only
    assert acquisitions[0].acquired_at == datetime(2026, 1, 1, tzinfo=UTC)
    assert ledger.get_evidence(ids[0]).passage.start_offset == 0
    separate_read = read_tool_result(
        workspace, section_ids=["intro"], max_chars=350, call_id="call-read-2"
    )
    separate_ids = ledger.register_section_read_result(
        workspace,
        content=separate_read.content,
        artifact=separate_read.artifact,
        tool_call_id=separate_read.tool_call_id,
        observed_at=datetime(2026, 1, 3, tzinfo=UTC),
    )
    assert separate_ids == ids
    acquisitions = ledger.acquisitions_for_evidence(ids[0])
    assert len(acquisitions) == 2
    assert {item.tool_call_id for item in acquisitions} == {
        "call-read-1",
        "call-read-2",
    }


def test_application_only_then_delivered_read_adds_observation_without_relabeling():
    source = inspected_source()
    section = source.sections[0]
    ledger = EvidenceLedger("run-a")
    workspace = workspace_for(source, run_id="run-a")
    result = read_tool_result(
        workspace,
        section_ids=["intro"],
        offsets={"intro": 0},
        max_chars=350,
        call_id="call-visible",
    )
    span = result.artifact["passages"][0]
    app_record = make_evidence_record(
        source, section, span["offset_start"], span["offset_end"]
    )
    evidence_id = ledger.register_evidence(app_record, source=source, section=section)
    ledger.register_section_read_result(
        workspace,
        content=result.content,
        artifact=result.artifact,
        tool_call_id=result.tool_call_id,
        delivery_status="delivered",
    )
    assert len(ledger.list_evidence()) == 1
    assert not ledger.get_evidence(evidence_id).presented_to_model
    assert len(ledger.application_only_acquisitions(evidence_id)) == 1
    visible = ledger.model_visible_acquisitions(evidence_id)
    assert len(visible) == 1 and visible[0].tool_call_id == "call-visible"


def test_read_adapter_supports_multiple_sections_and_continuation_spans():
    source = inspected_source()
    workspace = workspace_for(source)
    ledger = EvidenceLedger(workspace.run_id)
    first = read_tool_result(
        workspace,
        section_ids=["intro", "methods"],
        max_chars=600,
        call_id="call-multi",
    )
    ids = ledger.register_section_read_result(
        workspace,
        content=first.content,
        artifact=first.artifact,
        tool_call_id=first.tool_call_id,
    )
    assert len(ids) == 2
    first_passage = first.artifact["passages"][0]
    continuation = read_tool_result(
        workspace,
        section_ids=["intro"],
        offsets={"intro": first_passage["continuation_offset"]},
        max_chars=350,
        call_id="call-continuation",
    )
    continuation_ids = ledger.register_section_read_result(
        workspace,
        content=continuation.content,
        artifact=continuation.artifact,
        tool_call_id=continuation.tool_call_id,
    )
    assert len(continuation_ids) == 1
    assert continuation_ids[0] != ids[0]
    assert (
        ledger.get_evidence(continuation_ids[0]).passage.start_offset
        == first_passage["continuation_offset"]
    )


def test_adapter_rejects_malformed_delivery_and_does_not_register_failure_or_inventory():
    source = inspected_source()
    workspace = workspace_for(source)
    ledger = EvidenceLedger(workspace.run_id)
    result = read_tool_result(workspace, section_ids=["intro"])
    with pytest.raises(EvidenceReferenceError, match="call ID"):
        ledger.register_section_read_result(
            workspace,
            content=result.content,
            artifact=result.artifact,
            tool_call_id=result.tool_call_id,
            expected_tool_call_id="different-call",
        )
    with pytest.raises(EvidenceReferenceError, match="does not contain"):
        ledger.register_section_read_result(
            workspace,
            content="not the tool result",
            artifact=result.artifact,
            tool_call_id=result.tool_call_id,
        )
    bad_artifact = dict(result.artifact)
    bad_artifact["passages"] = [dict(result.artifact["passages"][0], offset_end=99999)]
    with pytest.raises(EvidenceReferenceError):
        ledger.register_section_read_result(
            workspace,
            content=result.content,
            artifact=bad_artifact,
            tool_call_id=result.tool_call_id,
        )
    assert (
        ledger.register_section_read_result(
            workspace,
            content=result.content,
            artifact=result.artifact,
            tool_call_id=result.tool_call_id,
            status="error",
        )
        == ()
    )
    assert (
        ledger.register_section_read_result(
            workspace,
            content="",
            artifact=result.artifact,
            tool_call_id=result.tool_call_id,
        )
        == ()
    )
    assert ledger.list_evidence() == ()


def test_section_inventory_and_unknown_section_do_not_register_evidence():
    source = inspected_source()
    workspace = workspace_for(source)
    ledger = EvidenceLedger(workspace.run_id)
    tools = create_inspection_retrieval_tools(
        workspace=workspace,
        wikipedia_provider=FakeProvider("wikipedia"),
        scholarly_provider=FakeProvider("openalex"),
        wikipedia_inspector=FakeInspector("wikipedia"),
        openalex_inspector=FakeInspector("openalex"),
        document_fetcher=object(),
    )
    tool_map = {tool.name: tool for tool in tools}
    inventory = execute_tool_call(
        {
            "name": "list_source_sections",
            "args": {"source_id": "wikipedia:source-1"},
            "id": "list-1",
            "type": "tool_call",
        },
        tool_map,
    )
    assert inventory.status == "success"
    assert ledger.list_evidence() == ()
    with pytest.raises(EvidenceReferenceError, match="malformed"):
        ledger.register_section_read_result(
            workspace,
            content=inventory.content,
            artifact=inventory.artifact,
            tool_call_id=inventory.tool_call_id,
        )

    read = read_tool_result(workspace, section_ids=["intro"])
    bad = dict(read.artifact)
    bad["passages"] = [dict(read.artifact["passages"][0], section_id="missing")]
    with pytest.raises(UnknownSectionError, match="section ID"):
        ledger.register_section_read_result(
            workspace,
            content=read.content,
            artifact=bad,
            tool_call_id=read.tool_call_id,
        )
    assert ledger.list_evidence() == ()


def test_wrong_run_id_and_malformed_hash_cannot_register():
    source = inspected_source()
    workspace = workspace_for(source, run_id="workspace-run")
    ledger = EvidenceLedger("other-run")
    result = read_tool_result(workspace, section_ids=["intro"])
    with pytest.raises(EvidenceReferenceError, match="run IDs"):
        ledger.register_section_read_result(
            workspace,
            content=result.content,
            artifact=result.artifact,
            tool_call_id=result.tool_call_id,
        )
    matching = EvidenceLedger("workspace-run")
    artifact = dict(result.artifact)
    artifact["passages"] = [dict(result.artifact["passages"][0], passage_sha256="bad")]
    with pytest.raises(EvidenceReferenceError, match="malformed"):
        matching.register_section_read_result(
            workspace,
            content=result.content,
            artifact=artifact,
            tool_call_id=result.tool_call_id,
        )
    assert matching.list_evidence() == ()


def test_claim_and_relationship_registration_integrity_and_duplicates():
    source = inspected_source()
    section = source.sections[0]
    record = make_evidence_record(source, section, 0, 18)
    ledger = EvidenceLedger("run-a")
    evidence_id = ledger.register_evidence(record, source=source, section=section)
    claim = ResearchClaim(
        claim_id="claim-1", statement="Synthetic proposition", proposed_by="test"
    )
    unlinked = ResearchClaim(
        claim_id="claim-2", statement="No relation yet", proposed_by="test"
    )
    ledger.register_claim(claim)
    assert ledger.register_claim(claim) == claim.claim_id
    ledger.register_claim(unlinked)
    with pytest.raises(EvidenceConflictError, match="claim ID"):
        ledger.register_claim(claim.model_copy(update={"statement": "conflict"}))
    supporting = EvidenceLink(
        claim_id=claim.claim_id,
        evidence_id=evidence_id,
        relationship="supports",
        rationale="Proposed only",
    )
    contradictory = EvidenceLink(
        claim_id=claim.claim_id,
        evidence_id=evidence_id,
        relationship="contradicts",
    )
    ledger.register_relationship(supporting)
    ledger.register_relationship(supporting)
    ledger.register_relationship(contradictory)
    assert len(ledger.relationships_for_claim(claim.claim_id)) == 2
    assert (
        ledger.relationships_for_claim(claim.claim_id)[0].assessment_status
        == "unassessed"
    )
    assert [item.claim_id for item in ledger.claims_without_relationships()] == [
        "claim-2"
    ]
    with pytest.raises(UnknownEvidenceError):
        ledger.register_relationship(
            EvidenceLink(
                claim_id=claim.claim_id,
                evidence_id="ev:missing",
                relationship="supports",
            )
        )
    with pytest.raises(UnknownClaimError):
        ledger.register_relationship(
            EvidenceLink(
                claim_id="missing",
                evidence_id=evidence_id,
                relationship="supports",
            )
        )
    with pytest.raises(ValidationError):
        EvidenceLink.model_validate(
            supporting.model_dump() | {"assessment_status": "verified"}
        )


def test_snapshot_is_deterministically_ordered_and_serializable():
    source = inspected_source()
    section = source.sections[0]
    ledger = EvidenceLedger("run-a")
    for start in (20, 0):
        record = make_evidence_record(source, section, start, start + 8)
        ledger.register_evidence(record, source=source, section=section)
    ledger.register_claim(
        ResearchClaim(claim_id="z", statement="Zed", proposed_by="test")
    )
    ledger.register_claim(
        ResearchClaim(claim_id="a", statement="Aye", proposed_by="test")
    )
    snapshot = ledger.snapshot(datetime(2026, 1, 1, tzinfo=UTC))
    assert [item.claim_id for item in snapshot.claims] == ["a", "z"]
    assert [item.evidence_id for item in snapshot.evidence] == sorted(
        item.evidence_id for item in snapshot.evidence
    )
    restored = EvidenceLedgerSnapshot.model_validate_json(snapshot.model_dump_json())
    assert restored == snapshot
