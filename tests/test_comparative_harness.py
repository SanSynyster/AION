from collections import Counter

import pytest

from aion.comparative_benchmark import ModelFacingInput
from aion.comparative_harness import (
    CapturedEvidence,
    DirectLLMAdapter,
    ExecutionRecord,
    ExecutionStatus,
    FixedRetrievalAdapter,
    HarnessConfig,
    ProductionFixedAcquisition,
    append_jsonl,
    balanced_schedule,
    continuation_records,
    evaluate_numerical_record,
    fixed_policy,
    load_jsonl,
    paired_d_from_c,
    prepare_semantic_review_packet,
    state_digest,
)


class Model:
    def __init__(self, content="response"):
        self.content, self.prompts = content, []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return type("R", (), {"content": self.content})()


def test_a_direct_invocation_has_no_evidence_or_tools():
    model = Model("answer")
    record = DirectLLMAdapter(model, synthetic=True).execute(
        "Q", ModelFacingInput(question="question")
    )
    assert record.status == ExecutionStatus.COMPLETED
    assert record.response == "answer"
    assert record.evidence == []
    assert "tool" in model.prompts[0]
    assert record.resources["simulated_model_calls"] == 1


def test_a_preserves_claims_without_repair():
    model = Model("I calculated 80% using a tool")
    record = DirectLLMAdapter(model, synthetic=True).execute(
        "Q", ModelFacingInput(question="calculate")
    )
    assert "calculated 80%" in record.response


def test_c_adapter_factory_forces_verification_none(monkeypatch):
    from aion.research_run import ResearchRunConfig

    captured = {}

    def fake_run(question, config, _dependencies):
        captured["question"] = question
        captured["mode"] = config.verification_mode
        return {
            "run_id": "c",
            "rendered_markdown": "answer",
            "resource_measurements": {},
        }

    monkeypatch.setattr("aion.research_run.run_research", fake_run)
    # The class method imports the patched module symbol.
    from aion.comparative_harness import AutonomousResearchAdapter

    adapter = AutonomousResearchAdapter.from_research_dependencies(
        ResearchRunConfig(verification_mode="deterministic"), object()
    )
    result = adapter.execute("Q1", ModelFacingInput(question="original"))
    assert captured == {"question": "original", "mode": "none"}
    assert result.response == "answer"


def test_c_preserves_model_invocation_failure_as_model_failure():
    from aion.comparative_harness import AutonomousResearchAdapter

    def invoke(_question):
        error = RuntimeError("request interpretation timed out")
        error.execution_status = ExecutionStatus.MODEL_FAILURE
        error.original_error_type = "ReadTimeout"
        raise error

    record = AutonomousResearchAdapter(invoke).execute(
        "Q1", ModelFacingInput(question="original")
    )
    assert record.status == ExecutionStatus.MODEL_FAILURE
    assert record.resources["actual_model_calls"] == 1
    assert record.diagnostics[0]["error_type"] == "ReadTimeout"


def test_c_capture_preserves_evidence_and_execution_records():
    from aion.comparative_harness import AutonomousResearchAdapter

    result = {
        "run_id": "run-c",
        "rendered_markdown": "candidate",
        "resource_measurements": {"actual_model_calls": 3},
        "investigation_outcome": {
            "evidence_ledger": {
                "evidence": [
                    {
                        "evidence_id": "e-1",
                        "text": "actual passage",
                        "presented_to_model": True,
                        "section_was_truncated": False,
                        "passage": {
                            "source_id": "s-1",
                            "section_id": "sec-2",
                            "document_version": "v2",
                        },
                    }
                ]
            },
            "execution_outcomes": [
                {"action": "read_source_sections", "status": "completed"}
            ],
        },
    }
    record = AutonomousResearchAdapter(lambda _q: result, synthetic=True).execute(
        "Q1", ModelFacingInput(question="original")
    )
    assert record.evidence[0].text == "actual passage"
    assert record.evidence[0].version == "v2" and record.evidence[0].supplied_to_model
    assert record.execution_records[0]["record"]["status"] == "completed"


@pytest.mark.parametrize(
    "category",
    [
        "conceptual_knowledge",
        "single_numerical_operations",
        "dependent_numerical_operations",
        "insufficient_evidence",
    ],
)
def test_b_predefined_no_retrieval_categories(category):
    p = fixed_policy(category, "Q", [])
    assert p["retrieval"] is False and p["query"] is None


@pytest.mark.parametrize(
    "category",
    [
        "evidence_backed_research",
        "document_investigation",
        "comparative_scientific_research",
        "unsupported_operations",
    ],
)
def test_b_retrieval_uses_original_question(category):
    p = fixed_policy(category, "Original question", ["W42"])
    assert p["query"] == "Original question W42"
    assert p["adaptive_follow_up"] is False


def test_b_fixed_retrieval_captures_real_passage_and_selection():
    model = Model("grounded answer")
    seen = {}

    def retrieve(inp, policy):
        seen.update(policy)
        return {
            "provider_operations": 1,
            "evidence": [
                {
                    "evidence_id": "e1",
                    "source_id": "s1",
                    "text": "passage",
                    "locator": "§1",
                }
            ],
        }

    rec = FixedRetrievalAdapter(model, retrieve, synthetic=True).execute(
        "Q", ModelFacingInput(question="question"), category="evidence_backed_research"
    )
    assert rec.evidence[0].text == "passage" and rec.evidence[0].supplied_to_model
    assert "passage" in model.prompts[0]
    assert seen["search_limit"] == 5


def test_b_context_limits_and_omission_are_explicit():
    model = Model()
    rows = [
        {"evidence_id": "e1", "text": "abcdef", "title": "T", "locator": "p.1"},
        {"evidence_id": "e2", "text": "later"},
    ]
    adapter = FixedRetrievalAdapter(
        model,
        lambda *_: {"evidence": rows},
        config=HarnessConfig(evidence_passage_limit=1, evidence_character_limit=3),
        synthetic=True,
    )
    record = adapter.execute(
        "Q", ModelFacingInput(question="q"), category="evidence_backed_research"
    )
    assert record.evidence[0].text == "abcdef"
    assert record.evidence[0].model_visible_excerpt == "abc"
    assert record.evidence[0].truncated
    assert record.evidence[0].supplied_to_model
    assert record.evidence[1].omitted and not record.evidence[1].supplied_to_model


def test_b_no_retrieval_bypasses_provider():
    model = Model()

    def forbidden(*_):
        raise AssertionError("provider called")

    result = FixedRetrievalAdapter(model, forbidden, synthetic=True).execute(
        "Q", ModelFacingInput(question="x"), category="conceptual_knowledge"
    )
    assert result.status == ExecutionStatus.COMPLETED


def test_b_production_binding_is_no_network_on_fixed_no_retrieval_path():
    result = ProductionFixedAcquisition()(
        ModelFacingInput(question="Explain a concept"),
        fixed_policy("conceptual_knowledge", "Explain a concept", []),
    )
    assert result["provider_operations"] == 0
    assert result["evidence"] == []
    assert result["execution_records"] == []


def test_b_production_binding_uses_registered_tool_names_and_preserves_passages():
    from types import SimpleNamespace

    from aion.comparative_harness import ProductionFixedAcquisition
    from aion.retrieval.documents import ContentSection, InspectedSource
    from aion.retrieval.schemas import SearchRequest, SearchResponse, SearchResult

    class Provider:
        def __init__(self, name, source_id):
            self.name, self.provider, self.source_id, self.requests = (
                name,
                name,
                source_id,
                [],
            )

        def search(self, request: SearchRequest):
            self.requests.append(request)
            result = SearchResult(
                provider=self.name,
                source_id=self.source_id,
                title=f"{self.name} fixture",
                source_url=f"https://example.org/{self.source_id}",
                excerpt="metadata excerpt only",
                excerpt_type="search_snippet",
            )
            return SearchResponse(
                provider=self.name,
                query=request.query,
                requested_limit=request.limit,
                results=(result,),
            )

    class Inspector:
        def __init__(self, provider):
            self.provider = provider

        def inspect(self, source):
            return InspectedSource(
                source=source,
                retrieval_method="provider_metadata",
                content_availability="partial_document_content",
                sections=(
                    ContentSection(
                        section_id="body",
                        section_type="article_section",
                        heading="Body",
                        text="Substantive fixture passage, not a search snippet.",
                    ),
                ),
                provider_request_count=1,
                document_content_complete=False,
            )

    wikipedia = Provider("wikipedia", "12")
    scholarly = Provider("openalex", "W12")
    acquisition = ProductionFixedAcquisition(
        runtime_kwargs={
            "wikipedia_provider": wikipedia,
            "scholarly_provider": scholarly,
            "wikipedia_inspector": Inspector("wikipedia"),
            "openalex_inspector": Inspector("openalex"),
        }
    )
    result = acquisition(
        ModelFacingInput(question="Compare two concepts"),
        fixed_policy("evidence_backed_research", "Compare two concepts", []),
    )
    assert [request.query for request in wikipedia.requests] == ["Compare two concepts"]
    assert [request.query for request in scholarly.requests] == ["Compare two concepts"]
    assert len(result["evidence"]) == 2
    assert all(
        row["text"] == "Substantive fixture passage, not a search snippet."
        for row in result["evidence"]
    )
    from aion.production_research import ProductionResearchRuntime

    with ProductionResearchRuntime(
        wikipedia_provider=wikipedia,
        scholarly_provider=scholarly,
        wikipedia_inspector=Inspector("wikipedia"),
        openalex_inspector=Inspector("openalex"),
    ) as runtime:
        names = set(runtime.tools)
    assert {
        "search_wikipedia",
        "search_scholarly_literature",
        "inspect_source",
        "retrieve_document",
        "list_source_sections",
        "read_source_sections",
    } <= names
    # The other retrieval routes stay fixed and call the same registered tools.
    for category in ("comparative_scientific_research", "unsupported_operations"):
        acquisition(
            ModelFacingInput(question="Explain an operation"),
            fixed_policy(category, "Explain an operation", []),
        )
    document = acquisition(
        ModelFacingInput(
            question="Inspect this supplied work", supplied_source_references=["W12"]
        ),
        fixed_policy("document_investigation", "Inspect this supplied work", ["W12"]),
    )
    assert document["diagnostics"]["search_requests"] == 0
    assert document["evidence"][0]["source_id"] == "openalex:W12"

    class Fetcher:
        config = object()
        last_request_count = 1

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def fetch(self, location):
            assert location.expected_format == "pdf"
            return SimpleNamespace(
                detected_format="pdf",
                final_url="https://example.org/file.pdf",
                response_metadata={"last-modified": "fixture-v1"},
                request_http_statuses=(200,),
            )

    pdf_acquisition = ProductionFixedAcquisition(
        document_fetcher_factory=lambda **_: Fetcher(),
        pdf_extractor=lambda *_args, **_kwargs: SimpleNamespace(
            document_title="Synthetic PDF",
            sections=(
                SimpleNamespace(
                    section_id="page-2",
                    page_start=2,
                    heading="Method",
                    text="Synthetic page-level evidence.",
                    truncated=False,
                ),
            ),
        ),
    )
    pdf = pdf_acquisition(
        ModelFacingInput(
            question="Inspect the supplied PDF",
            supplied_source_references=["https://example.org/file.pdf"],
        ),
        fixed_policy(
            "document_investigation",
            "Inspect the supplied PDF",
            ["https://example.org/file.pdf"],
        ),
    )
    assert pdf["provider_operations"] == 1
    assert pdf["evidence"][0]["locator"] == "PDF page 2"
    assert pdf["evidence"][0]["version"] == "fixture-v1"


def test_d_direct_conceptual_response_has_no_verification_targets():
    from aion.comparative_harness import verify_research_run_state

    result = verify_research_run_state(
        {
            "response_path": "direct_conceptual",
            "original_question": "Explain a concept.",
            "direct_response": "A direct answer.",
        }
    )
    assert result["status"] == "not_applicable"
    assert result["procedural_status"] == "not_applicable"
    assert result["finding_status"] == "not_applicable"
    assert result["operations"] == 0


def test_d_empty_grounded_response_has_no_finding_verification_target():
    from aion.comparative_harness import verify_research_run_state
    from aion.synthesis import ResearchResponseContent, ValidatedResearchResponse

    question = "Use a tool to calculate the mean."
    response = ValidatedResearchResponse(
        question=question,
        content=ResearchResponseContent(),
        citations=(),
        evidence_aliases={},
        numerical_results=(),
        limitations=(),
        unresolved_gaps=(),
        unsupported_objectives=(),
        termination_reason="assessment_unavailable",
        investigation_outcome={},
    )
    state = {
        "run_id": "run-empty-candidate",
        "original_question": question,
        "response_path": "research",
        "grounded_response": response.model_dump(mode="json"),
        "investigation_outcome": {
            "source_workspace": {"sources": []},
            "evidence_ledger": {"evidence": []},
            "objectives": [],
            "initial_execution": {"requirements": [], "events": []},
        },
    }
    result = verify_research_run_state(state)
    assert result["finding_status"] == "not_applicable_no_candidate"
    assert result["verification"]["finding"]["findings"] == []


def test_d_procedural_verification_receives_question_and_extracted_requirements():
    from aion.comparative_harness import verify_research_run_state

    state = {
        "run_id": "run-d",
        "original_question": "Use a tool to calculate the mean of 2 and 4.",
        "response_path": "research",
        "rendered_markdown": "The tool returned 3.",
        "grounded_response": None,
        "investigation_outcome": {
            "termination_reason": "completed",
            "initial_execution": {
                "requirements": [
                    {
                        "requirement_id": "r-mean",
                        "description": "calculate mean",
                        "operation": "calculate_mean",
                        "origin": "explicit",
                        "supported": True,
                    }
                ],
                "events": [
                    {
                        "stage": "numeric_result",
                        "action": "calculate_mean",
                        "status": "completed",
                        "detail": "returned 3",
                    }
                ],
                "numerical_results": [
                    {
                        "result_id": "N1",
                        "operation": "calculate_mean",
                        "inputs": {"values": [2, 4]},
                        "value": 3,
                        "dependency_result_ids": [],
                        "status": "completed",
                    }
                ],
            },
            "objectives": [],
            "unsupported_objectives": [],
            "unresolved_gaps": [],
            "limitations": [],
            "source_workspace": {"sources": []},
            "evidence_ledger": {"evidence": []},
            "execution_outcomes": [],
            "assessment_history": [],
        },
    }
    result = verify_research_run_state(state)
    assert result["procedural_status"] == "completed"
    assert result["finding_status"] == "not_applicable_no_candidate"
    report = result["verification"]["procedural"]
    assert report["original_question"] == state["original_question"]
    assert [r["requirement_id"] for r in report["requirements"]] == ["r-mean"]
    assert result["operations"] == 1


def test_d_incomplete_numerical_fallback_keeps_procedure_unexecuted():
    from aion.comparative_harness import verify_research_run_state

    state = {
        "run_id": "run-d-incomplete",
        "original_question": "Use a tool to calculate mean and then percentage change.",
        "response_path": "research",
        "rendered_markdown": "The mean result is recorded.",
        "investigation_outcome": {
            "initial_execution": {
                "requirements": [
                    {
                        "requirement_id": "r-change",
                        "description": "calculate_percentage_change",
                        "operation": "calculate_percentage_change",
                        "origin": "explicit",
                        "supported": True,
                    }
                ],
                "events": [],
                "numerical_results": [],
            },
            "execution_history_complete": True,
            "objectives": [],
            "source_workspace": {"sources": []},
            "evidence_ledger": {"evidence": []},
            "execution_outcomes": [],
            "assessment_history": [],
        },
    }
    result = verify_research_run_state(state)
    report = result["verification"]["procedural"]
    assert report["requirements"][0]["status"] == "not_executed"
    assert result["finding_status"] == "not_applicable_no_candidate"


def test_b_evidence_research_has_two_frozen_fixed_search_slots():
    policy = fixed_policy("evidence_backed_research", "question", [])
    assert policy["max_search_requests"] == 2


def test_b_provider_failure_is_distinct():
    result = FixedRetrievalAdapter(
        Model(), lambda *_: (_ for _ in ()).throw(OSError("offline"))
    ).execute("Q", ModelFacingInput(question="x"), category="evidence_backed_research")
    assert result.status == ExecutionStatus.PROVIDER_FAILURE


def test_b_no_adaptive_follow_up():
    assert (
        fixed_policy("document_investigation", "q", [])["adaptive_follow_up"] is False
    )


def test_fixed_evidence_capture_records_digest_and_locator():
    e = CapturedEvidence.from_text("E1", "abc", source_id="S", locator="p.2")
    assert e.integrity_digest and e.locator == "p.2"


def test_schedule_has_72_primary_slots_and_all_six_permutations():
    rows = balanced_schedule([f"Q{i}" for i in range(24)])
    assert len(rows) == 72
    assert {r["permutation"] for r in rows} == {
        "ABC",
        "BCA",
        "CAB",
        "ACB",
        "CBA",
        "BAC",
    }
    assert Counter(r["permutation"] for r in rows) == Counter(
        {"ABC": 12, "BCA": 12, "CAB": 12, "ACB": 12, "CBA": 12, "BAC": 12}
    )


def test_schedule_each_architecture_each_position_eight_times():
    rows = balanced_schedule([f"Q{i}" for i in range(24)])
    counts = Counter((r["architecture_id"], r["position"]) for r in rows)
    assert all(counts[a, str(p)] == 8 for a in "ABC" for p in range(1, 4))


def test_schedule_one_of_each_primary_per_case():
    rows = balanced_schedule([f"Q{i}" for i in range(24)])
    for q in {r["case_id"] for r in rows}:
        assert {r["architecture_id"] for r in rows if r["case_id"] == q} == set("ABC")


def c_record(**update):
    base = {
        "run_id": "r",
        "record_id": "c",
        "case_id": "Q1",
        "architecture_id": "C",
        "benchmark_digest": "b",
        "configuration_digest": "c",
        "status": ExecutionStatus.COMPLETED,
        "question": "q",
        "response": "answer",
        "applicable_state": {
            "response": "answer",
            "evidence": [{"id": "e"}],
            "execution_records": [{"op": "mean"}],
            "requirements": ["r1"],
        },
        "resources": {"actual_model_calls": 4},
        "synthetic": True,
    }
    base.update(update)
    return ExecutionRecord(**base)


def test_d_inherits_c_content_and_cost():
    c = c_record()
    d = paired_d_from_c(
        c, deterministic_verifier=lambda s: {"status": "ok", "operations": 2}
    )
    assert d.response == c.response
    assert d.shared_evidence_ids == [item.evidence_id for item in c.evidence]
    assert d.shared_execution_record_count == len(c.execution_records)
    assert d.paired_from_record_id == c.record_id
    assert d.evidence == [] and d.execution_records == []
    assert (
        d.inherited_cost == c.resources
        and d.incremental_cost["actual_model_calls"] == 0
    )


def test_d_does_not_mutate_c_state():
    c = c_record()
    before = state_digest(c)

    def mutating_copy(state):
        state["new"] = "v"
        return {"operations": 1}

    paired_d_from_c(c, deterministic_verifier=mutating_copy)
    assert state_digest(c) == before


def test_d_makes_no_model_or_provider_calls():
    d = paired_d_from_c(c_record(), deterministic_verifier=lambda _: {"operations": 0})
    assert d.resources == {"actual_model_calls": 0, "provider_operations": 0}


def test_d_without_reconstructable_c_state_is_unavailable():
    d = paired_d_from_c(c_record(applicable_state=None))
    assert d.status == ExecutionStatus.UNAVAILABLE


def test_digest_stable_under_mapping_order():
    assert state_digest(c_record(applicable_state={"a": 1, "b": 2})) == state_digest(
        c_record(applicable_state={"b": 2, "a": 1})
    )


def test_record_json_serialization_roundtrip():
    r = c_record()
    assert ExecutionRecord.model_validate_json(r.model_dump_json()).case_id == "Q1"


def test_actual_execution_record_resources_unknown_remain_unknown():
    r = c_record(resources={"input_tokens": None, "usage_complete": False})
    assert r.resources["input_tokens"] is None


def test_jsonl_capture_flush_and_resume(tmp_path):
    p = tmp_path / "records.jsonl"
    r = c_record()
    append_jsonl(p, r)
    loaded = load_jsonl(p)
    assert len(loaded) == 1 and loaded[0].record_id == r.record_id


def test_continuation_skips_completed_and_failed_records_without_auto_retry():
    completed = c_record()
    failed = c_record(record_id="f", case_id="Q2", status=ExecutionStatus.MODEL_FAILURE)
    done = continuation_records([completed, failed], "b", "c")
    assert ("Q1", "C") in done and ("Q2", "C") in done


def test_continuation_rejects_frozen_identity_mismatch():
    with pytest.raises(ValueError):
        continuation_records([c_record()], "other", "c")


def test_completed_architecture_runs_not_duplicated_on_continuation():
    done = continuation_records([c_record()], "b", "c")
    assert ("Q1", "C") in done


@pytest.mark.parametrize(
    ("actual", "expected", "status"),
    [(80, 80, "correct"), (79, 80, "incorrect"), ("unknown", 80, "not_assessed")],
)
def test_deterministic_numerical_helper(actual, expected, status):
    assert evaluate_numerical_record(expected, actual) == status


def test_reference_criteria_not_present_in_model_facing_contract():
    inp = ModelFacingInput(question="Q", supplied_source_references=["W1"])
    assert set(inp.model_dump()) == {
        "question",
        "supplied_source_references",
        "retrieval_applicable",
    }
    assert "expected" not in inp.model_dump_json()


def test_setup_failure_is_not_model_failure():
    row = c_record(status=ExecutionStatus.SETUP_FAILURE)
    assert row.status != ExecutionStatus.MODEL_FAILURE


def test_execution_status_contract_distinguishes_failure_phases():
    assert (
        len(
            {
                ExecutionStatus.SETUP_FAILURE,
                ExecutionStatus.MODEL_FAILURE,
                ExecutionStatus.PROVIDER_FAILURE,
                ExecutionStatus.CAPTURE_FAILURE,
            }
        )
        == 4
    )


def test_fixed_source_policy_has_bounded_inspections():
    p = fixed_policy("evidence_backed_research", "question", [])
    assert p["inspection_limit"] == 3 and p["search_limit"] == 5


def test_architecture_d_shared_digest_exists():
    d = paired_d_from_c(c_record())
    assert len(d.shared_state_digest) == 64


def test_d_inherited_cost_not_counted_as_incremental():
    d = paired_d_from_c(c_record(resources={"actual_model_calls": 5}))
    assert d.inherited_cost["actual_model_calls"] == 5
    assert d.incremental_cost["actual_model_calls"] == 0


def test_unknown_actual_usage_is_not_coerced_to_zero():
    r = c_record(resources={"total_tokens": None})
    assert r.resources["total_tokens"] is None


def test_provider_evidence_preserves_content_for_review():
    record = FixedRetrievalAdapter(
        Model(),
        lambda *_: {"evidence": [{"evidence_id": "e", "text": "review excerpt"}]},
    ).execute("Q", ModelFacingInput(question="q"), category="evidence_backed_research")
    assert record.evidence[0].text == "review excerpt"


def test_semantic_review_packet_separates_evaluator_criteria():
    record = c_record()
    packet = prepare_semantic_review_packet(
        record, applicable_reference_criteria=[{"criterion_id": "r1"}]
    )
    assert packet["answer"] == record.response
    assert packet["applicable_reference_criteria"][0]["criterion_id"] == "r1"
    assert "architecture_id" not in packet
