from __future__ import annotations

import json
import time
from types import SimpleNamespace

import httpx
import pytest

from aion.comparative_benchmark import ModelFacingInput
from aion.comparative_harness import (
    DirectLLMAdapter,
    ExecutionStatus,
    FixedRetrievalAdapter,
    ProductionFixedAcquisition,
)
from aion.evaluation.budget import (
    BudgetAdmissionRejected,
    BudgetAttemptJournal,
    BudgetCallerTimeout,
    BudgetedHTTPTransport,
    SharedExperimentBudget,
)


def test_shared_model_attempts_count_failures_and_reject_before_dispatch():
    budget = SharedExperimentBudget(
        max_model_attempts=2, max_provider_request_attempts=5, max_elapsed_seconds=10
    )
    assert budget.invoke_model(lambda: "A") == "A"
    with pytest.raises(ValueError):
        budget.invoke_model(lambda: (_ for _ in ()).throw(ValueError("model error")))
    assert budget.snapshot().model_attempts == 2
    called = False

    def should_not_run():
        nonlocal called
        called = True

    with pytest.raises(BudgetAdmissionRejected):
        budget.invoke_model(should_not_run)
    assert not called
    assert budget.snapshot().model_attempts == 2


def test_provider_budget_counts_actual_transport_requests_and_rejects_next():
    budget = SharedExperimentBudget(
        max_model_attempts=5, max_provider_request_attempts=1, max_elapsed_seconds=10
    )
    transport = BudgetedHTTPTransport(
        budget,
        httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True})),
    )
    with httpx.Client(transport=transport) as client:
        assert client.get("https://fixture.invalid/one").status_code == 200
        with pytest.raises(BudgetAdmissionRejected):
            client.get("https://fixture.invalid/two")
    assert budget.snapshot().provider_request_attempts == 1


def test_failed_provider_transport_attempt_consumes_request_allowance():
    budget = SharedExperimentBudget(
        max_model_attempts=1, max_provider_request_attempts=1, max_elapsed_seconds=10
    )

    def fail(request):
        raise httpx.ConnectError("synthetic provider failure", request=request)

    transport = BudgetedHTTPTransport(budget, httpx.MockTransport(fail))
    with httpx.Client(transport=transport) as client, pytest.raises(httpx.ConnectError):
        client.get("https://fixture.invalid/fail")
    assert budget.snapshot().provider_request_attempts == 1


def test_uncertain_provider_transport_failure_stops_later_dispatch():
    budget = SharedExperimentBudget(
        max_model_attempts=1, max_provider_request_attempts=2, max_elapsed_seconds=10
    )

    def uncertain(request):
        raise httpx.ReadTimeout("synthetic lost response", request=request)

    transport = BudgetedHTTPTransport(budget, httpx.MockTransport(uncertain))
    with httpx.Client(transport=transport) as client, pytest.raises(httpx.ReadTimeout):
        client.get("https://fixture.invalid/uncertain")
    assert budget.snapshot().provider_request_attempts == 1
    assert budget.stop_reason == "provider_request_outcome_uncertain"
    with pytest.raises(BudgetAdmissionRejected):
        budget.admit_provider_request()


def test_deadline_prevents_model_and_provider_dispatch():
    now = [100.0]
    budget = SharedExperimentBudget(
        max_model_attempts=5,
        max_provider_request_attempts=5,
        max_elapsed_seconds=4,
        clock=lambda: now[0],
    )
    assert budget.invoke_model(lambda: "before deadline") == "before deadline"
    now[0] = 104.0
    with pytest.raises(BudgetAdmissionRejected):
        budget.invoke_model(lambda: pytest.fail("dispatch after deadline"))
    with pytest.raises(BudgetAdmissionRejected):
        budget.admit_provider_request()
    assert budget.should_stop_scheduling
    assert budget.snapshot().model_attempts == 1
    assert budget.snapshot().provider_request_attempts == 0


def test_model_caller_wait_timeout_counts_attempt_and_is_uncertain_without_retry():
    budget = SharedExperimentBudget(
        max_model_attempts=3,
        max_provider_request_attempts=3,
        max_elapsed_seconds=1,
        max_model_caller_wait_seconds=0.01,
    )
    calls = []

    def slow_call():
        calls.append("started")
        time.sleep(0.05)
        return "late response"

    with pytest.raises(BudgetCallerTimeout):
        budget.invoke_model(slow_call)
    assert budget.snapshot().model_attempts == 1
    assert budget.stop_reason == "model_caller_wait_timed_out_uncertain"
    with pytest.raises(BudgetAdmissionRejected):
        budget.invoke_model(slow_call)
    time.sleep(0.06)
    assert calls == ["started"]


def test_remaining_deadline_caps_model_caller_wait():
    now = [0.0]
    budget = SharedExperimentBudget(
        max_model_attempts=3,
        max_provider_request_attempts=3,
        max_elapsed_seconds=2,
        max_model_caller_wait_seconds=180,
        clock=lambda: now[0],
    )
    assert budget.admit_model() == 2


def test_admission_journal_preserves_model_and_provider_attempt_outcomes(tmp_path):
    path = tmp_path / "budget.jsonl"
    budget = SharedExperimentBudget(
        max_model_attempts=3,
        max_provider_request_attempts=3,
        max_elapsed_seconds=5,
        admission_journal=BudgetAttemptJournal(path),
        run_id="supplementary-test",
    )
    with budget.execution_scope("slot-Q16-A-trial-1"):
        assert budget.invoke_model(lambda: "ok") == "ok"
    transport = BudgetedHTTPTransport(
        budget,
        httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True})),
    )
    with (
        budget.execution_scope("slot-Q16-B-trial-1"),
        httpx.Client(transport=transport) as client,
    ):
        assert client.get("https://fixture.invalid/request").status_code == 200

    rows = [json.loads(line) for line in path.read_text().splitlines()]
    admissions = [row for row in rows if row["event"] == "admission"]
    outcomes = [row for row in rows if row["event"] == "outcome"]
    assert [row["category"] for row in admissions] == [
        "model_invocation",
        "provider_http_request",
    ]
    assert [row["admission_order"] for row in admissions] == [1, 2]
    assert admissions[0]["execution_identity"] == "slot-Q16-A-trial-1"
    assert admissions[1]["execution_identity"] == "slot-Q16-B-trial-1"
    assert all(row["attempt_id"] for row in admissions)
    assert [row["status"] for row in outcomes] == ["completed", "completed"]


def test_model_worker_propagates_execution_identity_to_nested_provider_admission(
    tmp_path,
):
    path = tmp_path / "nested-provider-context.jsonl"
    budget = SharedExperimentBudget(
        max_model_attempts=2,
        max_provider_request_attempts=2,
        max_elapsed_seconds=5,
        admission_journal=path,
        run_id="nested-context-test",
    )
    transport = BudgetedHTTPTransport(
        budget,
        httpx.MockTransport(lambda request: httpx.Response(200, json={"ok": True})),
    )
    with (
        httpx.Client(transport=transport) as client,
        budget.execution_scope("slot-nested-model-provider"),
    ):
        response = budget.invoke_model(
            lambda: client.get("https://fixture.invalid/nested")
        )
    assert response.status_code == 200
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    admissions = [row for row in rows if row["event"] == "admission"]
    assert [row["category"] for row in admissions] == [
        "model_invocation",
        "provider_http_request",
    ]
    assert [row["execution_identity"] for row in admissions] == [
        "slot-nested-model-provider",
        "slot-nested-model-provider",
    ]


def test_uncertain_model_attempt_is_durably_preserved_without_retry(tmp_path):
    path = tmp_path / "uncertain-budget.jsonl"
    budget = SharedExperimentBudget(
        max_model_attempts=2,
        max_provider_request_attempts=0,
        max_elapsed_seconds=1,
        max_model_caller_wait_seconds=0.005,
        admission_journal=path,
        run_id="supplementary-uncertain-test",
    )
    with (
        budget.execution_scope("slot-Q19-C-trial-1"),
        pytest.raises(BudgetCallerTimeout),
    ):
        budget.invoke_model(lambda: time.sleep(0.05))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["event"] for row in rows] == ["admission", "outcome"]
    assert [row["status"] for row in rows] == ["admitted", "uncertain"]
    assert rows[0]["attempt_id"] == rows[1]["attempt_id"]
    assert rows[0]["execution_identity"] == "slot-Q19-C-trial-1"
    assert budget.snapshot().model_attempts == 1


def test_uncertain_provider_attempt_has_durable_admission_and_outcome(tmp_path):
    path = tmp_path / "provider-uncertain.jsonl"
    budget = SharedExperimentBudget(
        max_model_attempts=0,
        max_provider_request_attempts=2,
        max_elapsed_seconds=1,
        admission_journal=path,
        run_id="supplementary-provider-test",
    )

    def uncertain(request):
        raise httpx.ReadTimeout("synthetic lost response", request=request)

    transport = BudgetedHTTPTransport(budget, httpx.MockTransport(uncertain))
    with (
        budget.execution_scope("slot-Q16-B-trial-1"),
        httpx.Client(transport=transport) as client,
        pytest.raises(httpx.ReadTimeout),
    ):
        client.get("https://fixture.invalid/uncertain")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [row["event"] for row in rows] == ["admission", "outcome"]
    assert [row["status"] for row in rows] == ["admitted", "uncertain"]
    assert rows[0]["category"] == "provider_http_request"
    assert rows[0]["attempt_id"] == rows[1]["attempt_id"]
    assert rows[0]["execution_identity"] == "slot-Q16-B-trial-1"
    assert budget.snapshot().provider_request_attempts == 1


def test_fixed_acquisition_document_fetcher_uses_shared_guarded_client(monkeypatch):
    import aion.production_research
    import aion.retrieval

    budget = SharedExperimentBudget(
        max_model_attempts=2,
        max_provider_request_attempts=4,
        max_elapsed_seconds=5,
    )
    acquired_clients = []

    class Fetcher:
        def __init__(self, *, client, config=None):
            acquired_clients.append(client)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

    class Workspace:
        def __init__(self):
            self.search_http_requests = 0
            self.inspection_http_requests = 0
            self.document_http_requests = 0
            self.events = []

    class Runtime:
        def __init__(self, **kwargs):
            self.workspace = Workspace()

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def _invoke_tool(self, *_args, **_kwargs):
            return "", {"candidate_source_ids": []}

    monkeypatch.setattr(aion.production_research, "ProductionResearchRuntime", Runtime)
    monkeypatch.setattr(aion.retrieval, "DocumentFetcher", Fetcher)
    acquisition = ProductionFixedAcquisition(provider_budget=budget)
    acquired_clients.clear()
    try:
        acquisition(
            ModelFacingInput(question="synthetic evidence-backed question"),
            {
                "retrieval": True,
                "query": "synthetic evidence-backed question",
                "category": "evidence_backed_research",
                "search_limit": 5,
                "inspection_limit": 3,
                "document_page_limit": 2,
                "max_search_requests": 1,
            },
        )
        assert acquired_clients == [acquisition._budgeted_provider_client]
        assert isinstance(acquired_clients[0]._transport, BudgetedHTTPTransport)
    finally:
        acquisition.close()


def test_direct_and_fixed_model_boundaries_share_the_same_budget():
    class Model:
        model = "scripted"

        def __init__(self):
            self.calls = 0

        def invoke(self, _prompt):
            self.calls += 1
            return SimpleNamespace(content="scripted answer")

    budget = SharedExperimentBudget(
        max_model_attempts=1,
        max_provider_request_attempts=2,
        max_elapsed_seconds=5,
    )
    model_a = Model()
    record_a = DirectLLMAdapter(model_a, invocation_guard=budget).execute(
        "Q", ModelFacingInput(question="A deterministic question.")
    )
    model_b = Model()
    record_b = FixedRetrievalAdapter(
        model_b,
        lambda *_: {},
        invocation_guard=budget,
    ).execute(
        "Q",
        ModelFacingInput(question="Another deterministic question."),
        category="single_numerical_operations",
    )
    assert record_a.status == ExecutionStatus.COMPLETED
    assert record_b.status == ExecutionStatus.SETUP_FAILURE
    assert model_a.calls == 1 and model_b.calls == 0
    assert budget.snapshot().model_attempts == 1


def test_direct_adapter_preserves_timeout_as_interrupted_not_confirmed_failure():
    class SlowModel:
        model = "scripted-slow"

        def __init__(self):
            self.calls = 0

        def invoke(self, _prompt):
            self.calls += 1
            time.sleep(0.04)
            return SimpleNamespace(content="late")

    budget = SharedExperimentBudget(
        max_model_attempts=3,
        max_provider_request_attempts=1,
        max_elapsed_seconds=1,
        max_model_caller_wait_seconds=0.005,
    )
    model = SlowModel()
    record = DirectLLMAdapter(model, invocation_guard=budget).execute(
        "Q", ModelFacingInput(question="synthetic timeout")
    )
    time.sleep(0.05)
    assert record.status == ExecutionStatus.INTERRUPTED
    assert record.diagnostics[0]["server_cancellation_confirmed"] is False
    assert budget.snapshot().model_attempts == 1
    assert model.calls == 1
