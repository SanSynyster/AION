"""Run the final deterministic persistent-architecture controls."""

from __future__ import annotations

import importlib
import sys
import tempfile
from pathlib import Path

from aion.research_run import run_research
from aion.research_session_graph import build_persistent_research_graph
from aion.session_manager import ResearchSessionManager
from aion.sessions import InteractionPolicy, ResearchSession

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
fixture100 = importlib.import_module("100_persistent_research_graph")
fixture101 = importlib.import_module("101_resumable_research_investigation")
fixture107 = importlib.import_module("107_integrated_operation_recovery_evaluation")


def _numerical_operation_store() -> dict[str, object]:
    with tempfile.TemporaryDirectory(prefix="aion-84e-numerical-") as directory:
        root = Path(directory)
        with ResearchSessionManager(
            checkpoint_path=root / "checkpoints.sqlite",
            operation_path=root / "operations.sqlite",
            dependencies_factory=lambda: fixture100.make_dependencies("numerical"),
        ) as manager:
            template = fixture100._session(
                fixture100.NUMERICAL_QUESTION, "84e-numerical", "numerical"
            )
            manager.create_session(
                template.original_question,
                session_id=template.session_id,
                configuration=template.configuration,
                initial_progress=template.progress,
            )
            manager.execute(template.session_id)
            summary = manager.inspect(template.session_id)
            operations = manager.get_operation_history(template.session_id)
            return {
                "results": summary.numerical_results,
                "reported_physical_attempts": summary.physical_operation_attempt_count,
                "completed_attempts": summary.completed_operation_count,
                "operation_types": [row["operation_type"] for row in operations],
                "dependent_inputs": operations[-1]["resolved_inputs"],
                "dependency_references": operations[-1]["dependency_references"],
            }


def _depleted_budget_approval(
    *, resource_consumption: dict[str, int] | None = None, hard_limit: int = 1
) -> dict[str, object]:
    session_id = "84e-depleted-hard-budget"
    session = fixture101.make_session(session_id).model_copy(
        update={
            "interaction_policy": InteractionPolicy(
                profile="autonomous",
                resource_approval_thresholds={"action_dispatches": 0},
            ),
            "progress": {
                "require_intervention_before_next_unit": True,
                "proposed_operation_id": f"{session_id}:followup",
                "proposed_resource_estimate": {"action_dispatches": 1},
                "hard_resource_limits": {"action_dispatches": hard_limit},
                **(
                    {"resource_consumption": resource_consumption}
                    if resource_consumption is not None
                    else {}
                ),
            },
        }
    )
    graph = build_persistent_research_graph(fixture101.make_dependencies())
    config = {"configurable": {"thread_id": session_id}}
    result = graph.invoke({"session_json": session.to_json()}, config)
    final = ResearchSession.from_json(result["session_json"])
    return {
        "status": final.status,
        "termination_reason": final.termination_reason,
        "pending_intervention": final.pending_intervention is not None,
        "sources_preserved": len(final.source_workspace.entries)
        if final.source_workspace
        else 0,
        "actual_action_dispatches": (
            final.investigation_result.resources.get("production_actions", 0)
            if final.investigation_result
            else 0
        ),
        "configured_hard_limit": hard_limit,
        "prior_consumption": resource_consumption,
        "proposed_followup": 1,
    }


def _admissible_resource_approval() -> dict[str, object]:
    session_id = "84h-admissible-resource-approval"
    session = fixture101.make_session(session_id).model_copy(
        update={
            "interaction_policy": InteractionPolicy(
                profile="autonomous",
                resource_approval_thresholds={"action_dispatches": 0},
            ),
            "progress": {
                "require_intervention_before_next_unit": True,
                "proposed_operation_id": f"{session_id}:followup",
                "proposed_resource_estimate": {"action_dispatches": 1},
                "hard_resource_limits": {"action_dispatches": 2},
                "resource_consumption": {"action_dispatches": 0},
            },
        }
    )
    graph = build_persistent_research_graph(fixture101.make_dependencies())
    config = {"configurable": {"thread_id": session_id}}
    result = graph.invoke({"session_json": session.to_json()}, config)
    pending = ResearchSession.from_json(result["session_json"])
    return {
        "lifecycle": pending.status,
        "pending_type": pending.pending_intervention.intervention_type
        if pending.pending_intervention
        else None,
        "consumed_context": pending.pending_intervention.context.get("consumed")
        if pending.pending_intervention
        else None,
        "sources_preserved": len(pending.source_workspace.entries)
        if pending.source_workspace
        else 0,
    }


def run_evaluation() -> dict[str, object]:
    stage_controls = fixture100.run_example()
    matched = fixture101.run_example()
    nonpersistent_trace = run_research(
        fixture101.QUESTION,
        fixture101.make_session("84e-nonpersistent-trace").configuration,
        fixture101.make_dependencies(),
    )
    recoveries = {
        name: fixture107._measure(
            fixture107._run_session(f"84e-{name}", fail_on=operation)
        )["reused_results"]
        for name, operation in (
            ("initial_search", "search_scholarly_literature"),
            ("source_inspection", "inspect_source"),
            ("evidence_registration", "read_source_sections"),
        )
    }
    uninterrupted = fixture107._measure(fixture107._run_session("84e-reference"))
    recoveries["uninterrupted"] = uninterrupted["reused_results"]
    numerical = _numerical_operation_store()

    return {
        "matched_architecture_comparison": {
            "direct_conceptual": stage_controls["compatibility"]["direct"],
            "evidence_backed": stage_controls["compatibility"]["evidence"],
            "dependent_numerical": {
                "persistent_values": stage_controls["numerical"]["values"],
                "persistent_dependency_records": len(
                    stage_controls["numerical"]["step_records"]
                ),
                "persistent_operation_store_attempts": numerical[
                    "reported_physical_attempts"
                ],
                "nonpersistent_matched_run": "not present in the existing 83B compatibility fixture; cross-unit persistent dependency is separately not demonstrated",
            },
            "insufficient_information": "83D clarification fixture is persistent-only; no matched autonomous nonpersistent result is recorded",
            "unsupported_or_budget_limited": "84C budget control is a persistent recovery scenario; no matched nonpersistent fixture with equivalent limits is recorded",
            "comparison_scope": "Equivalent direct and evidence outcomes are inherited from 83B controls; numerical result and operation-store coverage are reported, but the exact cross-unit resumed numerical trajectory is not established.",
        },
        "invocation_accounting": {
            "historical_83c_nonpersistent_report": 9,
            "historical_83c_persistent_report": {
                "investigation_counter": 5,
                "synthesis": 1,
            },
            "corrected_nonpersistent_total": matched["nonpersistent"][
                "model_invocations"
            ],
            "persistent_investigation": matched["uninterrupted"]["model_invocations"],
            "persistent_plus_synthesis": matched["uninterrupted"][
                "total_model_invocations_including_synthesis"
            ],
            "nonpersistent_stages": nonpersistent_trace.resource_measurements.model_calls_by_stage,
            "explanation": (
                "Three deterministic research_assessment callback observations had "
                "model_invocations=0 but were counted as model calls by the nonpersistent "
                "aggregate. Invocation rows now carry their observed model-invocation "
                "count; the callbacks remain visible as zero-model-call stage observations."
            ),
        },
        "reuse_accounting": recoveries,
        "numerical_operation_store": numerical,
        "matched_evidence_outcome": {
            "nonpersistent": {
                "route": matched["nonpersistent"]["route"],
                "termination": matched["nonpersistent"]["termination"],
                "source_count": matched["nonpersistent"]["source_count"],
                "evidence_count": matched["nonpersistent"]["evidence_count"],
            },
            "persistent": {
                "route": "research",
                "termination": matched["uninterrupted"]["termination_reason"],
                "source_count": len(matched["uninterrupted"]["source_ids"]),
                "evidence_count": len(matched["uninterrupted"]["evidence_ids"]),
                "provider_requests": matched["uninterrupted"]["provider_requests"],
                "action_dispatches": matched["uninterrupted"]["action_dispatches"],
            },
            "note": "Matched substantive evidence outcome; trajectories and accounting boundaries are reported separately.",
        },
        "cross_unit_numerical_dependency": {
            "status": "not_demonstrated",
            "reason": (
                "The available deterministic numerical plan executes mean and percentage "
                "change as two dependent steps in one ResearchPlanExecutor invocation. "
                "The committed-unit fixture is evidence-backed and does not expose a "
                "numerical proposal split across units. No cross-unit success is inferred."
            ),
        },
        "depleted_budget_approval": _depleted_budget_approval(),
        "no_progress_restart": {
            "status": "threshold_not_reached",
            "threshold": 2,
            "observed_84d_counter": 1,
            "termination": "no_useful_supported_followup",
            "reason": "The actual runtime treats no_useful_action as terminal and exposes no continuation boundary, so the second unproductive unit cannot be run after restart without changing stopping semantics.",
        },
        "strict_serialization": {
            "status": "application_restoration_supported_with_history_warning_limitation",
            "note": "84D restored the authoritative JSON ResearchSession under strict mode; native historical checkpoint channels containing AION contracts remain a warning/blocked-history concern. This evaluation did not modify serializer policy or historical checkpoints.",
        },
        "fixture_boundary": "All models, resource values and source content are deterministic fixtures; synthetic evidence is not a scientific finding.",
    }


if __name__ == "__main__":
    import json

    print(json.dumps(run_evaluation(), indent=2, sort_keys=True, default=str))
