"""End-to-end natural-language-to-executable-plan research workflow."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from time import perf_counter
from typing import Annotated, Literal, TypedDict
from uuid import uuid4

from langchain_core.exceptions import LangChainException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field

from aion.classification import EVIDENCE_POLICY, create_classification_chain
from aion.config import ModelConfig
from aion.evidence_agent import StructuralClaimAssessment, assess_ledger_structure
from aion.evidence_ledger import EvidenceLedgerSnapshot
from aion.graphs import extract_usage, route_analysis
from aion.models import create_chat_model
from aion.plan_compilation import (
    PlanCompilationLimits,
    PlanCompilationResult,
    compile_compact_executable_plan,
    compile_executable_plan,
    create_compact_plan_compilation_chain,
    create_plan_compilation_chain,
)
from aion.plan_executor import PlanExecutionBudget
from aion.planning import create_planning_chain
from aion.production_research import ProductionResearchResult, ProductionResearchRuntime
from aion.retrieval.documents import SourceReference
from aion.schemas import QuestionAnalysis, ResearchPlan


class PlannedResearchResult(BaseModel):
    """Serializable stage-separated result; scientific validity is not assessed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    question: str
    classification: QuestionAnalysis | None = None
    high_level_plan: ResearchPlan | None = None
    compilation: PlanCompilationResult | None = None
    execution: ProductionResearchResult | None = None
    source_workspace_summary: dict[str, object]
    evidence_ledger: EvidenceLedgerSnapshot
    structural_assessment: StructuralClaimAssessment
    direct_answer: str | None = None
    status: Literal[
        "direct_completed",
        "executed",
        "partial",
        "unsupported",
        "classification_failed",
        "planning_failed",
        "compilation_failed",
        "execution_failed",
    ]
    route: Literal["direct", "calculate", "research", "failed"]
    routing_override: str | None = None
    stage_invocations: dict[str, int | None]
    stage_input_tokens: dict[str, int | None]
    stage_output_tokens: dict[str, int | None]
    stage_elapsed_ms: dict[str, float]
    limitations: tuple[str, ...] = ()
    scientific_validity: Literal["not_assessed"] = "not_assessed"
    end_to_end_elapsed_ms: float = Field(ge=0)


class _WorkflowState(TypedDict, total=False):
    question: str
    run_id: str
    classification: QuestionAnalysis | None
    routing_classification: QuestionAnalysis | None
    routing_override: str | None
    high_level_plan: ResearchPlan | None
    compilation: PlanCompilationResult | None
    execution: ProductionResearchResult | None
    direct_answer: str | None
    route: str
    status: str
    limitations: list[str]
    invocations: Annotated[dict[str, int | None], _merge_mapping]
    input_tokens: Annotated[dict[str, int | None], _merge_mapping]
    output_tokens: Annotated[dict[str, int | None], _merge_mapping]
    elapsed: Annotated[dict[str, float], _merge_mapping]


def _merge_mapping(left: dict, right: dict) -> dict:
    return {**left, **right}


def _usage(response: object) -> tuple[int | None, int | None]:
    if isinstance(response, dict) and isinstance(response.get("raw"), AIMessage):
        in_tokens, out_tokens, _ = extract_usage(response["raw"])
        return in_tokens, out_tokens
    if isinstance(response, AIMessage):
        in_tokens, out_tokens, _ = extract_usage(response)
        return in_tokens, out_tokens
    return None, None


def _sum_usage(values: dict[str, int | None]) -> int | None:
    if any(value is None for value in values.values()):
        return None
    return sum(value for value in values.values() if value is not None)


_EXPLICIT_RESEARCH_REQUIREMENTS = (
    re.compile(
        r"\bsearch\s+(?:for\b|wikipedia\b|scholarly literature\b|scientific literature\b|the literature\b)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\binspect\s+(?:(?:the|supplied|provided|relevant|identified)\s+){0,2}(?:source|article|publication|work|record)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:retrieve|download|acquire)\s+(?:an?\s+)?(?:document|pdf|source|evidence)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bread\s+(?:(?:the|an?)\s+)?(?:source|article|section|page|pdf\s+page|passage)\b",
        re.IGNORECASE,
    ),
)


def _has_explicit_research_requirement(question: str) -> bool:
    """Catch clear retrieval imperatives the classifier must not route away."""
    return any(pattern.search(question) for pattern in _EXPLICIT_RESEARCH_REQUIREMENTS)


class PlannedResearchRuntime(AbstractContextManager):
    """One natural-language workflow; all stages share one production runtime."""

    def __init__(
        self,
        *,
        model: BaseChatModel | None = None,
        classification_chain: Runnable | None = None,
        planning_chain: Runnable | None = None,
        compiler_chain: Runnable | None = None,
        direct_chain: Runnable | None = None,
        research_runtime_factory=ProductionResearchRuntime,
        known_sources: Sequence[SourceReference] = (),
        seeded_sources: Sequence[tuple[SourceReference, str]] = (),
        run_id: str | None = None,
        compiler_variant: Literal["canonical", "compact"] | None = None,
        execution_budget: PlanExecutionBudget | None = None,
        invocation_guard=None,
        research_runtime_kwargs: Mapping[str, object] | None = None,
    ) -> None:
        self.run_id = run_id or uuid4().hex
        if not self.run_id.strip():
            raise ValueError("run_id must be nonempty")
        if model is None and any(
            item is None
            for item in (classification_chain, compiler_chain, direct_chain)
        ):
            model = create_chat_model(ModelConfig())
            self._owns_model = True
        else:
            self._owns_model = False
        self._model = model
        if classification_chain is None:
            classification_chain = create_classification_chain(
                model, policy=EVIDENCE_POLICY
            )
        self.compiler_variant = compiler_variant or (
            "canonical" if compiler_chain is not None else "compact"
        )
        if compiler_chain is None:
            compiler_chain = (
                create_plan_compilation_chain(model)
                if self.compiler_variant == "canonical"
                else create_compact_plan_compilation_chain(model)
            )
        if planning_chain is None and model is not None:
            planning_chain = create_planning_chain(model)
        if direct_chain is None:
            direct_chain = (
                ChatPromptTemplate.from_messages(
                    [
                        (
                            "system",
                            "Answer the conceptual question directly and concisely. Do not perform external research.",
                        ),
                        ("human", "{question}"),
                    ]
                )
                | model
            )
        self.classification_chain = classification_chain
        self.compiler_chain = compiler_chain
        self.direct_chain = direct_chain
        self.planning_chain = planning_chain
        self.execution_budget = execution_budget or PlanExecutionBudget(
            max_attempted_actions=12
        )
        self.invocation_guard = invocation_guard
        if invocation_guard is not None:
            self.classification_chain = self._guard_chain(self.classification_chain)
            self.compiler_chain = self._guard_chain(self.compiler_chain)
            self.direct_chain = self._guard_chain(self.direct_chain)
            if self.planning_chain is not None:
                self.planning_chain = self._guard_chain(self.planning_chain)
        self.runtime = research_runtime_factory(
            run_id=self.run_id,
            seeded_sources=seeded_sources,
            **dict(research_runtime_kwargs or {}),
        )
        self.known_sources = tuple(known_sources) or tuple(
            source for source, _ in seeded_sources
        )
        self.graph = self._build_graph()
        self._closed = False

    def _guard_chain(self, chain: Runnable) -> Runnable:
        """Guard every actual model invocation while preserving the chain API."""
        guard = self.invocation_guard
        return RunnableLambda(
            lambda value, config=None: guard.invoke_model(
                lambda: chain.invoke(value, config=config)
            )
        )

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.runtime.close()
        if self._owns_model and self._model is not None:
            close = getattr(self._model, "close", None)
            if close is not None:
                close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _build_graph(self):
        def classify(state: _WorkflowState):
            started = perf_counter()
            try:
                response = self.classification_chain.invoke(
                    {"question": state["question"]}
                )
            except (
                LangChainException,
                ValueError,
                TimeoutError,
                ConnectionError,
            ) as exc:
                return {
                    "status": "classification_failed",
                    "route": "failed",
                    "limitations": [f"Classification failed ({type(exc).__name__})."],
                    "invocations": {
                        "classification": 1
                        if getattr(exc, "dispatch_admitted", True)
                        else 0
                    },
                    "input_tokens": {"classification": None},
                    "output_tokens": {"classification": None},
                    "elapsed": {"classification": (perf_counter() - started) * 1000},
                }
            parsed = response.get("parsed") if isinstance(response, dict) else None
            in_tokens, out_tokens = _usage(response)
            if not isinstance(parsed, QuestionAnalysis):
                return {
                    "status": "classification_failed",
                    "route": "failed",
                    "limitations": [
                        "Question classification did not produce a valid structured result."
                    ],
                    "invocations": {"classification": 1},
                    "input_tokens": {"classification": in_tokens},
                    "output_tokens": {"classification": out_tokens},
                    "elapsed": {"classification": (perf_counter() - started) * 1000},
                }
            route = route_analysis(parsed)
            override = None
            routing_classification = parsed
            if route == "direct" and _has_explicit_research_requirement(
                state["question"]
            ):
                route = "research"
                override = (
                    "Explicit search, source inspection, document retrieval, or "
                    "source-reading requirement overrode direct routing."
                )
                routing_classification = parsed.model_copy(
                    update={"requires_external_evidence": True}
                )
            return {
                "classification": parsed,
                "routing_classification": routing_classification,
                "routing_override": override,
                "route": route,
                "status": "classified",
                "limitations": [override] if override else [],
                "invocations": {"classification": 1},
                "input_tokens": {"classification": in_tokens},
                "output_tokens": {"classification": out_tokens},
                "elapsed": {"classification": (perf_counter() - started) * 1000},
            }

        def direct(state: _WorkflowState):
            started = perf_counter()
            try:
                response = self.direct_chain.invoke({"question": state["question"]})
            except (
                LangChainException,
                ValueError,
                TimeoutError,
                ConnectionError,
            ) as exc:
                return {
                    "status": "execution_failed",
                    "limitations": state.get("limitations", [])
                    + [f"Direct-answer invocation failed ({type(exc).__name__})."],
                    "invocations": {
                        "direct_answer": 1
                        if getattr(exc, "dispatch_admitted", True)
                        else 0
                    },
                    "input_tokens": {"direct_answer": None},
                    "output_tokens": {"direct_answer": None},
                    "elapsed": {"direct_answer": (perf_counter() - started) * 1000},
                }
            text = (
                response.content if isinstance(response, AIMessage) else str(response)
            )
            in_tokens, out_tokens = _usage(response)
            return {
                "direct_answer": text,
                "status": "direct_completed",
                "invocations": {"direct_answer": 1},
                "input_tokens": {"direct_answer": in_tokens},
                "output_tokens": {"direct_answer": out_tokens},
                "elapsed": {"direct_answer": (perf_counter() - started) * 1000},
            }

        def high_level(state: _WorkflowState):
            if self.planning_chain is None:
                return {
                    "status": "planning_failed",
                    "limitations": state.get("limitations", [])
                    + ["High-level planning chain is not configured."],
                    "invocations": {"high_level_planning": 0},
                    "input_tokens": {"high_level_planning": 0},
                    "output_tokens": {"high_level_planning": 0},
                    "elapsed": {"high_level_planning": 0.0},
                }
            started = perf_counter()
            try:
                response = self.planning_chain.invoke(
                    {
                        "question": state["question"],
                        "analysis": state.get(
                            "routing_classification", state["classification"]
                        ).model_dump_json(),
                    }
                )
            except (
                LangChainException,
                ValueError,
                TimeoutError,
                ConnectionError,
            ) as exc:
                return {
                    "status": "planning_failed",
                    "limitations": state.get("limitations", [])
                    + [f"High-level planning failed ({type(exc).__name__})."],
                    "invocations": {
                        "high_level_planning": 1
                        if getattr(exc, "dispatch_admitted", True)
                        else 0
                    },
                    "input_tokens": {"high_level_planning": None},
                    "output_tokens": {"high_level_planning": None},
                    "elapsed": {
                        "high_level_planning": (perf_counter() - started) * 1000
                    },
                }
            parsed = response.get("parsed") if isinstance(response, dict) else None
            in_tokens, out_tokens = _usage(response)
            if not isinstance(parsed, ResearchPlan):
                return {
                    "status": "planning_failed",
                    "limitations": state.get("limitations", [])
                    + ["High-level planning did not produce a valid structured plan."],
                    "invocations": {"high_level_planning": 1},
                    "input_tokens": {"high_level_planning": in_tokens},
                    "output_tokens": {"high_level_planning": out_tokens},
                    "elapsed": {
                        "high_level_planning": (perf_counter() - started) * 1000
                    },
                }
            return {
                "high_level_plan": parsed,
                "status": "planned",
                "invocations": {"high_level_planning": 1},
                "input_tokens": {"high_level_planning": in_tokens},
                "output_tokens": {"high_level_planning": out_tokens},
                "elapsed": {"high_level_planning": (perf_counter() - started) * 1000},
            }

        def compile_plan(state: _WorkflowState):
            started = perf_counter()
            compile_fn = (
                compile_executable_plan
                if self.compiler_variant == "canonical"
                else compile_compact_executable_plan
            )
            result = compile_fn(
                self.compiler_chain,
                question=state["question"],
                classification=state.get(
                    "routing_classification", state["classification"]
                ),
                high_level_plan=state.get("high_level_plan"),
                known_sources=self.known_sources,
                limits=PlanCompilationLimits(),
            )
            return {
                "compilation": result,
                "status": "compiled"
                if result.status in {"valid", "partial"}
                else "compilation_failed",
                "limitations": state.get("limitations", [])
                + list(result.unsupported_objectives)
                + list(result.unresolved_requirements)
                + list(result.diagnostics),
                "invocations": {"compilation": result.model_invocations},
                "input_tokens": {"compilation": result.input_tokens},
                "output_tokens": {"compilation": result.output_tokens},
                "elapsed": {"compilation": (perf_counter() - started) * 1000},
            }

        def execute(state: _WorkflowState):
            compilation = state.get("compilation")
            if compilation is None or compilation.validated_plan is None:
                status = (
                    "unsupported"
                    if compilation and compilation.status == "unsupported"
                    else "compilation_failed"
                )
                return {
                    "status": status,
                    "invocations": {"execution": 0},
                    "input_tokens": {"execution": 0},
                    "output_tokens": {"execution": 0},
                    "elapsed": {"execution": 0.0},
                }
            execution = self.runtime.execute(
                compilation.validated_plan,
                budget=self.execution_budget,
            )
            partial = (
                compilation.status == "partial"
                or execution.execution.status != "completed"
            )
            return {
                "execution": execution,
                "status": "partial" if partial else "executed",
                "invocations": {"execution": 0},
                "input_tokens": {"execution": 0},
                "output_tokens": {"execution": 0},
                "elapsed": {"execution": execution.end_to_end_elapsed_ms},
            }

        def finalize(state: _WorkflowState):
            return {}

        graph = StateGraph(_WorkflowState)
        for name, node in (
            ("classify", classify),
            ("direct", direct),
            ("high_level", high_level),
            ("compile", compile_plan),
            ("execute", execute),
            ("finalize", finalize),
        ):
            graph.add_node(name, node)
        graph.add_edge(START, "classify")
        graph.add_conditional_edges(
            "classify",
            lambda s: s.get("route", "failed"),
            {
                "direct": "direct",
                "calculate": "compile",
                "research": "high_level",
                "failed": "finalize",
            },
        )
        graph.add_edge("direct", "finalize")
        graph.add_edge("high_level", "compile")
        graph.add_edge("compile", "execute")
        graph.add_edge("execute", "finalize")
        graph.add_edge("finalize", END)
        return graph.compile()

    def invoke(self, question: str) -> PlannedResearchResult:
        if self._closed:
            raise RuntimeError("planned research runtime is closed")
        if not question.strip():
            raise ValueError("question must be nonempty")
        started = perf_counter()
        state = self.graph.invoke(
            {
                "question": question,
                "run_id": self.run_id,
                "invocations": {
                    "classification": 0,
                    "high_level_planning": 0,
                    "compilation": 0,
                    "direct_answer": 0,
                    "execution": 0,
                    "claim_generation": 0,
                },
                "input_tokens": {
                    "classification": 0,
                    "high_level_planning": 0,
                    "compilation": 0,
                    "direct_answer": 0,
                    "execution": 0,
                    "claim_generation": 0,
                },
                "output_tokens": {
                    "classification": 0,
                    "high_level_planning": 0,
                    "compilation": 0,
                    "direct_answer": 0,
                    "execution": 0,
                    "claim_generation": 0,
                },
                "elapsed": {
                    "classification": 0.0,
                    "high_level_planning": 0.0,
                    "compilation": 0.0,
                    "direct_answer": 0.0,
                    "execution": 0.0,
                    "claim_generation": 0.0,
                },
                "limitations": [],
            }
        )
        execution = state.get("execution")
        compilation = state.get("compilation")
        status = state.get("status", "classification_failed")
        if status == "compiled":
            status = (
                "unsupported"
                if compilation and compilation.status == "unsupported"
                else "compilation_failed"
            )
        invocation_counts = dict(state.get("invocations", {}))
        input_tokens = dict(state.get("input_tokens", {}))
        output_tokens = dict(state.get("output_tokens", {}))
        elapsed = dict(state.get("elapsed", {}))
        if execution is not None:
            claim_steps = [
                item
                for item in execution.execution.step_results
                if item.action == "generate_structured_claims"
                and item.status in {"completed", "failed"}
            ]
            calls = [item.resources.model_invocations for item in claim_steps]
            invocation_counts["claim_generation"] = (
                None if any(item is None for item in calls) else sum(calls)
            )
            for target, field_name in (
                (input_tokens, "input_tokens"),
                (output_tokens, "output_tokens"),
            ):
                values = [getattr(item.resources, field_name) for item in claim_steps]
                target["claim_generation"] = (
                    None if any(value is None for value in values) else sum(values)
                )
            elapsed["plan_actions"] = sum(
                item.resources.elapsed_ms or 0
                for item in execution.execution.step_results
                if item.action != "generate_structured_claims"
            )
            elapsed["claim_generation"] = sum(
                item.resources.elapsed_ms or 0 for item in claim_steps
            )
            elapsed["plan_execution"] = execution.end_to_end_elapsed_ms
        return PlannedResearchResult(
            run_id=self.run_id,
            question=question,
            classification=state.get("classification"),
            high_level_plan=state.get("high_level_plan"),
            compilation=compilation,
            execution=execution,
            source_workspace_summary=self.runtime.workspace.summary(),
            evidence_ledger=(
                execution.evidence_ledger
                if execution is not None
                else self.runtime.ledger.snapshot()
            ),
            structural_assessment=(
                execution.structural_assessment
                if execution is not None
                else assess_ledger_structure(self.runtime.ledger.snapshot())
            ),
            direct_answer=state.get("direct_answer"),
            status=status,
            route=state.get("route", "failed"),
            routing_override=state.get("routing_override"),
            stage_invocations=invocation_counts,
            stage_input_tokens=input_tokens,
            stage_output_tokens=output_tokens,
            stage_elapsed_ms=elapsed,
            limitations=tuple(state.get("limitations", ())),
            end_to_end_elapsed_ms=(perf_counter() - started) * 1000,
        )


def run_planned_research(question: str, **kwargs) -> PlannedResearchResult:
    """Convenience entry point with explicit runtime cleanup."""
    with PlannedResearchRuntime(**kwargs) as runtime:
        return runtime.invoke(question)
