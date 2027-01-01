"""Generate safe static replay data by executing AION's existing production paths.

Run from the repository root with:
    uv run --locked python web-demo/tools/generate_fixtures.py

All corpus text is authored synthetic fixture content. Embeddings, reranker and
chat responses are deterministic test doubles. No network request is made.
"""

from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from aion.phase2_capabilities import (
    Phase2ResearchConfiguration,
    Phase2RetrievalProfile,
    Phase2RuntimeDependencies,
)
from aion.production_research import ProductionResearchRuntime
from aion.progressive_research import ProgressiveDecision, ProgressiveResearchRuntime
from aion.research_plans import (
    CorpusRetrievalInputs,
    ExecutableResearchPlan,
    ExecutableStep,
    OutputReference,
    PrepareCorpusRetrievalInputs,
    RetrievalEvidenceInputs,
)
from aion.research_run import ResearchDependencies, ResearchRunConfig, run_research
from aion.retrieval.context_configurations import (
    ContextExpansionConfig,
    ContextSelectionConfig,
)
from aion.retrieval.corpus import ChunkingConfig
from aion.retrieval.dense import DenseIndexConfiguration, DenseIndexManager
from aion.retrieval.documents import ContentSection, SourceReference
from aion.retrieval.embeddings import (
    EmbeddingBatchResult,
    EmbeddingObservation,
    EmbeddingSpaceConfig,
)
from aion.retrieval.hybrid import HybridFusionConfiguration
from aion.retrieval.reranking.candidate_pool import CandidatePoolConfiguration
from aion.retrieval.results import RetrievalResult
from aion.retrieval.storage import SQLiteCorpusStore
from aion.schemas import QuestionAnalysis
from aion.synthesis import SynthesisProposal

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "web-demo" / "src" / "fixtures" / "studio-fixture.json"
QUESTION = (
    "Which documented calibration procedure reduced thermal drift in the "
    "fictional Lumen Array detector, and by how much?"
)
SOURCES = (
    (
        "lumen-calibration-note",
        "Lumen Array calibration note",
        "Calibration",
        "The engineering team applied the MTR-7 two-pass calibration protocol to the Lumen Array detector before each simulated run. In this fictional test series, measured thermal drift fell by twelve percent after the procedure. A separate control run used the standard alignment checklist.",
    ),
    (
        "lumen-maintenance-log",
        "Lumen Array maintenance log",
        "Service record",
        "During the winter service window, technicians adjusted the detector with the two-pass MTR-7 calibration protocol. The maintenance summary reports a 12 percent reduction in thermal drift. The spare instrument showed no change during the same interval.",
    ),
    (
        "north-array-bulletin",
        "North Array operations bulletin",
        "Operations",
        "Operators applied a three-stage alignment routine to the north detector. The reported drift decreased by nine percent. This bulletin does not identify that routine as MTR-7.",
    ),
    (
        "detector-catalogue",
        "Muon detector equipment catalogue",
        "Product details",
        "The MTR-7 is a calibrated sensor module for muon detection. The catalogue lists its dimensions and supported voltage ranges. No performance reduction is claimed in this record.",
    ),
    (
        "lumen-weather-memo",
        "Lumen Array weather memo",
        "Environmental log",
        "Wind variation affected simulated instrument readings. Operators logged temperature and pressure before each session. The note contains no calibration comparison.",
    ),
)


class HashedTermEmbeddingDouble:
    """Stable signed feature hashing; a test double, not a semantic model."""

    def __init__(self) -> None:
        self.space = EmbeddingSpaceConfig(
            model_name="aion-demo-signed-feature-hash",
            model_digest="a" * 64,
            runtime_identity="aion-019b-feature-hash-v1",
            dimensions=64,
            document_policy_id="synthetic_document_hash_v1",
            query_policy_id="synthetic_query_hash_v1",
            maximum_input_tokens=512,
        )

    @staticmethod
    def _vector(text: str) -> tuple[float, ...]:
        vector = [0.0] * 64
        for token in re.findall(r"[a-z0-9]+", text.casefold()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:2], "big") % len(vector)
            sign = 1.0 if digest[2] & 1 else -1.0
            vector[index] += sign
        norm = sum(value * value for value in vector) ** 0.5
        if norm == 0:
            return tuple(vector)
        return tuple(value / norm for value in vector)

    def _embed(self, texts: tuple[str, ...], mode: str) -> EmbeddingBatchResult:
        vectors = tuple(self._vector(text) for text in texts)
        return EmbeddingBatchResult(
            embedding_space_id=self.space.identity,
            mode=mode,
            vectors=vectors,
            encoded_input_sha256=tuple(
                hashlib.sha256(text.encode("utf-8")).hexdigest() for text in texts
            ),
            raw_vector_norms=tuple(1.0 for _ in vectors),
            final_vector_norms=tuple(1.0 for _ in vectors),
            observation=EmbeddingObservation(
                mode=mode,
                requested_input_count=len(texts),
                returned_vector_count=len(vectors),
                batch_count=int(bool(texts)),
                input_character_count=sum(len(text) for text in texts),
                output_dimensions=self.space.dimensions,
                approximate_raw_vector_bytes=len(vectors) * self.space.dimensions * 4,
                wall_duration_seconds=0.0,
            ),
        )

    def embed_document_batch(self, texts) -> EmbeddingBatchResult:
        return self._embed(tuple(texts), "documents")

    def embed_query_result(self, text: str) -> EmbeddingBatchResult:
        return self._embed((text,), "query")


def _load_existing_reranker():
    path = ROOT / "examples" / "232_aion_017d_rerank_context_synthesis.py"
    spec = importlib.util.spec_from_file_location("aion_019b_reranker_fixture", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load the existing deterministic reranker example")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.FixtureReranker()


class CapturedFixtureSynthesis:
    model = "aion-demo-scripted-synthesis-double"

    def __init__(self) -> None:
        self.serialized_prompt = ""
        self.response = ""

    def with_structured_output(self, _schema, **_kwargs):
        def invoke(prompt):
            self.serialized_prompt = "\n\n".join(
                f"[{message.type}]\n{message.content}"
                for message in prompt.to_messages()
            )
            self.response = (
                "The fictional records describe the two-pass MTR-7 calibration "
                "protocol and report a twelve-percent reduction in thermal drift."
            )
            return {
                "parsed": SynthesisProposal(
                    findings=(
                        {
                            "text": self.response,
                            "kind": "evidence",
                            "evidence_aliases": ("E1",),
                        },
                    )
                ),
                "parsing_error": None,
                "raw": AIMessage(content="synthetic scripted synthesis response"),
            }

        return RunnableLambda(invoke)


def _source_ref(key: str, title: str) -> SourceReference:
    return SourceReference(
        provider="aion-synthetic-studio",
        provider_source_id=key,
        title=title,
        canonical_url=f"https://fixture.invalid/aion/{key}",
    )


def _source_identity(source: SourceReference) -> str:
    provider, provider_source_id = source.provider_scoped_identity
    return f"{provider}:{provider_source_id}"


def _retrieval_input(
    mode, collection, lexical, lexical_index, dense_config, dense_index, rerank
):
    fusion = HybridFusionConfiguration(
        level="passage", sparse_depth=8, dense_depth=8, rank_constant=20
    )
    pool = None
    if rerank:
        pool = CandidatePoolConfiguration(
            mode="dense_only",
            level="passage",
            sparse_depth=8,
            dense_depth=8,
            candidate_cap=8,
            union_ordering_policy="component_rank_v1",
            tie_break_policy="component_order_then_canonical_identity_v1",
            text_representation_strategy="canonical_passage_v1",
        )
    return CorpusRetrievalInputs(
        query=QUESTION,
        collection_id=collection.collection_id,
        limit=8,
        retrieval_mode=mode,
        retrieval_configuration_id=(
            lexical.configuration_id
            if mode in {"sparse", "hybrid"}
            else "sqlite-fts5-bm25-literal-v1"
        ),
        expected_index_identity=(
            lexical_index.index_identity if mode in {"sparse", "hybrid"} else None
        ),
        dense_configuration_id=(
            dense_config.configuration_id if mode in {"dense", "hybrid"} else None
        ),
        dense_expected_index_identity=(
            dense_index.index_identity if mode in {"dense", "hybrid"} else None
        ),
        query_policy_id=(
            "literal_and_v1" if mode == "dense" else "unicode_alnum_or_exact_dedup_v1"
        ),
        hybrid_fusion=fusion if mode == "hybrid" else None,
        profile={"sparse": "lexical", "dense": "fast", "hybrid": "hybrid"}[mode],
        candidate_pool=pool,
        rerank_candidates=rerank,
        context_expansion=ContextExpansionConfig(strategy="child_only"),
        context_selection=ContextSelectionConfig(
            policy="child_preserving",
            budget=1450,
            candidate_depth=8,
            budget_unit="serialized_characters",
            serialization_version="source_header_v2",
        ),
    )


def _plan(inputs: CorpusRetrievalInputs, plan_id: str) -> ExecutableResearchPlan:
    return ExecutableResearchPlan(
        plan_id=plan_id,
        objective="Retrieve and register bounded canonical evidence from a synthetic corpus.",
        steps=(
            ExecutableStep(
                step_id="retrieve",
                action="retrieve_corpus",
                description="Run the configured local corpus retrieval and context path.",
                inputs=inputs,
                expected_output_type="corpus_retrieval_candidates",
            ),
            ExecutableStep(
                step_id="register",
                action="register_retrieval_evidence",
                description="Explicitly register the selected authenticated context.",
                inputs=RetrievalEvidenceInputs(
                    candidate_ids=(
                        OutputReference(
                            step_id="retrieve",
                            output_type="corpus_retrieval_candidates",
                            selection="selected_context",
                        ),
                    )
                ),
                dependencies=("retrieve",),
                expected_output_type="registered_evidence_ids",
            ),
        ),
    )


def _resource_counts(value) -> dict[str, object]:
    data = (
        value.model_dump(mode="json") if hasattr(value, "model_dump") else dict(value)
    )
    return {
        key: item
        for key, item in data.items()
        if not any(
            term in key for term in ("elapsed", "duration", "seconds", "milliseconds")
        )
    }


def _capture_adaptive_summary() -> dict[str, object]:
    output = _capture_example_output("233_aion_017e_adaptive_research.py")
    fields = {}
    for line in output.splitlines():
        if line.startswith(
            (
                "plan status:",
                "adaptive terminal outcome:",
                "requirement completeness:",
                "sufficiency assessment:",
                "adaptive action statuses:",
                "limitations:",
            )
        ):
            key, value = line.split(":", 1)
            fields[key] = value.strip()
    return {
        "source_example": "examples/233_aion_017e_adaptive_research.py",
        "observed_summary": fields,
        "disclosure": "Normalized stable fields from an executed optional adaptive production-plan example. Timing is omitted because it is run-dependent. Assessment_unavailable is not semantic sufficiency.",
    }


def _capture_session_summary() -> dict[str, object]:
    output = json.loads(_capture_example_output("104_research_session_interface.py"))
    cross = output["cross_process"]
    worker_b = cross["worker_b"]
    worker_c = cross["worker_c"]
    return {
        "source_example": "examples/104_research_session_interface.py",
        "observed_summary": {
            "cross_process": {
                "pending_checkpoint_matches_worker_b": cross[
                    "pending_checkpoint_matches_worker_b"
                ],
                "completed_checkpoint_matches_worker_c": cross[
                    "completed_checkpoint_matches_worker_c"
                ],
                "inspection_dispatches": cross["inspection_dispatches"],
                "temporary_artifacts_removed": cross["temporary_artifacts_removed"],
            },
            "resumed_status": worker_b["status"],
            "completed_status": worker_c["status"],
            "operation_attempts": worker_c["operation_attempts"],
            "accuracy_percent": worker_c["results"]["accuracy"],
        },
        "disclosure": "Stable summary fields extracted from an executed deterministic persistent-session example. Random checkpoint identifiers are omitted. This is not an exactly-once or arbitrary mid-operation recovery guarantee.",
    }


def _candidate_rows(output, chunks, titles):
    result = output.result
    rows = []
    if isinstance(result, RetrievalResult):
        for hit in result.hits:
            chunk = hit.chunk
            rows.append(
                {
                    "identity": chunk.chunk_id,
                    "rank": hit.rank,
                    "score": hit.score,
                    "score_type": hit.score_semantics,
                    "source_title": titles[chunk.revision_id],
                    "source_id": _source_identity(chunk.source),
                    "document_id": chunk.document_id,
                    "revision_id": chunk.revision_id,
                    "section_id": chunk.section_id,
                    "start_offset": chunk.start_offset,
                    "end_offset": chunk.end_offset,
                    "text": chunk.text,
                }
            )
    else:
        for fused in result.ranked:
            chunk = chunks[fused.identity]
            rows.append(
                {
                    "identity": fused.identity,
                    "rank": fused.rank,
                    "score": fused.fused_score,
                    "score_type": result.fused_score_semantics,
                    "source_title": titles[chunk.revision_id],
                    "source_id": _source_identity(chunk.source),
                    "document_id": chunk.document_id,
                    "revision_id": chunk.revision_id,
                    "section_id": chunk.section_id,
                    "start_offset": chunk.start_offset,
                    "end_offset": chunk.end_offset,
                    "text": chunk.text,
                    "sparse_rank": fused.sparse.rank if fused.sparse else None,
                    "dense_rank": fused.dense.rank if fused.dense else None,
                }
            )
    reranking = output.reranking
    if reranking is not None:
        final = {item.pool_candidate.identity: item for item in reranking.ranked}
        for row in rows:
            item = final.get(row["identity"])
            row["original_rank"] = item.original_pool_rank if item else row["rank"]
            row["final_rank"] = item.final_rank if item else None
            row["reranker_score"] = item.learned_score if item else None
            row["reranker_score_type"] = item.score_semantics if item else None
        rows.sort(
            key=lambda row: (
                row["final_rank"] is None,
                row["final_rank"] or row["rank"],
            )
        )
    else:
        for row in rows:
            row["original_rank"] = row["rank"]
            row["final_rank"] = row["rank"]
            row["reranker_score"] = None
            row["reranker_score_type"] = None
    selection_by_child = {
        row.child_id: row for row in output.context_selection_decisions
    }
    selected_children = {
        child_id
        for span in output.selected_context_spans
        for child_id in span.child_ids
    }
    for row in rows:
        decision = selection_by_child.get(row["identity"])
        row["selection_status"] = (
            "selected" if row["identity"] in selected_children else "excluded"
        )
        row["selection_reason"] = (
            decision.reason if decision else "outside configured candidate depth"
        )
    return rows


def _run_retrieval_profile(
    store,
    dense,
    reranker,
    collection,
    lexical,
    lexical_index,
    dense_config,
    dense_index,
    titles,
    mode,
    rerank=False,
):
    inputs = _retrieval_input(
        mode, collection, lexical, lexical_index, dense_config, dense_index, rerank
    )
    run_id = f"aion-019b-{mode}{'-reranked' if rerank else ''}"
    with ProductionResearchRuntime(
        run_id=run_id,
        corpus_store=store,
        dense_index_manager=dense,
        reranker_provider=reranker if rerank else None,
        external_capabilities_enabled=False,
    ) as runtime:
        result = runtime.execute(
            _plan(inputs, f"plan-{mode}{'-reranked' if rerank else ''}")
        )
        output = next(
            (
                item
                for item in runtime.last_action_outputs.values()
                if hasattr(item, "selected_context_spans")
            ),
            None,
        )
        if output is None:
            raise RuntimeError(
                f"retrieval fixture plan did not produce context: {result.execution.model_dump(mode='json')}"
            )
        registered_output = next(
            item
            for item in runtime.last_action_outputs.values()
            if hasattr(item, "evidence_ids")
        )
        chunk_map = {
            item.chunk_id: item
            for item in store.list_collection_chunks(collection.collection_id)
        }
        candidates = _candidate_rows(output, chunk_map, titles)
        ledger = result.evidence_ledger.model_dump(mode="json")
        evidence = []
        for row in ledger["evidence"]:
            evidence.append(
                {
                    "evidence_id": row["evidence_id"],
                    "source_id": row["passage"]["source_id"],
                    "source_title": row.get("source_metadata", {}).get("title"),
                    "section_id": row["passage"]["section_id"],
                    "start_offset": row["passage"]["start_offset"],
                    "end_offset": row["passage"]["end_offset"],
                    "text": row["text"],
                    "presented_to_model": row["presented_to_model"],
                }
            )
        return {
            "id": "dense-reranked" if rerank else mode,
            "label": "Dense + fixture reranker"
            if rerank
            else {"sparse": "Lexical", "dense": "Dense", "hybrid": "Hybrid RRF"}[mode],
            "retrieval_mode": mode,
            "uses_reranker_double": rerank,
            "score_note": (
                "Reranker output is a deterministic example test-double score; it is not Qwen."
                if rerank
                else "Scores are native to this configured retrieval path and are not probabilities or cross-profile comparable."
            ),
            "candidate_count": len(candidates),
            "candidates": candidates,
            "selected_context_spans": [
                item.model_dump(mode="json") for item in output.selected_context_spans
            ],
            "selection_decisions": [
                item.model_dump(mode="json")
                for item in output.context_selection_decisions
            ],
            "context_budget_characters": inputs.context_selection.budget,
            "context_serialized_characters": output.resources.serialized_context_characters,
            "registered_evidence_ids": list(registered_output.evidence_ids),
            "evidence": evidence,
            "resource_counts": _resource_counts(output.resources),
            "plan_status": result.execution.status,
            "dispatch_order": list(result.execution.dispatch_order),
            "profile_configuration_identity": output.effective_configuration_identity,
            "index_identity": output.result.index_identity
            if isinstance(output.result, RetrievalResult)
            else output.result.hybrid_retrieval_configuration_identity,
            "dense_index_identity": dense_index.index_identity,
            "embedding_space_identity": dense_config.embedding_space_id,
        }


def _make_ordinary_research(
    store,
    dense,
    reranker,
    collection,
    lexical,
    lexical_index,
    dense_config,
    dense_index,
    titles,
    chunking,
):
    # Mirrors the ordinary run_research + ProgressiveResearchRuntime fixture
    # in examples/236, but returns structured observations for this static app.
    lexical_request = _retrieval_input(
        "sparse", collection, lexical, lexical_index, dense_config, dense_index, False
    )
    lexical_profile = Phase2RetrievalProfile(
        name="lexical",
        profile_id="studio-lexical",
        corpus_identity="aion-019b-synthetic-corpus-v1",
        retrieval_request=lexical_request,
        preparation=PrepareCorpusRetrievalInputs(
            collection_id=collection.collection_id,
            retrieval_mode="sparse",
            chunking=chunking,
        ),
    )
    phase2 = Phase2ResearchConfiguration(
        configuration_id="aion-019b-synthetic-profile-set-v1",
        corpus_identity="aion-019b-synthetic-corpus-v1",
        profiles=(lexical_profile,),
    )
    analysis = QuestionAnalysis(
        topic="Fictional Lumen Array calibration",
        intent="investigation",
        complexity="low",
        requires_external_evidence=True,
        rationale="This deterministic fixture routes to local evidence retrieval.",
    )
    offered = {}
    decision = {
        "action": "retrieve_corpus_evidence",
        "profile": "lexical",
        "query": QUESTION,
        "decision_source": "scripted deterministic planner double",
    }

    class SynthesisModel(CapturedFixtureSynthesis):
        pass

    model = SynthesisModel()
    runtime_holder = {}

    def choose(inputs):
        state = json.loads(inputs["state"])
        offered.update(state.get("phase2_capabilities", {}))
        return {
            "parsed": ProgressiveDecision(
                action="retrieve_corpus_evidence", profile="lexical", query=QUESTION
            ),
            "raw": AIMessage(content="scripted fixture chooses lexical retrieval"),
        }

    def factory(**kwargs):
        runtime = ProgressiveResearchRuntime(
            run_id=kwargs["run_id"],
            classification_chain=RunnableLambda(lambda _: {"parsed": analysis}),
            decision_chain=RunnableLambda(choose),
            phase2_runtime=kwargs["phase2_runtime"],
            max_action_dispatches=min(12, kwargs["budgets"].production_actions),
            model_execution_kind="simulated",
            external_capabilities_enabled=False,
        )
        runtime_holder["runtime"] = runtime

        class Investigation:
            production = runtime.production

            def invoke(self):
                return runtime.invoke(QUESTION)

            def close(self):
                runtime.close()

        return Investigation()

    result = run_research(
        QUESTION,
        ResearchRunConfig(
            run_id="aion-019b-ordinary-run-v1",
            verification_mode="deterministic",
            phase2_configuration_id=phase2.configuration_id,
            phase2_profile_id=lexical_profile.profile_id,
        ),
        ResearchDependencies(
            model=model,
            investigation_factory=factory,
            classify_route=lambda _question: "research",
            model_execution_kind="simulated",
            synthesis_execution_kind="simulated",
            phase2_configuration=phase2,
            phase2_runtime_dependencies=Phase2RuntimeDependencies(
                corpus_identity=phase2.corpus_identity,
                corpus_store=store,
                dense_index_manager=dense,
                reranker_provider=reranker,
            ),
        ),
    )
    runtime = runtime_holder["runtime"]
    retrieval_output = runtime.production.last_action_outputs.get("retrieve_corpus")
    if retrieval_output is None:
        # The action identity is executor-generated; preserve a compact
        # operation view from the actual run result and ledger below.
        retrieval_output = next(
            (
                item
                for item in runtime.production.last_action_outputs.values()
                if hasattr(item, "selected_context_spans")
            ),
            None,
        )
    investigation = result.investigation_outcome or {}
    phase_executions = investigation.get("phase2_executions", ())
    steps = []
    if phase_executions:
        for item in phase_executions[0].get("step_results", ()):
            steps.append(
                {
                    "action": item.get("action"),
                    "status": item.get("status"),
                    "failure_category": item.get("failure_category"),
                    "resources": _resource_counts(item.get("resources", {})),
                }
            )
    admitted = (
        list(result.synthesis_outcome.supplied_evidence_ids)
        if result.synthesis_outcome
        else []
    )
    synthesis_context = {}
    prompt_marker = (
        "[human]\nSynthesize this bounded investigation context (JSON data):\n"
    )
    if prompt_marker in model.serialized_prompt:
        synthesis_context = json.loads(
            model.serialized_prompt.split(prompt_marker, 1)[1]
        )
    alias_by_text = {
        item["text"]: item["alias"] for item in synthesis_context.get("evidence", ())
    }
    ledger = investigation.get("evidence_ledger", {})
    evidence = []
    title_by_source_id = {
        _source_identity(revision.source): revision.source.title
        for revision in (
            store.get_revision(row[0])
            for row in store.connection.execute(
                "SELECT revision_id FROM revisions ORDER BY revision_id"
            )
        )
    }
    for row in ledger.get("evidence", ()):
        source_id = row.get("passage", {}).get("source_id")
        source_title = title_by_source_id.get(source_id)
        evidence.append(
            {
                "evidence_id": row.get("evidence_id"),
                "source_id": source_id,
                "source_title": source_title,
                "section_id": row.get("passage", {}).get("section_id"),
                "start_offset": row.get("passage", {}).get("start_offset"),
                "end_offset": row.get("passage", {}).get("end_offset"),
                "text": row.get("text"),
                "registered": True,
                "presented_to_model": row.get("presented_to_model", False),
                "evidence_alias": alias_by_text.get(row.get("text")),
            }
        )
    return {
        "source": "actual run_research + ProgressiveResearchRuntime with scripted model decisions",
        "question": QUESTION,
        "classification": analysis.model_dump(mode="json"),
        "available_capabilities": offered,
        "decision": decision,
        "actual_action_steps": steps,
        "phase_execution_status": phase_executions[0].get("execution_status")
        if phase_executions
        else None,
        "registered_evidence": evidence,
        "synthesis_status": result.synthesis_outcome.status
        if result.synthesis_outcome
        else "not_attempted",
        "admitted_evidence_ids": admitted,
        "evidence_presentation_status": result.synthesis_outcome.evidence_presentation_status
        if result.synthesis_outcome
        else "not_attempted",
        "serialized_context_characters": result.synthesis_outcome.serialized_context_characters
        if result.synthesis_outcome
        else 0,
        "synthetic_response": model.response,
        "actual_serialized_model_input": model.serialized_prompt,
        "terminal_response_type": result.final_response_type,
        "verification_status": result.deterministic_finding_verification.status
        if result.deterministic_finding_verification
        else "not_available",
        "limitations": list(result.limitations),
        "resource_observations": _resource_counts(result.resource_measurements),
        "fixture_note": "Classification, planner choice and synthesis response are scripted test doubles. Retrieval, registration, synthesis admission and request rendering use production AION code.",
    }


def _capture_example_output(name: str) -> str:
    path = ROOT / "examples" / name
    completed = subprocess.run(
        [sys.executable, str(path)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return completed.stdout.strip()


def _make_payload() -> dict[str, object]:
    space = HashedTermEmbeddingDouble()
    reranker = _load_existing_reranker()
    chunking = ChunkingConfig(max_characters=220, overlap_characters=22)
    with tempfile.TemporaryDirectory(prefix="aion-019b-fixture-") as folder:
        store = SQLiteCorpusStore(Path(folder) / "synthetic-corpus.sqlite")
        try:
            collection = store.create_collection(
                "AION Research Studio synthetic corpus"
            )
            for key, title, heading, text in SOURCES:
                store.ingest(
                    collection.collection_id,
                    _source_ref(key, title),
                    (
                        ContentSection(
                            section_id="body",
                            section_type="article_section",
                            heading=heading,
                            text=text,
                        ),
                    ),
                    config=chunking,
                )
            store.materialize_chunks(chunking)
            lexical = store.index_configuration(chunking)
            lexical_index = store.build_index(lexical)
            dense = DenseIndexManager(store, space)
            dense.materialize_embeddings(
                space.space, space, lexical.chunking_configuration_id
            )
            dense_config = DenseIndexConfiguration(
                chunking_configuration_id=lexical.chunking_configuration_id,
                embedding_space_id=space.space.identity,
            )
            dense_index = dense.build_index(dense_config)
            revisions = [
                store.get_revision(row[0])
                for row in store.connection.execute(
                    "SELECT revision_id FROM revisions ORDER BY revision_id"
                )
            ]
            titles = {
                revision.revision_id: revision.source.title for revision in revisions
            }
            chunks = {
                chunk.chunk_id: chunk
                for chunk in store.list_collection_chunks(collection.collection_id)
            }
            retrieval_profiles = [
                _run_retrieval_profile(
                    store,
                    dense,
                    reranker,
                    collection,
                    lexical,
                    lexical_index,
                    dense_config,
                    dense_index,
                    titles,
                    mode,
                    rerank=rerank,
                )
                for mode, rerank in (
                    ("sparse", False),
                    ("dense", False),
                    ("hybrid", False),
                    ("dense", True),
                )
            ]
            ordinary = _make_ordinary_research(
                store,
                dense,
                reranker,
                collection,
                lexical,
                lexical_index,
                dense_config,
                dense_index,
                titles,
                chunking,
            )
            return {
                "schema_version": "aion-research-studio-fixture-v1",
                "fixture_kind": "synthetic_execution_replay",
                "question": QUESTION,
                "synthetic_disclosure": "All source text is authored synthetic material. Dense vectors use a deterministic signed feature-hashing test double. The reranker and research model adapters are deterministic doubles. No live model, external provider or private dataset is used.",
                "corpus": {
                    "collection_id": collection.collection_id,
                    "documents": [
                        {
                            "title": title,
                            "source_id": _source_identity(_source_ref(key, title)),
                            "provider_source_key": key,
                            "section_id": "body",
                            "text": text,
                            "revision_id": next(
                                item.revision_id
                                for item in revisions
                                if item.source.provider_source_id == key
                            ),
                        }
                        for key, title, _heading, text in SOURCES
                    ],
                    "chunk_count": len(chunks),
                },
                "indexes": {
                    "lexical_configuration_id": lexical.configuration_id,
                    "lexical_index_identity": lexical_index.index_identity,
                    "dense_configuration_id": dense_config.configuration_id,
                    "dense_index_identity": dense_index.index_identity,
                    "embedding_space_identity": space.space.identity,
                    "embedding_double": "deterministic signed feature hashing; not a semantic embedding model",
                },
                "retrieval_profiles": retrieval_profiles,
                "ordinary_research": ordinary,
                "adaptive_replay": _capture_adaptive_summary(),
                "session_replay": _capture_session_summary(),
                "provenance": {
                    "generator": "web-demo/tools/generate_fixtures.py",
                    "source_examples": [
                        "examples/104_research_session_interface.py",
                        "examples/230_aion_017b_native_retrieval.py",
                        "examples/232_aion_017d_rerank_context_synthesis.py",
                        "examples/233_aion_017e_adaptive_research.py",
                        "examples/236_aion_017g3_ordinary_agentic_research.py",
                    ],
                    "execution": "Production SQLiteCorpusStore, DenseIndexManager, ProductionResearchRuntime, ResearchPlanExecutor, run_research and ProgressiveResearchRuntime paths with deterministic synthetic test doubles.",
                },
            }
        finally:
            store.close()


def _source_hashes() -> dict[str, str]:
    names = [
        "web-demo/tools/generate_fixtures.py",
        "examples/104_research_session_interface.py",
        "examples/230_aion_017b_native_retrieval.py",
        "examples/232_aion_017d_rerank_context_synthesis.py",
        "examples/233_aion_017e_adaptive_research.py",
        "examples/236_aion_017g3_ordinary_agentic_research.py",
    ]
    return {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names
    }


def write_fixture() -> bytes:
    payload = _make_payload()
    payload["provenance"]["source_sha256"] = _source_hashes()
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    payload["fixture_sha256"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode()


def _describe_fixture_difference(
    expected_bytes: bytes, actual_bytes: bytes
) -> list[str]:
    lines = [
        f"expected bytes={len(expected_bytes)} sha256={hashlib.sha256(expected_bytes).hexdigest()}",
        f"actual bytes={len(actual_bytes)} sha256={hashlib.sha256(actual_bytes).hexdigest()}",
    ]
    try:
        expected_value = json.loads(expected_bytes)
        actual_value = json.loads(actual_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        lines.append(f"canonical JSON comparison unavailable: {error}")
        return lines

    expected_canonical = json.dumps(
        expected_value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    actual_canonical = json.dumps(
        actual_value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    if expected_canonical == actual_canonical:
        lines.append("canonical JSON values match; only serialized bytes differ")
        return lines

    expected_pretty = json.dumps(
        expected_value, ensure_ascii=False, indent=2, sort_keys=True
    )
    actual_pretty = json.dumps(
        actual_value, ensure_ascii=False, indent=2, sort_keys=True
    )
    differences = list(
        difflib.unified_diff(
            expected_pretty.splitlines(),
            actual_pretty.splitlines(),
            fromfile="regenerated canonical JSON",
            tofile="committed canonical JSON",
            lineterm="",
        )
    )
    lines.append(f"canonical JSON values differ; unified diff lines={len(differences)}")
    lines.extend(differences[:200])
    if len(differences) > 200:
        lines.append(f"... {len(differences) - 200} additional diff lines omitted")
    return lines


def _valid_fixture_digest(payload: object) -> bool:
    if not isinstance(payload, dict) or not isinstance(
        payload.get("fixture_sha256"), str
    ):
        return False
    body = {key: value for key, value in payload.items() if key != "fixture_sha256"}
    canonical = json.dumps(
        body, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return (
        hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        == payload["fixture_sha256"]
    )


def _is_fts5_score(parent: object, key: str) -> bool:
    semantics = "sqlite_fts5_bm25_lower_is_better"
    if not isinstance(parent, dict):
        return False
    if key == "score":
        return parent.get("score_type", parent.get("score_semantics")) == semantics
    if key == "original_score":
        passage = parent.get("winning_passage")
        return (
            parent.get("component") == "sparse"
            and parent.get("score_direction") == "lower_is_better"
            and isinstance(passage, dict)
            and passage.get("score_semantics") == semantics
        )
    if key == "retrieval_score":
        components = parent.get("component_provenance")
        sparse = components.get("sparse") if isinstance(components, dict) else None
        passage = sparse.get("winning_passage") if isinstance(sparse, dict) else None
        return isinstance(passage, dict) and passage.get("score_semantics") == semantics
    return False


def _fixture_semantic_differences(
    expected: object, actual: object
) -> tuple[list[str], list[str]]:
    differences: list[str] = []
    tolerated: list[str] = []

    def compare(
        path: str, left: object, right: object, parent: object, key: str
    ) -> None:
        if type(left) is not type(right):
            differences.append(f"{path}: expected {left!r}, actual {right!r}")
            return
        if isinstance(left, dict):
            for child_key in sorted(set(left) | set(right)):
                if path == "$" and child_key == "fixture_sha256":
                    continue
                child = f"{path}[{json.dumps(child_key, ensure_ascii=False)}]"
                if child_key not in left or child_key not in right:
                    differences.append(f"{child}: key presence differs")
                else:
                    compare(child, left[child_key], right[child_key], left, child_key)
            return
        if isinstance(left, list):
            if len(left) != len(right):
                differences.append(
                    f"{path}: list lengths {len(left)} and {len(right)} differ"
                )
                return
            for index, (left_item, right_item) in enumerate(
                zip(left, right, strict=True)
            ):
                compare(f"{path}[{index}]", left_item, right_item, parent, key)
            return
        if left == right:
            return
        if (
            type(left) is float
            and type(right) is float
            and math.isfinite(left)
            and math.isfinite(right)
            and _is_fts5_score(parent, key)
        ):
            ulp = max(math.ulp(left), math.ulp(right))
            if abs(left - right) <= 2 * ulp:
                tolerated.append(
                    f"{path}: SQLite FTS5 BM25 score differs by at most 2 ULP"
                )
                return
        differences.append(f"{path}: expected {left!r}, actual {right!r}")

    compare("$", expected, actual, None, "")
    return differences, tolerated


def _compare_fixture_bytes(
    expected_bytes: bytes, actual_bytes: bytes
) -> tuple[bool, list[str], list[str]]:
    try:
        expected = json.loads(expected_bytes)
        actual = json.loads(actual_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False, ["fixture is not valid UTF-8 JSON"], []
    if not _valid_fixture_digest(expected) or not _valid_fixture_digest(actual):
        return False, ["one or both fixture_sha256 values do not verify"], []
    differences, tolerated = _fixture_semantic_differences(expected, actual)
    return not differences, differences, tolerated


def main() -> int:
    expected = write_fixture()
    if "--check" in sys.argv:
        actual = OUTPUT.read_bytes() if OUTPUT.is_file() else b""
        if actual != expected:
            matches, differences, tolerated = _compare_fixture_bytes(expected, actual)
            if matches:
                if tolerated:
                    print(
                        f"Fixture consistency PASS: {OUTPUT.relative_to(ROOT)} "
                        f"(accepted {len(tolerated)} SQLite FTS5 BM25 score representations within 2 ULP)"
                    )
                else:
                    print(
                        f"Fixture consistency PASS: {OUTPUT.relative_to(ROOT)} "
                        "(canonical JSON values match)"
                    )
                return 0
            print(
                "Fixture differs from deterministic regenerated output.",
                file=sys.stderr,
            )
            for line in _describe_fixture_difference(expected, actual):
                print(f"  {line}", file=sys.stderr)
            for line in differences:
                print(f"  semantic mismatch: {line}", file=sys.stderr)
            return 1
        print(f"Fixture consistency PASS: {OUTPUT.relative_to(ROOT)}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_bytes(expected)
    print(f"Generated {OUTPUT.relative_to(ROOT)} ({len(expected)} bytes)")
    print(f"SHA-256: {hashlib.sha256(expected).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
