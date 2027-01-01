"""Question-local runtime and evaluator adapters for HotpotQA distractor rows.

The adapter deliberately returns separate objects: runtime inputs never contain
answers, supporting-fact labels, or question-type annotations.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from typing import Annotated, Literal
from urllib.parse import quote

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from aion.retrieval.corpus import CanonicalDocument
from aion.retrieval.documents import SourceReference

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
ExactText = Annotated[str, StringConstraints(min_length=1)]


def _canonical_document_identity(title: str) -> str:
    title_hash = hashlib.sha256(title.encode("utf-8")).hexdigest()
    source = SourceReference(
        provider="hotpotqa-distractor-v1",
        provider_source_id=f"title:{title_hash}",
        title=title,
        canonical_url="https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_")),
        source_type="candidate_supplied_wikipedia_context",
        publication_source="HotpotQA distractor validation context",
    )
    return CanonicalDocument.from_source(source).document_id


class HotpotSentence(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    sentence_index: int = Field(ge=0)
    text: ExactText
    start_offset: int = Field(ge=0)
    end_offset: int = Field(gt=0)

    @model_validator(mode="after")
    def offsets_match_text(self):
        if self.end_offset - self.start_offset != len(self.text):
            raise ValueError("sentence offsets must exactly span the sentence text")
        return self


class HotpotCandidateDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    title: NonEmpty
    source_document_identity: NonEmpty
    sentences: tuple[HotpotSentence, ...] = Field(min_length=1)
    canonical_text: ExactText
    content_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def text_and_offsets_are_exact(self):
        expected_parts: list[str] = []
        cursor = 0
        for index, sentence in enumerate(self.sentences):
            if sentence.sentence_index != index:
                raise ValueError("candidate sentence indices must be ordered and dense")
            if index:
                expected_parts.append("\n")
                cursor += 1
            if sentence.start_offset != cursor:
                raise ValueError(
                    "sentence offsets do not match canonical document text"
                )
            expected_parts.append(sentence.text)
            cursor += len(sentence.text)
            if sentence.end_offset != cursor:
                raise ValueError(
                    "sentence offsets do not match canonical document text"
                )
        expected = "".join(expected_parts)
        if expected != self.canonical_text:
            raise ValueError(
                "canonical text does not preserve ordered source sentences"
            )
        if hashlib.sha256(expected.encode("utf-8")).hexdigest() != self.content_sha256:
            raise ValueError("candidate content checksum mismatch")
        return self


class HotpotRuntimeInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    question_id: NonEmpty
    question: ExactText
    candidate_documents: tuple[HotpotCandidateDocument, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def titles_are_unambiguous(self):
        titles = [document.title for document in self.candidate_documents]
        if len(titles) != len(set(titles)):
            raise ValueError("duplicate candidate titles are ambiguous")
        return self


class HotpotSupportingFact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    title: NonEmpty
    sentence_index: int = Field(ge=0)
    document_identity: NonEmpty
    sentence_start_offset: int = Field(ge=0)
    sentence_end_offset: int = Field(gt=0)


class HotpotJudgment(BaseModel):
    """Evaluator-only labels; never accepted by retrieval request builders."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    question_id: NonEmpty
    question_type: Literal["bridge", "comparison"]
    level: NonEmpty
    answer: str
    supporting_facts: tuple[HotpotSupportingFact, ...]
    mapping_issues: tuple[NonEmpty, ...] = ()


class HotpotAdaptation(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    runtime: HotpotRuntimeInput
    judgment: HotpotJudgment


class HotpotEvidenceMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    required_document_count: int = Field(ge=0)
    recovered_document_count: int = Field(ge=0)
    supporting_document_recall: float | None = Field(default=None, ge=0, le=1)
    supporting_document_hit: bool | None = None
    complete_supporting_document_recovery: bool | None = None
    required_fact_count: int = Field(ge=0)
    recovered_fact_count: int = Field(ge=0)
    supporting_fact_recall: float | None = Field(default=None, ge=0, le=1)
    supporting_fact_precision: float | None = Field(default=None, ge=0, le=1)
    complete_supporting_fact_recovery: bool | None = None
    annotation_mapping_status: Literal["complete", "partial", "unresolved"]


class HotpotDocumentRankingMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    reciprocal_rank: float | None = Field(default=None, ge=0, le=1)
    ndcg: float | None = Field(default=None, ge=0, le=1)
    average_precision: float | None = Field(default=None, ge=0, le=1)
    evaluated_depth: int = Field(ge=0)


def adapt_hotpot_row(row: Mapping[str, object]) -> HotpotAdaptation:
    """Adapt one dataset row and report annotation mapping issues explicitly."""
    required = {
        "id",
        "question",
        "answer",
        "type",
        "level",
        "context",
        "supporting_facts",
    }
    missing = required - set(row)
    if missing:
        raise ValueError(f"HotpotQA row is missing fields: {sorted(missing)}")
    context = row["context"]
    if not isinstance(context, Mapping):
        raise TypeError("HotpotQA context must be a mapping")
    titles = context.get("title")
    sentence_lists = context.get("sentences")
    if not isinstance(titles, list) or not isinstance(sentence_lists, list):
        raise TypeError("HotpotQA context needs parallel title and sentence lists")
    if len(titles) != len(sentence_lists):
        raise ValueError("candidate title and paragraph counts differ")
    documents: list[HotpotCandidateDocument] = []
    issues: list[str] = []
    title_to_document: dict[str, HotpotCandidateDocument] = {}
    ambiguous_titles: set[str] = set()
    for title, raw_sentences in zip(titles, sentence_lists, strict=True):
        if not isinstance(title, str) or not isinstance(raw_sentences, list):
            raise TypeError("candidate document has invalid title or sentences")
        if title in title_to_document:
            issues.append(f"duplicate_candidate_title:{title}")
            ambiguous_titles.add(title)
            title_to_document.pop(title, None)
            continue
        if not raw_sentences or any(
            not isinstance(sentence, str) for sentence in raw_sentences
        ):
            raise ValueError(f"candidate document {title!r} has invalid sentences")
        sentences: list[HotpotSentence] = []
        parts: list[str] = []
        cursor = 0
        for index, sentence_text in enumerate(raw_sentences):
            if index:
                parts.append("\n")
                cursor += 1
            start = cursor
            parts.append(sentence_text)
            cursor += len(sentence_text)
            sentences.append(
                HotpotSentence(
                    sentence_index=index,
                    text=sentence_text,
                    start_offset=start,
                    end_offset=cursor,
                )
            )
        canonical_text = "".join(parts)
        document = HotpotCandidateDocument(
            title=title,
            source_document_identity=_canonical_document_identity(title),
            sentences=tuple(sentences),
            canonical_text=canonical_text,
            content_sha256=hashlib.sha256(canonical_text.encode("utf-8")).hexdigest(),
        )
        documents.append(document)
        title_to_document[title] = document

    supporting = row["supporting_facts"]
    if not isinstance(supporting, Mapping):
        raise TypeError("supporting_facts must be a mapping")
    support_titles = supporting.get("title")
    support_indices = supporting.get("sent_id")
    if not isinstance(support_titles, list) or not isinstance(support_indices, list):
        raise TypeError("supporting facts need parallel title and sent_id lists")
    if len(support_titles) != len(support_indices):
        raise ValueError("supporting-fact title and sentence counts differ")
    support_rows: list[HotpotSupportingFact] = []
    for title, index in zip(support_titles, support_indices, strict=True):
        if not isinstance(title, str) or not isinstance(index, int):
            issues.append("invalid_supporting_fact_shape")
            continue
        if title in ambiguous_titles:
            issues.append(f"supporting_title_ambiguous_candidate:{title}")
            continue
        document = title_to_document.get(title)
        if document is None:
            issues.append(f"supporting_title_not_unique_candidate:{title}")
            continue
        if index < 0 or index >= len(document.sentences):
            issues.append(f"supporting_sentence_out_of_range:{title}:{index}")
            continue
        sentence = document.sentences[index]
        support_rows.append(
            HotpotSupportingFact(
                title=title,
                sentence_index=index,
                document_identity=document.source_document_identity,
                sentence_start_offset=sentence.start_offset,
                sentence_end_offset=sentence.end_offset,
            )
        )

    runtime = HotpotRuntimeInput(
        question_id=str(row["id"]),
        question=str(row["question"]),
        candidate_documents=tuple(documents),
    )
    judgment = HotpotJudgment(
        question_id=str(row["id"]),
        question_type=str(row["type"]),
        level=str(row["level"]),
        answer=str(row["answer"]),
        supporting_facts=tuple(support_rows),
        mapping_issues=tuple(issues),
    )
    return HotpotAdaptation(runtime=runtime, judgment=judgment)


def deterministic_stratified_sample(
    rows: Iterable[Mapping[str, object]], *, seed: str, per_type: int
) -> tuple[Mapping[str, object], ...]:
    """Select fixed counts by SHA-256 rank within verified HotpotQA categories."""
    if per_type < 1:
        raise ValueError("per_type must be positive")
    groups: dict[str, list[Mapping[str, object]]] = {"bridge": [], "comparison": []}
    for row in rows:
        question_type = row.get("type")
        if question_type in groups:
            groups[str(question_type)].append(row)
    if any(len(group) < per_type for group in groups.values()):
        raise ValueError("dataset does not contain enough examples in each stratum")
    selected: list[Mapping[str, object]] = []
    for question_type in ("bridge", "comparison"):
        ranked = sorted(
            groups[question_type],
            key=lambda row: hashlib.sha256(f"{seed}:{row['id']}".encode()).hexdigest(),
        )
        selected.extend(ranked[:per_type])
    return tuple(selected)


def authored_subset_ids(
    selected_rows: Iterable[Mapping[str, object]], *, seed: str, per_type: int
) -> tuple[str, ...]:
    """Choose a deterministic balanced authoring subset without reading labels."""
    groups: dict[str, list[Mapping[str, object]]] = {"bridge": [], "comparison": []}
    for row in selected_rows:
        if row.get("type") in groups:
            groups[str(row["type"])].append(row)
    ids: list[str] = []
    for question_type in ("bridge", "comparison"):
        ranked = sorted(
            groups[question_type],
            key=lambda row: hashlib.sha256(f"{seed}:{row['id']}".encode()).hexdigest(),
        )
        ids.extend(str(row["id"]) for row in ranked[:per_type])
    return tuple(ids)


def complete_supporting_fact_ids(judgment: HotpotJudgment) -> tuple[str, ...]:
    """Stable required sentence identities, keeping repeated annotations visible."""
    return tuple(
        f"{fact.document_identity}:{fact.sentence_index}"
        for fact in judgment.supporting_facts
    )


def evaluate_hotpot_candidates(
    judgment: HotpotJudgment,
    *,
    ranked_document_titles: Iterable[str],
    ranked_sentence_keys: Iterable[tuple[str, int]],
) -> HotpotEvidenceMetrics:
    """Score candidate evidence recovery without inferring answer correctness."""
    required_documents = {fact.title for fact in judgment.supporting_facts}
    required_facts = {
        (fact.title, fact.sentence_index) for fact in judgment.supporting_facts
    }
    returned_documents = set(ranked_document_titles)
    returned_sentences = set(ranked_sentence_keys)
    recovered_documents = required_documents & returned_documents
    recovered_facts = required_facts & returned_sentences
    mapping_status: Literal["complete", "partial", "unresolved"] = (
        "unresolved"
        if not judgment.supporting_facts
        else "partial"
        if judgment.mapping_issues
        else "complete"
    )
    document_recall = (
        len(recovered_documents) / len(required_documents)
        if required_documents
        else None
    )
    fact_recall = len(recovered_facts) / len(required_facts) if required_facts else None
    fact_precision = (
        len(recovered_facts) / len(returned_sentences) if returned_sentences else None
    )
    return HotpotEvidenceMetrics(
        required_document_count=len(required_documents),
        recovered_document_count=len(recovered_documents),
        supporting_document_recall=document_recall,
        supporting_document_hit=bool(recovered_documents)
        if required_documents
        else None,
        complete_supporting_document_recovery=(
            recovered_documents == required_documents if required_documents else None
        ),
        required_fact_count=len(required_facts),
        recovered_fact_count=len(recovered_facts),
        supporting_fact_recall=fact_recall,
        supporting_fact_precision=fact_precision,
        complete_supporting_fact_recovery=(
            recovered_facts == required_facts if required_facts else None
        ),
        annotation_mapping_status=mapping_status,
    )


def evaluate_hotpot_document_ranking(
    judgment: HotpotJudgment,
    ranked_document_titles: Iterable[str],
    *,
    depth: int,
) -> HotpotDocumentRankingMetrics:
    """Binary supporting-document MRR, nDCG, and AP at a fixed ranking depth."""
    if depth < 1:
        raise ValueError("ranking depth must be positive")
    required = {fact.title for fact in judgment.supporting_facts}
    if not required:
        return HotpotDocumentRankingMetrics(evaluated_depth=0)
    ranked = tuple(ranked_document_titles)[:depth]
    relevance = [int(title in required) for title in ranked]
    relevant_ranks = [
        index for index, is_relevant in enumerate(relevance, 1) if is_relevant
    ]
    reciprocal_rank = 1 / relevant_ranks[0] if relevant_ranks else 0.0
    dcg = sum(value / math.log2(rank + 1) for rank, value in enumerate(relevance, 1))
    ideal_count = min(len(required), depth)
    ideal_dcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    ndcg = dcg / ideal_dcg
    hits = 0
    precision_sum = 0.0
    for rank, value in enumerate(relevance, 1):
        if value:
            hits += 1
            precision_sum += hits / rank
    average_precision = precision_sum / len(required)
    return HotpotDocumentRankingMetrics(
        reciprocal_rank=reciprocal_rank,
        ndcg=ndcg,
        average_precision=average_precision,
        evaluated_depth=depth,
    )


def population_checksum(question_ids: Iterable[str]) -> str:
    payload = "\n".join(sorted(question_ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def stable_json_checksum(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
