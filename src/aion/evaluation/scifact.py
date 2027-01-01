"""Small, strict parser and document-level metrics for original SciFact."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SciFactDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    document_id: str = Field(min_length=1)
    title: str | None
    abstract: tuple[str, ...] = Field(min_length=1)
    structured_abstract: bool | None = None

    @model_validator(mode="after")
    def valid_text(self):
        if not any(part.strip() for part in self.abstract):
            raise ValueError("SciFact abstract must contain text")
        if any(not isinstance(part, str) for part in self.abstract):
            raise ValueError("SciFact abstract sentences must be strings")
        return self

    @property
    def canonical_text(self) -> str:
        title = self.title or ""
        abstract = "\n".join(self.abstract)
        return f"{title}\n\n{abstract}" if title else abstract


class SciFactQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    query_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    partition: Literal["train", "dev", "test"]
    judgments_available: bool


class SciFactQrels(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    query_id: str
    grades: tuple[tuple[str, int], ...]

    @model_validator(mode="after")
    def unique_binary_relevance(self):
        ids = [doc_id for doc_id, _ in self.grades]
        if len(ids) != len(set(ids)) or any(grade != 1 for _, grade in self.grades):
            raise ValueError("SciFact retrieval judgments must be unique and binary")
        return self


class SciFactRationaleGroup(BaseModel):
    """One source rationale record; its sentence indices form one group."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    query_id: str
    document_id: str
    group_index: int = Field(ge=0)
    label: Literal["SUPPORT", "CONTRADICT"]
    sentence_indices: tuple[Annotated[int, Field(ge=0)], ...] = Field(min_length=1)


class SciFactProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    source_repository: str
    distribution_uri: str
    license_uri: str
    acquisition_date: date | None = None
    source_file_sha256: tuple[tuple[str, str], ...] = ()


class SciFactDataset(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    dataset_version: str
    documents: tuple[SciFactDocument, ...]
    queries: tuple[SciFactQuery, ...]
    qrels: tuple[SciFactQrels, ...]
    citation_qrels: tuple[SciFactQrels, ...] = ()
    rationale_groups: tuple[SciFactRationaleGroup, ...] = ()
    source_fingerprint: str
    provenance: SciFactProvenance
    rationale_record_count: int = Field(ge=0)
    rationale_sentence_count: int = Field(ge=0)
    rationale_group_counts_by_partition: tuple[tuple[str, int, int, int, int], ...] = ()
    rationale_counts_by_partition: tuple[tuple[str, int, int], ...]
    duplicate_cited_document_entries: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def references_resolve(self):
        doc_ids = {doc.document_id for doc in self.documents}
        query_ids = [query.query_id for query in self.queries]
        if len(doc_ids) != len(self.documents):
            raise ValueError("duplicate SciFact document identifiers")
        if len(set(query_ids)) != len(query_ids):
            raise ValueError("duplicate SciFact query identifiers")
        qids = [row.query_id for row in self.qrels]
        if len(qids) != len(set(qids)):
            raise ValueError("duplicate SciFact qrels query identifiers")
        query_map = {query.query_id: query for query in self.queries}
        for row in self.qrels:
            if row.query_id not in query_map:
                raise ValueError(f"qrels reference missing query {row.query_id}")
            if not query_map[row.query_id].judgments_available:
                raise ValueError("qrels cannot reference an unlabeled query")
            missing = {doc for doc, _ in row.grades} - doc_ids
            if missing:
                raise ValueError(
                    f"qrels reference missing documents: {sorted(missing)}"
                )
        citation_qids = [row.query_id for row in self.citation_qrels]
        if len(citation_qids) != len(set(citation_qids)):
            raise ValueError("duplicate SciFact citation qrels query identifiers")
        for row in self.citation_qrels:
            if row.query_id not in query_map:
                raise ValueError(
                    f"citation qrels reference missing query {row.query_id}"
                )
            if not query_map[row.query_id].judgments_available:
                raise ValueError("citation qrels cannot reference an unlabeled query")
            missing = {doc for doc, _ in row.grades} - doc_ids
            if missing:
                raise ValueError(
                    f"citation qrels reference missing documents: {sorted(missing)}"
                )
        return self

    @property
    def corpus_fingerprint(self) -> str:
        return _fingerprint([row.model_dump(mode="json") for row in self.documents])

    @property
    def query_fingerprint(self) -> str:
        return _fingerprint([row.model_dump(mode="json") for row in self.queries])

    @property
    def judgment_fingerprint(self) -> str:
        return _fingerprint([row.model_dump(mode="json") for row in self.qrels])

    @property
    def citation_judgment_fingerprint(self) -> str:
        """Fingerprint for document retrieval qrels from source cited_doc_ids."""
        return _fingerprint(
            [row.model_dump(mode="json") for row in self.citation_qrels]
        )


def _fingerprint(value: object) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _read_jsonl(path: Path) -> tuple[dict, ...]:
    if not path.is_file():
        raise ValueError(f"required SciFact source file is missing: {path.name}")
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: malformed JSON") from error
            if not isinstance(value, dict):
                raise TypeError(f"{path}:{line_number}: expected a JSON object")
            rows.append(value)
    return tuple(rows)


def load_original_scifact(root: str | Path) -> SciFactDataset:
    """Load original release files; never combines the BEIR representation."""
    folder = Path(root)
    corpus_rows = _read_jsonl(folder / "corpus.jsonl")
    dev_rows = _read_jsonl(folder / "claims_dev.jsonl")
    train_rows = _read_jsonl(folder / "claims_train.jsonl")
    test_rows = _read_jsonl(folder / "claims_test.jsonl")
    documents = tuple(
        SciFactDocument(
            document_id=str(row["doc_id"]),
            title=row.get("title"),
            abstract=tuple(row["abstract"]),
            structured_abstract=row.get("structured"),
        )
        for row in corpus_rows
    )
    queries: list[SciFactQuery] = []
    qrels: list[SciFactQrels] = []
    citation_qrels: list[SciFactQrels] = []
    rationale_record_count = 0
    rationale_sentence_count = 0
    rationale_by_partition = {"train": [0, 0], "dev": [0, 0]}
    rationale_groups: list[SciFactRationaleGroup] = []
    rationale_group_counts = {"train": [0, 0, 0, 0], "dev": [0, 0, 0, 0]}
    duplicate_cited_document_entries = 0
    source_abstracts = {
        str(row.get("doc_id")): row.get("abstract") for row in corpus_rows
    }
    for partition, rows, labeled in (
        ("train", train_rows, True),
        ("dev", dev_rows, True),
        ("test", test_rows, False),
    ):
        for row in rows:
            query_id = str(row["id"])
            cited = row.get("cited_doc_ids", [])
            if not isinstance(cited, list) or any(
                str(document_id) not in source_abstracts for document_id in cited
            ):
                raise ValueError(f"claim {query_id} has invalid cited document IDs")
            duplicate_cited_document_entries += len(cited) - len(set(cited))
            queries.append(
                SciFactQuery(
                    query_id=query_id,
                    text=row["claim"],
                    partition=partition,
                    judgments_available=labeled,
                )
            )
            if labeled:
                evidence = row.get("evidence", {})
                if not isinstance(evidence, dict):
                    raise ValueError(f"claim {query_id} has malformed evidence")
                for document_id, rationales in evidence.items():
                    if str(document_id) not in source_abstracts:
                        raise ValueError(
                            f"claim {query_id} references missing document {document_id}"
                        )
                    if not isinstance(rationales, list):
                        raise TypeError(
                            f"claim {query_id} has malformed rationale list"
                        )
                    for group_index, rationale in enumerate(rationales):
                        if not isinstance(rationale, dict):
                            raise TypeError(
                                f"claim {query_id} has malformed rationale record"
                            )
                        if rationale.get("label") not in {"SUPPORT", "CONTRADICT"}:
                            raise ValueError(
                                f"claim {query_id} has invalid rationale label"
                            )
                        indexes = rationale.get("sentences")
                        if not isinstance(indexes, list) or not indexes:
                            raise ValueError(
                                f"claim {query_id} has missing rationale sentence indexes"
                            )
                        abstract = source_abstracts[str(document_id)]
                        if not isinstance(abstract, list):
                            raise TypeError(
                                f"source document {document_id} has malformed abstract"
                            )
                        if any(
                            not isinstance(index, int)
                            or isinstance(index, bool)
                            or index < 0
                            or index >= len(abstract)
                            for index in indexes
                        ):
                            raise ValueError(
                                f"claim {query_id} has an invalid rationale sentence index"
                            )
                        rationale_record_count += 1
                        rationale_sentence_count += len(indexes)
                        rationale_by_partition[partition][0] += 1
                        rationale_by_partition[partition][1] += len(indexes)
                        rationale_groups.append(
                            SciFactRationaleGroup(
                                query_id=query_id,
                                document_id=str(document_id),
                                group_index=group_index,
                                label=rationale["label"],
                                sentence_indices=tuple(indexes),
                            )
                        )
                        rationale_group_counts[partition][0] += 1
                        rationale_group_counts[partition][1] += len(indexes)
                        rationale_group_counts[partition][2] += int(
                            rationale["label"] == "SUPPORT"
                        )
                        rationale_group_counts[partition][3] += int(
                            rationale["label"] == "CONTRADICT"
                        )
                grades = tuple(sorted((str(doc_id), 1) for doc_id in evidence))
                qrels.append(SciFactQrels(query_id=query_id, grades=grades))
                citation_qrels.append(
                    SciFactQrels(
                        query_id=query_id,
                        grades=tuple(sorted({(str(doc_id), 1) for doc_id in cited})),
                    )
                )
    file_hashes = tuple(
        (
            path.name,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        for path in (
            folder / "corpus.jsonl",
            folder / "claims_train.jsonl",
            folder / "claims_dev.jsonl",
            folder / "claims_test.jsonl",
        )
    )
    source_hash = _fingerprint(file_hashes)
    return SciFactDataset(
        dataset_version="original-scifact-release-latest",
        documents=documents,
        queries=tuple(queries),
        qrels=tuple(qrels),
        citation_qrels=tuple(citation_qrels),
        rationale_groups=tuple(rationale_groups),
        source_fingerprint=source_hash,
        provenance=SciFactProvenance(
            source_repository="https://github.com/allenai/scifact",
            distribution_uri="https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz",
            license_uri="https://github.com/allenai/scifact/blob/master/LICENSE.md",
            source_file_sha256=file_hashes,
        ),
        rationale_record_count=rationale_record_count,
        rationale_sentence_count=rationale_sentence_count,
        rationale_group_counts_by_partition=tuple(
            (partition, counts[0], counts[1], counts[2], counts[3])
            for partition, counts in rationale_group_counts.items()
        ),
        rationale_counts_by_partition=tuple(
            (partition, counts[0], counts[1])
            for partition, counts in rationale_by_partition.items()
        ),
        duplicate_cited_document_entries=duplicate_cited_document_entries,
    )


class DocumentRank(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    rank: int = Field(ge=1)
    document_id: str
    original_chunk_rank: int = Field(ge=1)
    score: float


class DocumentRankingProjection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    documents: tuple[DocumentRank, ...]
    chunk_candidate_count: int = Field(ge=0)
    returned_chunk_count: int = Field(ge=0)
    requested_document_depth: int = Field(gt=0)
    complete_through_k: int = Field(ge=0)
    corpus_exhausted: bool
    completeness: Literal["complete", "capture_depth_limited", "failed"]


def project_chunk_capture(
    ranked: Sequence[tuple[str, int, float]],
    *,
    chunk_candidate_count: int,
    requested_document_depth: int,
    retrieval_succeeded: bool = True,
) -> DocumentRankingProjection:
    """Project chunk order and state whether its unique-document prefix is complete.

    The first K unique documents are complete if K appear before the capture
    boundary, or if every matching chunk was captured. Otherwise another
    unseen document could occur beyond the captured chunk depth.
    """
    if chunk_candidate_count < len(ranked):
        raise ValueError("returned chunk count exceeds matching candidate count")
    documents = project_ranked_chunks(ranked)
    exhausted = chunk_candidate_count == len(ranked)
    complete = len(documents) >= requested_document_depth or exhausted
    return DocumentRankingProjection(
        documents=documents,
        chunk_candidate_count=chunk_candidate_count,
        returned_chunk_count=len(ranked),
        requested_document_depth=requested_document_depth,
        complete_through_k=(requested_document_depth if complete else len(documents)),
        corpus_exhausted=exhausted if retrieval_succeeded else False,
        completeness=(
            "failed"
            if not retrieval_succeeded
            else "complete"
            if complete
            else "capture_depth_limited"
        ),
    )


def project_ranked_chunks(
    ranked: Iterable[tuple[str, int, float]],
) -> tuple[DocumentRank, ...]:
    """Keep the first occurrence of each original benchmark document ID."""
    output = []
    seen = set()
    for document_id, chunk_rank, score in ranked:
        if document_id in seen:
            continue
        seen.add(document_id)
        output.append(
            DocumentRank(
                rank=len(output) + 1,
                document_id=document_id,
                original_chunk_rank=chunk_rank,
                score=score,
            )
        )
    return tuple(output)


class DocumentMetric(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    metric: str
    cutoff: int
    value: float | None
    status: Literal["defined", "undefined", "unavailable"]
    reason: str | None = None


def document_ir_metrics(
    ranked_document_ids: Sequence[str],
    grades: Mapping[str, int] | None,
    cutoffs: Sequence[int] = (1, 5, 10, 20, 100),
    *,
    retrieval_succeeded: bool = True,
    complete_through_k: int | None = None,
) -> tuple[DocumentMetric, ...]:
    """Versioned conventional document IR metrics (`scifact_document_ir_v1`).

    Unjudged retrieved documents are nonrelevant. Precision divides by requested
    K; AP divides by all known relevant documents. No-relevant queries have
    defined precision/hit but undefined recall, RR, AP and nDCG.
    """
    if any(k <= 0 for k in cutoffs) or len(set(cutoffs)) != len(cutoffs):
        raise ValueError("metric cutoffs must be unique positive integers")
    if len(set(ranked_document_ids)) != len(ranked_document_ids):
        raise ValueError("projected document identities must be unique")
    if grades is not None and any(
        not isinstance(grade, int) or isinstance(grade, bool) or grade < 0
        for grade in grades.values()
    ):
        raise ValueError("relevance grades must be nonnegative integers")
    rows = []
    for k in cutoffs:
        if not retrieval_succeeded:
            rows.extend(
                DocumentMetric(
                    metric=name,
                    cutoff=k,
                    value=None,
                    status="unavailable",
                    reason="retrieval failed",
                )
                for name in ("precision", "recall", "hit", "mrr", "map", "ndcg")
            )
            continue
        if complete_through_k is not None and k > complete_through_k:
            rows.extend(
                DocumentMetric(
                    metric=name,
                    cutoff=k,
                    value=None,
                    status="unavailable",
                    reason="captured unique-document prefix is too shallow",
                )
                for name in ("precision", "recall", "hit", "mrr", "map", "ndcg")
            )
            continue
        if grades is None:
            rows.extend(
                DocumentMetric(
                    metric=name,
                    cutoff=k,
                    value=None,
                    status="unavailable",
                    reason="judgments unavailable",
                )
                for name in ("precision", "recall", "hit", "mrr", "map", "ndcg")
            )
            continue
        top = ranked_document_ids[:k]
        relevant_count = sum(grade > 0 for grade in grades.values())
        ranks = [
            rank for rank, doc_id in enumerate(top, 1) if grades.get(doc_id, 0) > 0
        ]
        rows.append(
            DocumentMetric(
                metric="precision", cutoff=k, value=len(ranks) / k, status="defined"
            )
        )
        rows.append(
            DocumentMetric(
                metric="hit", cutoff=k, value=float(bool(ranks)), status="defined"
            )
        )
        if not relevant_count:
            rows.extend(
                DocumentMetric(
                    metric=name,
                    cutoff=k,
                    value=None,
                    status="undefined",
                    reason="no known relevant documents",
                )
                for name in ("recall", "mrr", "map", "ndcg")
            )
            continue
        rows.append(
            DocumentMetric(
                metric="recall",
                cutoff=k,
                value=len(ranks) / relevant_count,
                status="defined",
            )
        )
        rows.append(
            DocumentMetric(
                metric="mrr",
                cutoff=k,
                value=(1 / ranks[0] if ranks else 0.0),
                status="defined",
            )
        )
        ap = sum(index / rank for index, rank in enumerate(ranks, 1)) / relevant_count
        rows.append(DocumentMetric(metric="map", cutoff=k, value=ap, status="defined"))
        dcg = sum(
            (2 ** grades.get(doc_id, 0) - 1) / __import__("math").log2(rank + 1)
            for rank, doc_id in enumerate(top, 1)
        )
        ideal = sorted((grade for grade in grades.values() if grade > 0), reverse=True)[
            :k
        ]
        idcg = sum(
            (2**grade - 1) / __import__("math").log2(rank + 1)
            for rank, grade in enumerate(ideal, 1)
        )
        rows.append(
            DocumentMetric(
                metric="ndcg",
                cutoff=k,
                value=(dcg / idcg if idcg else None),
                status=("defined" if idcg else "undefined"),
            )
        )
    return tuple(rows)
