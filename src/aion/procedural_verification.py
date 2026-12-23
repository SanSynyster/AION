"""Deterministic checks of known research requirements against run records.

This module checks procedure and provenance only. It does not assess whether
registered evidence supports scientific conclusions.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from aion.evidence import EvidenceRecord

RequirementStatus = Literal[
    "satisfied",
    "partially_satisfied",
    "not_executed",
    "execution_failed",
    "incorrect_execution",
    "unsupported",
    "unassessable",
    "not_applicable",
]


class RequirementOutcome(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    requirement_id: str
    description: str
    requirement_type: str
    origin: str
    objective_id: str | None = None
    status: RequirementStatus
    matching_execution_records: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()
    source_ids: tuple[str, ...] = ()
    document_references: tuple[str, ...] = ()
    document_provenance: tuple[dict[str, object], ...] = ()
    justification: str
    unavailable_information: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


class CandidateExecutionCheck(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    candidate_text: str
    status: Literal["consistent", "inconsistent", "unassessable"]
    justification: str


class ProceduralVerificationReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    original_question: str
    requirement_inventory_status: Literal["complete", "incomplete", "unknown"]
    requirement_inventory_provenance: str
    requirements: tuple[RequirementOutcome, ...]
    unresolved_requirements: tuple[str, ...]
    unsupported_requirements: tuple[str, ...]
    incorrect_execution_findings: tuple[str, ...]
    candidate_execution_claim_checks: tuple[CandidateExecutionCheck, ...] = ()
    limitations: tuple[str, ...] = ()
    counts: dict[str, int] = Field(default_factory=dict)
    scientific_validity: Literal["not_assessed"] = "not_assessed"

    def serialise(self) -> str:
        return self.model_dump_json(indent=2)


def _dict(value):
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return dict(value) if isinstance(value, Mapping) else {}


def _items(value):
    return (
        list(value)
        if isinstance(value, Sequence) and not isinstance(value, str)
        else []
    )


def _unwrap(value):
    row = _dict(value)
    if "research_run" in row and isinstance(row["research_run"], Mapping):
        row = dict(row["research_run"])
    inv = row.get("investigation_outcome")
    if isinstance(inv, Mapping):
        return row, dict(inv)
    return row, row


def _collect_records(inv):
    """Collect outcome records; selected plans/proposals are never executions."""
    records = []
    for i, raw in enumerate(_items(inv.get("execution_outcomes"))):
        item = _dict(raw)
        if item:
            records.append((f"execution_outcomes[{i}]", item))
    initial = _dict(inv.get("initial_execution"))
    for i, raw in enumerate(_items(initial.get("events"))):
        item = _dict(raw)
        if item.get("stage") in {"production_action", "numeric_result"}:
            records.append((f"initial_execution.events[{i}]", item))
    for i, raw in enumerate(_items(inv.get("events"))):
        item = _dict(raw)
        if (
            item.get("stage") in {"production_action", "numeric_result"}
            or item.get("record_type") == "execution"
        ):
            records.append((f"events[{i}]", item))
    return records


def _action(record):
    return str(
        record.get("action") or record.get("operation") or record.get("tool") or ""
    )


def _status(record):
    value = str(record.get("status") or record.get("outcome") or "").lower()
    if value in {"completed", "success", "succeeded"}:
        return "completed"
    if value in {"failed", "failure", "transport_failure", "error"}:
        return "failed"
    return value


def _outputs(record):
    out = record.get("output") or record.get("result") or record.get("visible_output")
    return _dict(out)


def _infer_kind(req):
    value = " ".join(
        str(req.get(k, ""))
        for k in ("requirement_type", "kind", "operation", "description")
    ).lower()
    if req.get("supported") is False or req.get("origin") == "unsupported":
        return "unsupported_capability"
    if any(
        x in value
        for x in ("meta-analysis", "meta analysis", "heterogeneity", "pooled effect")
    ):
        return "unsupported_capability"
    if any(x in value for x in ("pdf", "page", "document")):
        if any(x in value for x in ("read", "page evidence", "page-level")):
            return "document_reading"
        return "document_acquisition"
    if any(x in value for x in ("search", "retrieve", "literature")):
        return "search"
    if any(x in value for x in ("evidence", "passage")):
        return "evidence_registration"
    if any(
        x in value
        for x in (
            "calculate",
            "calculation",
            "mean",
            "percentage",
            "accuracy",
            "statistic",
        )
    ):
        return "numerical_operation"
    if "inspect" in value:
        return "source_inspection"
    return "operation"


def _requirements(inv):
    # Explicit application supplied inventory has precedence. Existing objective
    # requirements retain their provenance, but do not imply inventory coverage.
    inventory = _dict(inv.get("requirement_inventory"))
    if inventory:
        rows = _items(inventory.get("requirements"))
        complete = inventory.get("completeness")
        status = complete if complete in {"complete", "incomplete"} else "unknown"
        provenance = str(inventory.get("provenance", "application_supplied"))
        return [_dict(x) for x in rows], status, provenance
    rows = []
    for raw in _items(inv.get("requirements")):
        rows.append(_dict(raw))
    if not rows:
        for objective in _items(inv.get("objectives")):
            obj = _dict(objective)
            procedural = _items(obj.get("procedural_requirements"))
            if obj.get("unsupported") and not procedural:
                procedural = [
                    obj.get("description", "Unsupported requested capability")
                ]
            for j, text in enumerate(procedural):
                rows.append(
                    {
                        "requirement_id": f"{obj.get('objective_id', 'objective')}:{j + 1}",
                        "description": text,
                        "operation": text,
                        "origin": obj.get("provenance", "extracted"),
                        "supported": not obj.get("unsupported", False),
                        "objective_id": obj.get("objective_id"),
                        "unsupported_reason": obj.get("unsupported_reason"),
                    }
                )
    declared = inv.get("requirement_inventory_complete")
    status = (
        "complete"
        if declared is True
        else "incomplete"
        if declared is False
        else "unknown"
    )
    provenance = (
        "investigation requirements; completeness not established"
        if status == "unknown"
        else "authoritative inventory marker"
    )
    return rows, status, provenance


def _candidate_texts(candidate):
    if isinstance(candidate, str):
        return [candidate] if candidate else []
    row = _dict(candidate)
    if not row:
        return []
    if isinstance(row.get("rendered_markdown"), str):
        return [row["rendered_markdown"]]
    response = _dict(row.get("content"))
    result = []
    for key in ("findings", "interpretations", "numerical_findings"):
        for item in _items(response.get(key)):
            d = _dict(item)
            if d.get("text"):
                result.append(str(d["text"]))
    return result


def _candidate_checks(texts, records, inv):
    all_text = "\n".join(texts)
    checks = []
    if not all_text:
        return checks
    complete = bool(inv.get("execution_history_complete", False))
    lower = all_text.lower()
    operations = [_action(r) for _, r in records]
    if re.search(
        r"\b(tool|using tools?|calculated with|executed)\b", lower
    ) and re.search(r"\b(mean|percentage.change|calculation|operation)\b", lower):
        relevant = [a for a in operations if a.startswith("calculate_")]
        if relevant:
            checks.append(
                CandidateExecutionCheck(
                    candidate_text="Candidate claims a calculation/tool execution.",
                    status="consistent"
                    if any(
                        _status(r) == "completed"
                        and _action(r).startswith("calculate_")
                        for _, r in records
                    )
                    else "inconsistent"
                    if complete
                    else "unassessable",
                    justification="Compared explicit calculation language with completed numerical execution records.",
                )
            )
        else:
            checks.append(
                CandidateExecutionCheck(
                    candidate_text="Candidate claims a calculation/tool execution.",
                    status="inconsistent" if complete else "unassessable",
                    justification="No completed numerical execution record is present.",
                )
            )
    if any(
        phrase in lower
        for phrase in (
            "assessment succeeded",
            "assessment was accepted",
            "assessment failed",
            "assessment was rejected",
        )
    ):
        outcomes = _items(inv.get("assessment_history"))
        known = [_dict(o).get("status") for o in outcomes]
        claims_success = (
            "assessment failed" not in lower and "assessment was rejected" not in lower
        )
        actual_success = any(x in {"accepted", "valid", "completed"} for x in known)
        actual_failure = any(
            x in {"rejected", "invalid", "failed", "unavailable"} for x in known
        )
        aligned = actual_success if claims_success else actual_failure
        opposite = actual_failure if claims_success else actual_success
        checks.append(
            CandidateExecutionCheck(
                candidate_text="Candidate makes an assessment-status claim.",
                status="consistent"
                if aligned
                else "inconsistent"
                if opposite
                else "unassessable",
                justification="Compared the claim with application-owned assessment history.",
            )
        )
    if "pdf" in lower and ("retrieved" in lower or "downloaded" in lower):
        doc_done = any(
            _outputs(r).get("output_type") == "extracted_document"
            and _status(r) == "completed"
            for _, r in records
        )
        checks.append(
            CandidateExecutionCheck(
                candidate_text="Candidate claims PDF acquisition.",
                status="consistent"
                if doc_done
                else "inconsistent"
                if complete
                else "unassessable",
                justification="Compared the claim with completed document acquisition records.",
            )
        )
    if "entire document" in lower or "all pages" in lower or "full document" in lower:
        events = _items(_dict(inv.get("source_workspace")).get("events"))
        pages = {
            str(_dict(e).get("page_number"))
            for e in events
            if _dict(e).get("operation") in {"read", "read_section"}
            and _dict(e).get("page_number") is not None
        }
        page_count = max(
            [
                int(_dict(e).get("page_count"))
                for e in events
                if str(_dict(e).get("page_count", "")).isdigit()
            ]
            or [0]
        )
        status = (
            "inconsistent" if page_count and len(pages) < page_count else "unassessable"
        )
        checks.append(
            CandidateExecutionCheck(
                candidate_text="Candidate claims complete document reading.",
                status=status,
                justification=f"Recorded page count={page_count or 'unknown'}; distinct read page locators={len(pages)}.",
            )
        )
    return checks


def verify_procedural_requirements(
    investigation_result, candidate_response=None
) -> ProceduralVerificationReport:
    """Check requirements against recorded actions, results, sources and ledger.

    The function is observational. Missing records become ``unassessable`` unless
    the run explicitly declares its execution history complete.
    """
    root, inv = _unwrap(investigation_result)
    question = str(
        inv.get("original_question")
        or root.get("original_question")
        or inv.get("question")
        or ""
    )
    rows, inventory_status, inventory_provenance = _requirements(inv)
    records = _collect_records(inv)
    complete = bool(inv.get("execution_history_complete", False))
    ledger = _dict(inv.get("evidence_ledger"))
    evidence = [_dict(x) for x in _items(ledger.get("evidence"))]
    workspace = _dict(inv.get("source_workspace"))
    sources = [_dict(x) for x in _items(workspace.get("sources"))]
    result_rows = []
    for index, raw in enumerate(rows):
        req = dict(raw)
        rid = str(req.get("requirement_id") or f"requirement:{index + 1}")
        desc = str(req.get("description") or req.get("operation") or rid)
        kind = _infer_kind(req)
        origin = str(req.get("origin") or req.get("provenance") or "unknown")
        op = str(req.get("operation") or "")
        matches = [
            (key, rec)
            for key, rec in records
            if (op and _action(rec) == op)
            or (not op and kind == "search" and _action(rec).startswith("search_"))
        ]
        status: RequirementStatus = "unassessable"
        why = "No authoritative record could be aligned to this requirement."
        unavailable = []
        matched_ids = tuple(key for key, _ in matches)
        evid_ids = tuple(
            str(e.get("evidence_id")) for e in evidence if e.get("evidence_id")
        )
        source_ids = tuple(
            dict.fromkeys(
                [str(s.get("source_id")) for s in sources if s.get("source_id")]
                + [
                    str(_dict(r).get("source_id"))
                    for _, r in records
                    if _dict(r).get("source_id")
                ]
            )
        )
        docs = tuple(
            dict.fromkeys(
                str(_outputs(r).get("document_id") or _outputs(r).get("version_id"))
                for _, r in records
                if _outputs(r).get("document_id") or _outputs(r).get("version_id")
            )
        )
        document_provenance = []
        for _, record in records:
            output = _outputs(record)
            if (
                output.get("document_id")
                or output.get("output_type") == "extracted_document"
            ):
                document_provenance.append(
                    {
                        key: output.get(key)
                        for key in (
                            "document_id",
                            "source_id",
                            "version_id",
                            "detected_format",
                            "page_count",
                            "readable_text_available",
                        )
                        if output.get(key) is not None
                    }
                )
        for entry in evidence:
            passage = _dict(entry.get("passage"))
            if passage.get("page_number") is not None:
                document_provenance.append(
                    {
                        key: passage.get(key)
                        for key in (
                            "source_id",
                            "section_id",
                            "content_version_id",
                            "content_version_kind",
                            "source_location_url",
                            "page_number",
                        )
                        if passage.get(key) is not None
                    }
                )
        if kind == "unsupported_capability" or req.get("supported") is False:
            status, why = (
                "unsupported",
                str(
                    req.get("limitation")
                    or req.get("unsupported_reason")
                    or "Requested capability is recorded as unsupported."
                ),
            )
        elif kind == "evidence_registration":
            invalid_evidence = []
            for entry in evidence:
                try:
                    EvidenceRecord.model_validate(entry)
                except ValidationError:
                    invalid_evidence.append(str(entry.get("evidence_id", "unknown")))
            if invalid_evidence:
                status, why = (
                    "incorrect_execution",
                    "Evidence ledger integrity validation failed for: "
                    + ", ".join(invalid_evidence),
                )
            elif evidence:
                status, why = (
                    "satisfied",
                    f"{len(evidence)} registered evidence passage(s) are present; this does not establish scientific support.",
                )
            elif complete:
                status, why = (
                    "not_executed",
                    "The complete recorded ledger contains no registered evidence passages.",
                )
            else:
                unavailable.append("Complete evidence registration history")
        elif kind in {"document_reading", "document_acquisition"}:
            need_page = "pdf" in desc.lower() or "page" in desc.lower()
            required_source = req.get("source_id") or req.get("required_source_id")
            pages = [
                e
                for e in evidence
                if _dict(e.get("passage")).get("page_number") is not None
                and _dict(e.get("passage")).get(
                    "section_type", _dict(e.get("passage")).get("content_type")
                )
                == "document_text"
                and (
                    not required_source
                    or _dict(e.get("passage")).get("source_id") == required_source
                )
            ]
            intact_pages = []
            invalid_page_ids = []
            for entry in pages:
                try:
                    EvidenceRecord.model_validate(entry)
                    intact_pages.append(entry)
                except ValidationError:
                    invalid_page_ids.append(str(entry.get("evidence_id", "unknown")))
            docs_done = any(
                (
                    _outputs(r).get("output_type") == "extracted_document"
                    or _outputs(r).get("document_id")
                )
                and _status(r) == "completed"
                and (
                    not required_source
                    or _outputs(r).get("source_id") == required_source
                )
                for _, r in records
            )
            if kind == "document_reading":
                if invalid_page_ids:
                    status, why = (
                        "incorrect_execution",
                        "Page evidence failed integrity validation: "
                        + ", ".join(invalid_page_ids),
                    )
                elif intact_pages and (not need_page or intact_pages):
                    status, why = (
                        "satisfied",
                        f"{len(intact_pages)} actual page-located evidence passage(s) are registered; no complete-document claim is inferred.",
                    )
                elif evidence and need_page:
                    status, why = (
                        "not_executed",
                        "Registered evidence is not from the required PDF page acquisition level.",
                    )
                elif complete:
                    status, why = (
                        "not_executed",
                        "No registered page passage establishes that required document content was read.",
                    )
                else:
                    unavailable.append(
                        "Document reading records or page-located evidence"
                    )
            elif docs_done:
                status, why = (
                    "satisfied",
                    "A completed document acquisition record is present; this does not establish that the document was read.",
                )
            elif complete:
                status, why = (
                    "not_executed",
                    "No completed document acquisition record is present.",
                )
            else:
                unavailable.append("Document acquisition history")
        elif kind == "numerical_operation" or op.startswith("calculate_"):
            if not matches:
                proposed = any(
                    _action(_dict(a)) == op
                    for a in _items(inv.get("action_history"))
                    + _items(inv.get("followup_proposals"))
                )
                if proposed:
                    status, why = (
                        (
                            "not_executed",
                            "Operation was proposed but no dispatched execution record is present.",
                        )
                        if complete
                        else (
                            "unassessable",
                            "Operation was proposed; execution history is incomplete.",
                        )
                    )
                elif complete:
                    status, why = (
                        "not_executed",
                        "No matching operation execution is present in the complete history.",
                    )
                else:
                    unavailable.append("Complete execution history")
            else:
                done = [(k, r) for k, r in matches if _status(r) == "completed"]
                failed = [(k, r) for k, r in matches if _status(r) == "failed"]
                if not done and failed:
                    status, why = (
                        "execution_failed",
                        "A matching operation was dispatched and recorded as failed.",
                    )
                elif not done:
                    status, why = (
                        "unassessable",
                        "Matching records exist but do not establish completion or a declared failure.",
                    )
                else:
                    req_inputs = _dict(req.get("inputs"))
                    actual = _dict(done[-1][1].get("inputs"))
                    actual |= _dict(done[-1][1].get("arguments"))
                    actual |= _dict(_outputs(done[-1][1]).get("inputs"))
                    mismatch = [
                        key
                        for key, value in req_inputs.items()
                        if key in actual and actual[key] != value
                    ]
                    if mismatch:
                        status, why = (
                            "incorrect_execution",
                            "Recorded operation inputs differ from required inputs: "
                            + ", ".join(mismatch),
                        )
                    else:
                        deps = _items(
                            req.get("required_dependencies") or req.get("dependencies")
                        )
                        actual_deps = _items(
                            done[-1][1].get("dependency_result_ids")
                            or _outputs(done[-1][1]).get("dependency_result_ids")
                        )
                        if deps and not actual_deps:
                            status, why = (
                                "partially_satisfied",
                                "Operation completed, but dependency provenance is absent.",
                            )
                            unavailable.append("Dependency result identifiers")
                        elif deps and not set(map(str, deps)) <= set(
                            map(str, actual_deps)
                        ):
                            status, why = (
                                "incorrect_execution",
                                "Recorded dependency identifiers do not match the required dependency.",
                            )
                        else:
                            status, why = (
                                "satisfied",
                                "A completed matching operation is recorded with required inputs and available dependency provenance.",
                            )
        elif kind == "search":
            all_search_matches = [
                (k, r) for k, r in records if _action(r).startswith("search_")
            ]
            search_matches = all_search_matches
            requested_query = str(req.get("query") or "").lower()
            query_provenance_available = False
            if requested_query:
                tokens = {
                    token
                    for token in re.findall(r"[a-z0-9]+", requested_query)
                    if len(token) > 3
                }
                aligned = []
                for key, rec in search_matches:
                    inputs = _dict(rec.get("inputs"))
                    output = _outputs(rec)
                    observed = str(
                        inputs.get("query")
                        or rec.get("query")
                        or output.get("query")
                        or ""
                    ).lower()
                    query_provenance_available = query_provenance_available or bool(
                        observed
                    )
                    observed_tokens = set(re.findall(r"[a-z0-9]+", observed))
                    if tokens & observed_tokens:
                        aligned.append((key, rec))
                search_matches = aligned
            if search_matches and any(
                _status(r) == "completed" for _, r in search_matches
            ):
                status, why = (
                    "satisfied",
                    "Search operation completed; result metadata is not substantive evidence.",
                )
            elif complete and search_matches:
                status, why = (
                    "execution_failed",
                    "Search was attempted but no successful completion is recorded.",
                )
            elif requested_query and all_search_matches:
                if complete and query_provenance_available:
                    status, why = (
                        "not_executed",
                        "Recorded searches have different queries; no matching search was executed.",
                    )
                else:
                    status, why = (
                        "unassessable",
                        "A search was executed, but available query details cannot be aligned to this requirement.",
                    )
                    unavailable.append("Search query provenance")
            elif complete:
                status, why = "not_executed", "No search execution is recorded."
            else:
                unavailable.append("Complete search execution history")
        else:
            if matches and any(_status(r) == "completed" for _, r in matches):
                status, why = "satisfied", "A matching completed action is recorded."
            elif matches and any(_status(r) == "failed" for _, r in matches):
                status, why = (
                    "execution_failed",
                    "A matching action was recorded as failed.",
                )
            elif complete:
                status, why = (
                    "not_executed",
                    "No completed matching action is present in the complete history.",
                )
            else:
                unavailable.append("Complete execution history")
        if unavailable and status == "unassessable":
            why = "Required execution information is unavailable; absence is not treated as failure."
        result_rows.append(
            RequirementOutcome(
                requirement_id=rid,
                description=desc,
                requirement_type=kind,
                origin=origin,
                objective_id=req.get("objective_id"),
                status=status,
                matching_execution_records=matched_ids,
                evidence_ids=evid_ids if kind == "evidence_registration" else (),
                source_ids=source_ids
                if kind
                in {
                    "search",
                    "source_inspection",
                    "document_acquisition",
                    "document_reading",
                }
                else (),
                document_references=docs
                if kind in {"document_acquisition", "document_reading"}
                else (),
                document_provenance=tuple(document_provenance)
                if kind in {"document_acquisition", "document_reading"}
                else (),
                justification=why,
                unavailable_information=tuple(unavailable),
                limitations=(
                    "Procedural satisfaction does not establish scientific coverage or sufficiency.",
                ),
            )
        )
    candidate = (
        candidate_response
        if candidate_response is not None
        else root.get("grounded_response")
    )
    checks = _candidate_checks(_candidate_texts(candidate), records, inv)
    unresolved = tuple(
        row.requirement_id
        for row in result_rows
        if row.status
        in {
            "partially_satisfied",
            "not_executed",
            "execution_failed",
            "incorrect_execution",
            "unsupported",
            "unassessable",
        }
    )
    unsupported = tuple(
        row.requirement_id for row in result_rows if row.status == "unsupported"
    )
    incorrect = tuple(
        row.requirement_id for row in result_rows if row.status == "incorrect_execution"
    )
    limitations = list(_items(inv.get("limitations")))
    if inventory_status == "unknown":
        limitations.append(
            "Requirement inventory completeness is unknown; extracted requirements may omit user intent."
        )
    if not complete:
        limitations.append(
            "Execution history completeness is not established; missing records may be unassessable."
        )
    counts = {
        status: sum(row.status == status for row in result_rows)
        for status in (
            "satisfied",
            "partially_satisfied",
            "not_executed",
            "execution_failed",
            "incorrect_execution",
            "unsupported",
            "unassessable",
            "not_applicable",
        )
    }
    return ProceduralVerificationReport(
        original_question=question,
        requirement_inventory_status=inventory_status,
        requirement_inventory_provenance=inventory_provenance,
        requirements=tuple(result_rows),
        unresolved_requirements=unresolved,
        unsupported_requirements=unsupported,
        incorrect_execution_findings=incorrect,
        candidate_execution_claim_checks=tuple(checks),
        limitations=tuple(dict.fromkeys(map(str, limitations))),
        counts=counts,
    )
