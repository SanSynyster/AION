"""Small shared admission guard for sequential evaluation experiments."""

from __future__ import annotations

import os
import queue
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar
from uuid import uuid4

import httpx
from pydantic import BaseModel, ConfigDict

T = TypeVar("T")
_execution_identity: ContextVar[str | None] = ContextVar(
    "aion_budget_execution_identity", default=None
)


class BudgetAttemptObservation(BaseModel):
    """Append-only admission or outcome observation for one guarded attempt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: int = 1
    record_type: str = "budget_attempt_observation"
    run_id: str
    event: str
    attempt_id: str
    category: str
    admission_order: int
    execution_identity: str | None = None
    observed_at_utc: datetime
    elapsed_seconds: float
    status: str
    response_status: int | None = None
    error_type: str | None = None


class BudgetAttemptJournal:
    """Small local JSONL journal for admissions and subsequently known outcomes."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def append(self, observation: BudgetAttemptObservation) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = observation.model_dump_json() + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())


class BudgetAdmissionRejected(ValueError):
    """A dispatch was rejected before it could reach an external boundary."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason
        self.dispatch_admitted = False


class BudgetCallerTimeout(TimeoutError):
    """Caller wait ended after dispatch; remote cancellation is not implied."""

    dispatch_admitted = True


@dataclass(frozen=True)
class BudgetSnapshot:
    model_attempts: int
    provider_request_attempts: int
    elapsed_seconds: float
    stop_reason: str | None


class SharedExperimentBudget:
    """Thread-safe count/deadline guard shared by all selected architectures.

    Counts are incremented atomically immediately before a call/request is
    dispatched. A timeout or downstream error therefore still consumes budget.
    """

    def __init__(
        self,
        *,
        max_model_attempts: int = 60,
        max_provider_request_attempts: int = 40,
        max_elapsed_seconds: float = 2700.0,
        max_model_caller_wait_seconds: float = 180.0,
        clock: Callable[[], float] = time.monotonic,
        admission_journal: BudgetAttemptJournal | str | Path | None = None,
        run_id: str | None = None,
    ) -> None:
        if min(max_model_attempts, max_provider_request_attempts) < 0:
            raise ValueError("attempt limits must be non-negative")
        if min(max_elapsed_seconds, max_model_caller_wait_seconds) <= 0:
            raise ValueError("time limits must be positive")
        self.max_model_attempts = max_model_attempts
        self.max_provider_request_attempts = max_provider_request_attempts
        self.max_elapsed_seconds = float(max_elapsed_seconds)
        self.max_model_caller_wait_seconds = float(max_model_caller_wait_seconds)
        self._clock = clock
        self._started = clock()
        self._model_attempts = 0
        self._provider_attempts = 0
        self._stop_reason: str | None = None
        self._attempt_order = 0
        self.run_id = run_id or f"budget-{uuid4().hex}"
        self.admission_journal = (
            admission_journal
            if isinstance(admission_journal, BudgetAttemptJournal)
            else BudgetAttemptJournal(admission_journal)
            if admission_journal is not None
            else None
        )
        self._lock = threading.Lock()

    @contextmanager
    def execution_scope(self, execution_identity: str) -> Iterator[None]:
        """Bind the current runner slot to admissions made inside its adapter."""
        token = _execution_identity.set(execution_identity)
        try:
            yield
        finally:
            _execution_identity.reset(token)

    def _observe(
        self,
        *,
        event: str,
        attempt_id: str,
        category: str,
        admission_order: int,
        status: str,
        response_status: int | None = None,
        error_type: str | None = None,
        execution_identity: str | None = None,
    ) -> None:
        if self.admission_journal is None:
            return
        self.admission_journal.append(
            BudgetAttemptObservation(
                run_id=self.run_id,
                event=event,
                attempt_id=attempt_id,
                category=category,
                admission_order=admission_order,
                execution_identity=execution_identity,
                observed_at_utc=datetime.now(UTC),
                elapsed_seconds=self.elapsed_seconds,
                status=status,
                response_status=response_status,
                error_type=error_type,
            )
        )

    def _admit(self, category: str) -> tuple[str, int]:
        with self._lock:
            if self._stop_reason is not None:
                raise BudgetAdmissionRejected(self._stop_reason)
            remaining = self.max_elapsed_seconds - (self._clock() - self._started)
            if remaining <= 0:
                self._stop_reason = "experiment_deadline_reached"
                raise BudgetAdmissionRejected(self._stop_reason)
            if category == "model_invocation":
                if self._model_attempts >= self.max_model_attempts:
                    self._stop_reason = "model_attempt_budget_exhausted"
                    raise BudgetAdmissionRejected(self._stop_reason)
                self._model_attempts += 1
            elif category == "provider_http_request":
                if self._provider_attempts >= self.max_provider_request_attempts:
                    self._stop_reason = "provider_request_budget_exhausted"
                    raise BudgetAdmissionRejected(self._stop_reason)
                self._provider_attempts += 1
            else:
                raise ValueError(f"unsupported budget category: {category}")
            self._attempt_order += 1
            attempt_id = uuid4().hex
            order = self._attempt_order
            execution_identity = _execution_identity.get()
            self._observe(
                event="admission",
                attempt_id=attempt_id,
                category=category,
                admission_order=order,
                status="admitted",
                execution_identity=execution_identity,
            )
            return attempt_id, order

    def _complete(
        self,
        attempt_id: str,
        order: int,
        category: str,
        status: str,
        *,
        response_status: int | None = None,
        error_type: str | None = None,
    ) -> None:
        try:
            self._observe(
                event="outcome",
                attempt_id=attempt_id,
                category=category,
                admission_order=order,
                status=status,
                response_status=response_status,
                error_type=error_type,
                execution_identity=_execution_identity.get(),
            )
        except OSError:
            with self._lock:
                if self._stop_reason is None:
                    self._stop_reason = "budget_outcome_observation_write_failed"

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, self._clock() - self._started)

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.max_elapsed_seconds - self.elapsed_seconds)

    @property
    def stop_reason(self) -> str | None:
        with self._lock:
            if self._stop_reason is not None:
                return self._stop_reason
            if self.remaining_seconds <= 0:
                self._stop_reason = "experiment_deadline_reached"
            elif self._model_attempts >= self.max_model_attempts:
                self._stop_reason = "model_attempt_budget_exhausted"
            elif self._provider_attempts >= self.max_provider_request_attempts:
                self._stop_reason = "provider_request_budget_exhausted"
            return self._stop_reason

    @property
    def should_stop_scheduling(self) -> bool:
        return self.stop_reason is not None

    def admit_model(self) -> float:
        self._admit("model_invocation")
        return min(self.max_model_caller_wait_seconds, self.remaining_seconds)

    def admit_provider_request(self) -> None:
        self._admit("provider_http_request")

    def mark_provider_outcome_uncertain(self) -> None:
        """Stop later dispatch after an admitted provider request loses its reply."""
        with self._lock:
            if self._stop_reason is None:
                self._stop_reason = "provider_request_outcome_uncertain"

    def invoke_model(self, call: Callable[[], T]) -> T:
        """Admit and bound total caller wait; a timed-out worker is not retried."""
        attempt_id, order = self._admit("model_invocation")
        wait_seconds = min(self.max_model_caller_wait_seconds, self.remaining_seconds)
        # Leave a small scheduling margin for outer wrappers (notably synthesis)
        # so this guard records uncertainty before their caller deadline expires.
        wait_seconds = max(0.001, wait_seconds - min(0.01, wait_seconds * 0.1))
        work: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=1)

        def run() -> None:
            try:
                work.put(("ok", call()))
            except Exception as exc:  # noqa: BLE001 - relay dependency boundary failure
                work.put(("error", exc))

        worker_context = copy_context()
        threading.Thread(
            target=worker_context.run,
            args=(run,),
            name="aion-budgeted-model",
            daemon=True,
        ).start()
        try:
            kind, value = work.get(timeout=wait_seconds)
        except queue.Empty as exc:
            with self._lock:
                self._stop_reason = "model_caller_wait_timed_out_uncertain"
            self._complete(
                attempt_id,
                order,
                "model_invocation",
                "uncertain",
                error_type=type(exc).__name__,
            )
            raise BudgetCallerTimeout(
                "model caller wait expired; server cancellation is unconfirmed"
            ) from exc
        except BaseException as exc:
            self._complete(
                attempt_id,
                order,
                "model_invocation",
                "uncertain" if isinstance(exc, KeyboardInterrupt) else "failed",
                error_type=type(exc).__name__,
            )
            raise
        if kind == "error":
            error = value
            self._complete(
                attempt_id,
                order,
                "model_invocation",
                "uncertain"
                if isinstance(error, (TimeoutError, ConnectionError))
                else "failed",
                error_type=type(error).__name__,
            )
            raise value  # type: ignore[misc]
        self._complete(attempt_id, order, "model_invocation", "completed")
        return value  # type: ignore[return-value]

    def snapshot(self) -> BudgetSnapshot:
        with self._lock:
            if self._stop_reason is None and self.remaining_seconds <= 0:
                self._stop_reason = "experiment_deadline_reached"
            return BudgetSnapshot(
                self._model_attempts,
                self._provider_attempts,
                self.elapsed_seconds,
                self._stop_reason,
            )


class BudgetedHTTPTransport(httpx.BaseTransport):
    """Admit every HTTP request at the transport boundary, with no retries."""

    def __init__(
        self,
        budget: SharedExperimentBudget,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.budget = budget
        self.transport = transport or httpx.HTTPTransport(retries=0)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        attempt_id, order = self.budget._admit("provider_http_request")
        try:
            response = self.transport.handle_request(request)
        except (
            httpx.TimeoutException,
            httpx.NetworkError,
            httpx.RemoteProtocolError,
        ) as exc:
            self.budget.mark_provider_outcome_uncertain()
            self.budget._complete(
                attempt_id,
                order,
                "provider_http_request",
                "uncertain",
                error_type=type(exc).__name__,
            )
            raise
        except Exception as exc:
            self.budget._complete(
                attempt_id,
                order,
                "provider_http_request",
                "failed",
                error_type=type(exc).__name__,
            )
            raise
        self.budget._complete(
            attempt_id,
            order,
            "provider_http_request",
            "completed",
            response_status=response.status_code,
        )
        return response

    def close(self) -> None:
        self.transport.close()


def make_budgeted_http_client(
    budget: SharedExperimentBudget, *, timeout: float = 15.0
) -> httpx.Client:
    """Create a zero-retry client whose every wire request consumes one slot."""
    return httpx.Client(
        transport=BudgetedHTTPTransport(budget),
        timeout=timeout,
        follow_redirects=True,
    )
