"""Cooperative wall-clock deadline shared by one ``/submit`` order.

The deadline is anchored when the request is accepted and is shared by the
full-retention baseline and every scheme tried afterwards.  The NumPy compute
loops call :meth:`Deadline.check` at operator boundaries.  A deadline is
therefore *cooperative*: if it expires while one operator is executing, that
operator is allowed to run to its natural end (Python cannot safely kill a
thread), and the very next boundary check raises :class:`DeadlineExpired`, so
the order stops before any further operator runs.

The HTTP layer uses this to answer exactly at the deadline even when the worker
thread is still inside an operator; results published by the worker afterwards
are classified as late and discarded by the response builder.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field


class DeadlineExpired(RuntimeError):
    """Raised at an operator boundary once the shared deadline has passed."""

    def __init__(self, stage: str, op_index: int | None,
                 elapsed_ms: float, deadline_ms: int):
        super().__init__(
            f"deadline of {deadline_ms} ms reached during {stage}"
            f" (op={op_index}, elapsed={elapsed_ms:.1f} ms)"
        )
        self.stage = stage
        self.op_index = op_index
        self.elapsed_ms = elapsed_ms
        self.deadline_ms = deadline_ms


@dataclass
class Deadline:
    """A single absolute cutoff in :func:`time.perf_counter` coordinates.

    ``last_stage`` / ``last_op`` record the most recent boundary reached by the
    worker thread; the response builder reads them to describe the operator
    that was in flight when the deadline packet was due.  Attribute writes are
    atomic under CPython's GIL; the hints are advisory only.
    """

    timeout_ms: int
    start: float
    deadline_at: float
    last_stage: str | None = field(default=None, compare=False)
    last_op: int | None = field(default=None, compare=False)

    @classmethod
    def create(cls, timeout_ms: int, start: float | None = None) -> Deadline:
        begin = time.perf_counter() if start is None else float(start)
        return cls(
            timeout_ms=int(timeout_ms),
            start=begin,
            deadline_at=begin + int(timeout_ms) / 1000.0,
        )

    def elapsed_ms(self, now: float | None = None) -> float:
        current = time.perf_counter() if now is None else now
        return (current - self.start) * 1000.0

    def remaining_ms(self, now: float | None = None) -> float:
        current = time.perf_counter() if now is None else now
        return max(0.0, (self.deadline_at - current) * 1000.0)

    def expired(self, now: float | None = None) -> bool:
        current = time.perf_counter() if now is None else now
        return current >= self.deadline_at

    def check(self, stage: str, op_index: int | None = None) -> None:
        """Record the boundary and raise :class:`DeadlineExpired` if due."""
        self.last_stage = stage
        self.last_op = op_index
        current = time.perf_counter()
        if current >= self.deadline_at:
            raise DeadlineExpired(
                stage, op_index, (current - self.start) * 1000.0, self.timeout_ms
            )
