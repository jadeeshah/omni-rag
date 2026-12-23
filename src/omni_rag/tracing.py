"""A small in-process tracer: one Trace per query, one Span per pipeline stage."""

import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from omni_rag.settings import Settings

log = logging.getLogger(__name__)


@dataclass
class Span:
    name: str
    start: float  # epoch seconds
    end: float | None = None
    duration_ms: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def set(self, **attrs: Any) -> None:
        self.attributes.update(attrs)

    def to_json(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "start": self.start,
            "end": self.end,
            "duration_ms": self.duration_ms,
            "attributes": self.attributes,
            "error": self.error,
        }


class Trace:
    def __init__(self, trace_id: str | None = None) -> None:
        self.trace_id = trace_id or uuid.uuid4().hex
        self.spans: list[Span] = []

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[Span]:
        span = Span(name=name, start=time.time(), attributes=dict(attrs))
        self.spans.append(span)
        t0 = time.perf_counter()
        try:
            yield span
        except BaseException as exc:
            span.error = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            span.duration_ms = round((time.perf_counter() - t0) * 1000, 3)
            span.end = span.start + span.duration_ms / 1000

    def stage_latencies(self) -> dict[str, float]:
        """Milliseconds per span name (summed when a name repeats)."""
        out: dict[str, float] = {}
        for s in self.spans:
            out[s.name] = round(out.get(s.name, 0.0) + (s.duration_ms or 0.0), 3)
        return out

    def to_json(self) -> dict[str, Any]:
        return {"trace_id": self.trace_id, "spans": [s.to_json() for s in self.spans]}


def export_to_langfuse(
    trace: Trace,
    settings: Settings,
    *,
    name: str = "query",
    input: Any = None,  # noqa: A002 - mirrors the Langfuse field name
    output: Any = None,
) -> bool:
    """Best-effort export. Returns False (never raises) when keys or the package are missing."""
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return False
    try:
        from langfuse import Langfuse

        client = Langfuse(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )
        lf_trace = client.trace(id=trace.trace_id, name=name, input=input, output=output)
        for s in trace.spans:
            lf_trace.span(
                name=s.name,
                start_time=datetime.fromtimestamp(s.start, UTC),
                end_time=datetime.fromtimestamp(s.end or s.start, UTC),
                metadata=s.attributes,
                level="ERROR" if s.error else "DEFAULT",
                status_message=s.error,
            )
        client.flush()
        return True
    except Exception:  # tracing must never break a query
        log.warning("Langfuse export failed for trace %s", trace.trace_id, exc_info=True)
        return False
