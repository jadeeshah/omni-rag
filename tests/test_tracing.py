import pytest

from omni_rag.settings import Settings
from omni_rag.tracing import Trace, export_to_langfuse


def test_span_records_timing_and_attributes():
    trace = Trace()
    with trace.span("retrieve", top_k=5) as span:
        span.set(chunk_ids=["a"])
    (s,) = trace.spans
    assert s.name == "retrieve" and s.attributes == {"top_k": 5, "chunk_ids": ["a"]}
    assert s.duration_ms is not None and s.duration_ms >= 0
    assert s.end is not None and s.end >= s.start and s.error is None


def test_span_records_error_and_reraises():
    trace = Trace()
    with pytest.raises(ValueError, match="boom"):
        with trace.span("generate"):
            raise ValueError("boom")
    assert trace.spans[0].error == "ValueError: boom"
    assert trace.spans[0].duration_ms is not None


def test_stage_latencies_sums_repeated_names_and_json_shape():
    trace = Trace("abc")
    for name in ("a", "b", "a"):
        with trace.span(name):
            pass
    assert set(trace.stage_latencies()) == {"a", "b"}
    data = trace.to_json()
    assert data["trace_id"] == "abc"
    assert [s["name"] for s in data["spans"]] == ["a", "b", "a"]
    assert set(data["spans"][0]) == {"name", "start", "end", "duration_ms", "attributes", "error"}


def test_trace_ids_are_unique():
    assert Trace().trace_id != Trace().trace_id


def test_langfuse_export_is_noop_without_keys():
    assert export_to_langfuse(Trace(), Settings(_env_file=None)) is False


def test_langfuse_export_never_raises_when_package_missing_or_broken():
    settings = Settings(_env_file=None, langfuse_public_key="pk", langfuse_secret_key="sk")
    trace = Trace()
    with trace.span("x"):
        pass
    assert export_to_langfuse(trace, settings) is False  # langfuse is not installed here
