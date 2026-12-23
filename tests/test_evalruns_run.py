"""The eval runner: scoring, failures, resuming, and what it writes."""

import asyncio
import json
from datetime import timedelta
from uuid import UUID, uuid4

import asyncpg
import pytest
from arq import Retry
from evalruns_helpers import (
    CHECK,
    FACT_WORDS,
    FACTS,
    FAULT,
    LEAVE,
    Q_BOTH,
    Q_FAULT,
    Q_HARD,
    Q_LEAVE,
    RECEIPTS,
    BlindEmbedder,
    CountingJudge,
    CountingLLM,
    make_lab,
    rank_of,
    run_row,
)

from omni_rag.config_spec import PipelineSpec
from omni_rag.db import workspace_tx
from omni_rag.embedders._http import ProviderError
from omni_rag.evals import runner
from omni_rag.evals.compare import flipped_cases, label, paired_differences
from omni_rag.evals.runner import (
    ABORT_AFTER_FAILURES,
    EVAL_RUN_JOB_KIND,
    CorpusChanged,
    RunFailed,
    RunParams,
    case_values,
    cutoffs,
    percentile,
    public_error,
    run_eval,
    summarise,
)
from omni_rag.jobs import get_job, insert_job
from omni_rag.settings import get_settings
from omni_rag.storage import LocalStorage
from omni_rag.worker.evalrun import (
    EVAL_RUN_RUNNING_STALE_AFTER,
    EVAL_RUN_TIMEOUT_SECONDS,
    eval_run_task,
    sweep_eval_runs,
)
from omni_rag.worker.settings import WorkerSettings
from omni_rag.worker.sweeper import RUNNING_STALE_AFTER, sweep_stale_jobs, sweep_workspace


@pytest.fixture
def storage(tmp_path):
    return LocalStorage(tmp_path)


@pytest.fixture
async def lab(pool, workspace, storage):
    lab = await make_lab(pool, workspace, storage)
    yield lab
    await lab.client.aclose()


def expected_retrieval(ranks: list[int | None], ks: list[int]) -> dict[str, float]:
    """recall@k, hit@k and mrr worked out from the rank of each gold passage's chunk."""
    found = sorted(r for r in ranks if r is not None)
    out = {"mrr": 1 / found[0] if found else 0.0}
    for k in ks:
        within = [r for r in found if r <= k]
        out[f"recall@{k}"] = len(within) / len(ranks)
        out[f"hit@{k}"] = 1.0 if within else 0.0
    return out


async def test_run_scores_every_accepted_case_and_writes_a_summary(lab):
    config_id = await lab.config()
    set_id, cases = await lab.eval_set()
    # Where each gold passage's chunk comes in this config's retrieval, observed
    # through the query endpoint; the run must score exactly these ranks.
    texts = {q: await lab.ranks(config_id, q) for q in (Q_LEAVE, Q_FAULT, Q_HARD, Q_BOTH)}
    ranks = {
        "leave": [rank_of(texts[Q_LEAVE], LEAVE)],
        "fault": [rank_of(texts[Q_FAULT], FAULT)],
        "hard": [rank_of(texts[Q_HARD], FAULT)],
        "both": [rank_of(texts[Q_BOTH], CHECK), rank_of(texts[Q_BOTH], RECEIPTS)],
    }
    assert ranks["leave"] == [1] and ranks["fault"] == [1]
    assert ranks["hard"][0] is not None and ranks["hard"][0] > 1  # the hard case is hard
    query_logs = await lab.count("select count(*) from query_logs")
    production_usage = await lab.count(
        "select count(*) from usage_log where kind in ('generate', 'embed_query')"
    )

    started = await lab.start(config_id, set_id, ks=[1, 3, 5])
    judge = CountingJudge()
    assert await lab.work(eval_judge=judge) == ["succeeded"]
    run = await lab.get(started["id"])

    assert run["status"] == "succeeded" and run["summary_final"] is True
    assert run["retryable"] is False
    assert run["progress"] == {"done": 5, "failed": 0, "total": 5}
    results = await lab.results(run["id"])
    assert set(results) == set(cases.values())
    for name, case_ranks in ranks.items():
        got = results[cases[name]]["metrics"]
        for metric, value in expected_retrieval(case_ranks, [1, 3, 5]).items():
            assert got[metric] == pytest.approx(value), (name, metric, got)
            if metric != "mrr":  # no reranker: the pool is the context
                assert got[f"pool_{metric}"] == pytest.approx(value)

    leave = results[cases["leave"]]
    assert LEAVE in leave["answer"] and leave["refused"] is False
    assert leave["passed"] == {"faithfulness": True, "correctness": True}
    assert leave["judge"]["correctness"]["judged"] is True
    assert leave["metrics"]["correctness"] == 1.0 and leave["metrics"]["cited"] == 1.0
    assert leave["retrieved"][0]["rank"] == 1 and LEAVE in leave["retrieved"][0]["text"]
    assert leave["retrieved"][0]["filename"] == "handbook.md"
    assert leave["candidates"] == leave["retrieved"]
    assert leave["citations"][0]["chunk_id"] == leave["retrieved"][0]["chunk_id"]
    assert leave["metrics"]["wrongly_refused"] == 0.0
    # Answered from the routine-check chunk, so it misses the reference.
    assert results[cases["hard"]]["passed"]["correctness"] is False
    # No reference answer: correctness is not defined for the case.
    assert "correctness" not in results[cases["both"]]["metrics"]
    # The offline model answers from whatever it is given, so it does not refuse.
    none = results[cases["none"]]
    assert none["unanswerable"] is True and none["metrics"]["refusal_accuracy"] == 0.0
    assert "recall@5" not in none["metrics"] and "wrongly_refused" not in none["metrics"]

    summary = run["summary"]
    assert summary["partial"] is False
    assert summary["cases"] == {"total": 5, "completed": 5, "failed": 0, "refused": 0, "uncited": 0}
    metrics = summary["metrics"]
    recall = [expected_retrieval(r, [5])["recall@5"] for r in ranks.values()]
    assert metrics["recall@5"]["n"] == 4
    assert metrics["recall@5"]["mean"] == pytest.approx(sum(recall) / 4)
    assert metrics["recall@5"]["low"] <= metrics["recall@5"]["mean"] <= metrics["recall@5"]["high"]
    # Every metric says how many cases it has no value for, and why.
    assert metrics["recall@5"]["n_missing"] == 1
    assert metrics["recall@5"]["missing"] == {
        "answer_failed": 0, "judge_error": 0, "not_applicable": 1, "not_run": 0,
    }  # fmt: skip
    assert metrics["correctness"]["n"] == 3 and metrics["correctness"]["n_missing"] == 2
    assert metrics["faithfulness"]["n"] == 5 and metrics["faithfulness"]["n_missing"] == 0
    assert metrics["refusal_accuracy"]["n"] == 1 and metrics["refusal_accuracy"]["mean"] == 0.0
    assert metrics["refusal_accuracy"]["missing"]["not_applicable"] == 4
    assert metrics["failure_rate"]["mean"] == 0.0 and metrics["failure_rate"]["n"] == 5
    # Nothing failed, so the strict means equal the plain ones.
    assert metrics["faithfulness_strict"]["mean"] == metrics["faithfulness"]["mean"]
    assert metrics["correctness_strict"]["mean"] == metrics["correctness"]["mean"]
    assert metrics["correctness_strict"]["n"] == 3
    assert metrics["latency_ms"]["n"] == 5 and metrics["cost_usd"]["n"] == 5
    assert summary["judge_errors"] == {"faithfulness": 0, "correctness": 0}
    assert summary["latency_ms"]["p50"] <= summary["latency_ms"]["p95"]
    assert set(summary["cost_usd"]) == {"answers", "judge", "total", "per_query"}
    assert summary["params"]["ks"] == [1, 3, 5] and summary["params"]["match_threshold"] == 0.5
    assert summary["params"]["max_failed_share"] == 0.05
    assert summary["context_size"] == 5 and summary["ks"] == [1, 3, 5]
    assert summary["dropped_ks"] == [] and summary["pool_ks"] == [1, 3, 5]
    assert summary["eval_set"] == {"name": "main", "version": 1}
    assert summary["corpus"]["documents"] == 2 and len(summary["corpus"]["hash"]) == 16
    assert summary["corpus"] == run["corpus"]
    assert summary["corpus"]["chunk_count"] > 0 and summary["corpus"]["vector_store"] == "pgvector"

    # Eval questions leave no production trace, and their spend has its own kinds.
    assert await lab.count("select count(*) from query_logs") == query_logs
    assert (
        await lab.count("select count(*) from usage_log where kind in ('generate', 'embed_query')")
        == production_usage
    )
    assert await lab.count("select count(*) from usage_log where kind = 'eval_answer'") == 10
    # One usage row per judge call that reached the model: 5 faithfulness, 3 correctness.
    assert (judge.faithfulness_calls, judge.correctness_calls) == (5, 3)
    assert await lab.count("select count(*) from usage_log where kind = 'eval_judge'") == 8
    job = await get_job(lab.pool, lab.workspace.id, UUID(run["job_id"]))
    assert job["status"] == "succeeded" and job["attempts"] == 1


async def test_a_verdict_that_used_no_model_writes_no_usage_row(lab):
    # The offline judge is a rule, not a model: it reports no tokens and no cost.
    config_id = await lab.config()
    set_id, _cases = await lab.eval_set()
    run = await lab.run(config_id, set_id)
    assert run["summary"]["metrics"]["faithfulness"]["n"] == 5
    assert await lab.count("select count(*) from usage_log where kind = 'eval_judge'") == 0
    assert run["summary"]["cost_usd"]["judge"] == 0.0


async def test_a_k_larger_than_the_context_is_dropped_not_copied(lab):
    config_id = await lab.config()  # top_k 5, no reranker: the model gets 5 chunks
    set_id, cases = await lab.eval_set()
    started = await lab.start(config_id, set_id)  # default ks: 1, 3, 5, 10
    assert started["context_size"] == 5 and started["ks"] == [1, 3, 5]
    assert started["dropped_ks"] == [10]
    assert await lab.work() == ["succeeded"]
    run = await lab.get(started["id"])
    assert run["summary"]["ks"] == [1, 3, 5] and run["summary"]["dropped_ks"] == [10]
    assert run["summary"]["params"]["ks"] == [1, 3, 5, 10]  # what was asked for is kept
    measured = set(run["summary"]["metrics"])
    assert {"recall@5", "hit@5", "ndcg@5", "pool_recall@5"} <= measured
    assert not {m for m in measured if m.endswith("@10")}
    assert not {m for m in (await lab.results(run["id"]))[cases["leave"]]["metrics"] if "@10" in m}
    # Nothing at all fits: refused outright rather than run with no retrieval metric.
    r = await lab.client.post(
        "/eval-runs",
        json={"config_id": config_id, "eval_set_id": set_id, "judge": {"provider": "fake",
              "model": "fake"}, "ks": [10, 20]},
    )  # fmt: skip
    assert r.status_code == 422 and "no requested k fits" in r.json()["detail"]


async def test_a_reranker_config_is_scored_on_its_context_and_on_its_pool(lab):
    config_id = await lab.config(
        "reranked",
        retriever={"mode": "vector", "top_k": 5},
        reranker={"provider": "fake", "model": "fake", "top_n": 2},
    )
    set_id, cases = await lab.eval_set()
    started = await lab.start(config_id, set_id, ks=[1, 2, 5])
    assert started["context_size"] == 2 and started["ks"] == [1, 2]
    assert started["dropped_ks"] == [5] and started["pool_size"] == 5
    assert started["pool_ks"] == [1, 2, 5]
    assert await lab.work() == ["succeeded"]
    run = await lab.get(started["id"])
    metrics = run["summary"]["metrics"]
    assert "recall@2" in metrics and "recall@5" not in metrics
    assert {"pool_recall@1", "pool_recall@2", "pool_recall@5", "pool_hit@5"} <= set(metrics)
    hard = (await lab.results(run["id"]))[cases["hard"]]
    assert len(hard["retrieved"]) == 2 and len(hard["candidates"]) == 5
    assert {c["chunk_id"] for c in hard["retrieved"]} <= {c["chunk_id"] for c in hard["candidates"]}
    assert all(c["text"] for c in hard["candidates"])
    # The gold chunk was in the pool whatever the reranker then kept.
    assert hard["metrics"]["pool_recall@5"] == 1.0 and any(
        FAULT in c["text"] for c in hard["candidates"]
    )
    assert hard["metrics"]["recall@2"] == (
        1.0 if any(FAULT in c["text"] for c in hard["retrieved"]) else 0.0
    )


async def test_refusals_are_scored_without_asking_the_judge(lab):
    # Keyword search finds nothing for a question that shares no word with the
    # corpus, so the answer is a refusal and no model is called at all.
    config_id = await lab.config("keyword", retriever={"mode": "keyword", "top_k": 3})
    r = await lab.client.post("/eval-sets", json={"name": "refusals"})
    set_id = r.json()["id"]
    bodies = {
        "unanswerable": {"question": "Zebra xylophone quartz?", "unanswerable": True},
        "answerable": {
            "question": "Quokka wombat platypus?",
            "reference_answer": LEAVE,
            "gold_evidence": [{"document_id": lab.documents["handbook.md"], "passage": LEAVE}],
        },
    }
    cases = {}
    for name, body in bodies.items():
        r = await lab.client.post(f"/eval-sets/{set_id}/cases", json=body)
        assert r.status_code == 201, r.text
        cases[name] = r.json()["id"]
    await lab.client.post(f"/eval-sets/{set_id}/freeze")

    started = await lab.start(config_id, set_id)
    judge, llm = CountingJudge(), CountingLLM()
    assert await lab.work(eval_judge=judge, eval_llm=llm) == ["succeeded"]

    assert llm.calls == 0 and judge.faithfulness_calls == 0 and judge.correctness_calls == 0
    results = await lab.results(started["id"])
    unanswerable, answerable = results[cases["unanswerable"]], results[cases["answerable"]]
    assert unanswerable["refused"] and unanswerable["metrics"]["refusal_accuracy"] == 1.0
    assert "faithfulness" not in unanswerable["metrics"]
    assert answerable["refused"] and answerable["metrics"]["wrongly_refused"] == 1.0
    assert answerable["metrics"]["correctness"] == 0.0
    assert answerable["passed"] == {"correctness": False}
    assert answerable["judge"]["correctness"]["judged"] is False
    assert answerable["metrics"]["recall@3"] == 0.0
    summary = (await lab.get(started["id"]))["summary"]
    assert summary["cases"]["refused"] == 2 and summary["cases"]["uncited"] == 0
    # A refusal makes no claim: faithful in the strict count, wrong on correctness.
    assert summary["metrics"]["faithfulness_strict"]["mean"] == 1.0
    assert summary["metrics"]["correctness_strict"]["mean"] == 0.0
    assert summary["metrics"]["faithfulness"] if "faithfulness" in summary["metrics"] else True

    # The verdict on the refused answerable case was made by a rule, not the judge:
    # a hand label on it says nothing about the judge and is left out of agreement.
    path = f"/eval-runs/{started['id']}/results/{cases['answerable']}/labels/correctness"
    assert (await lab.client.put(path, json={"passed": False})).status_code == 200
    agreement = (await lab.client.get(f"/eval-runs/{started['id']}/judge-agreement")).json()
    assert agreement["correctness"]["n"] == 0 and agreement["correctness"]["agreement"] is None
    assert agreement["correctness"]["excluded_not_judged"] == 1
    assert agreement["correctness"]["labels_without_verdict"] == 0


async def test_failed_cases_are_retried_then_counted_and_never_leak_upstream_detail(lab):
    config_id = await lab.config()
    set_id, cases = await lab.eval_set()
    started = await lab.start(config_id, set_id, concurrency=1, max_failed_share=0.5)
    llm = CountingLLM(fail_on="wifi password")  # the unanswerable case cannot be answered
    judge = CountingJudge(fail_on="ZX-4471", error_on="annual leave")

    status, deliveries = await lab.work_until_done(eval_llm=llm, eval_judge=judge)

    # The first attempt scored four cases, so it did not use up a try; the three
    # that followed got nowhere and did. The failed case was tried each time.
    assert (status, deliveries) == ("succeeded", 4)
    assert llm.calls == 4 + 4
    run = await lab.get(started["id"])
    assert run["status"] == "succeeded" and run["error"] is None
    assert run["progress"] == {"done": 4, "failed": 1, "total": 5}
    summary = run["summary"]
    assert summary["cases"]["completed"] == 4 and summary["cases"]["failed"] == 1
    # One judge call raised, one came back without a verdict, on every attempt.
    assert summary["judge_errors"] == {"faithfulness": 0, "correctness": 2}
    metrics = summary["metrics"]
    assert metrics["correctness"]["n"] == 1
    assert metrics["correctness"]["missing"] == {
        "answer_failed": 0, "judge_error": 2, "not_applicable": 2, "not_run": 0,
    }  # fmt: skip
    assert metrics["faithfulness"]["n"] == 4
    assert metrics["faithfulness"]["missing"]["answer_failed"] == 1
    assert metrics["failure_rate"]["mean"] == pytest.approx(0.2)
    assert (
        metrics["latency_ms"]["n"] == 4 and metrics["latency_ms"]["missing"]["answer_failed"] == 1
    )
    # Strict: the failed answer and the two failed judge calls count as zero.
    assert metrics["correctness_strict"]["n"] == 3
    assert metrics["correctness_strict"]["mean"] == pytest.approx(
        metrics["correctness"]["mean"] / 3
    )
    assert metrics["faithfulness_strict"]["n"] == 5
    assert metrics["faithfulness_strict"]["mean"] == pytest.approx(
        metrics["faithfulness"]["mean"] * 4 / 5
    )

    results = await lab.results(started["id"])
    failed = results[cases["none"]]
    assert failed["answer"] is None
    assert failed["error"] == "ProviderError: the model provider returned an error"
    fault = results[cases["fault"]]
    assert fault["answer"]
    assert fault["judge"]["correctness"]["error"] == (
        "ProviderError: the model provider returned an error"
    )
    assert "correctness" not in fault["metrics"] and fault["passed"] == {"faithfulness": True}
    leave = results[cases["leave"]]
    assert leave["judge"]["correctness"]["error"] == "reply was not a verdict"
    assert "correctness" not in leave["metrics"]
    # Nothing a provider said is stored or returned anywhere.
    everything = json.dumps([run, results])
    job = await get_job(lab.pool, lab.workspace.id, UUID(started["job_id"]))
    for leak in ("upstream said no", "api.example.test"):
        assert leak not in everything and leak not in (job["error"] or "")
    only_failed = await lab.client.get(
        f"/eval-runs/{started['id']}/results", params={"only": "failed"}
    )
    assert [r["case_id"] for r in only_failed.json()["results"]] == [cases["none"]]
    assert only_failed.json()["total"] == 1
    # Answers: 4 cases x (embedding + generation), and the failed case's embedding
    # once per attempt. Judge spend is kept for every call that reached the model.
    assert await lab.count("select count(*) from usage_log where kind = 'eval_answer'") == 8 + 4
    judge_rows = await lab.count("select count(*) from usage_log where kind = 'eval_judge'")
    assert judge_rows == judge.faithfulness_calls + judge.correctness_calls - 4  # 4 raised
    assert leave["judge_cost_usd"] == pytest.approx(0.002 + 4 * 0.001)


async def test_retrieval_is_still_scored_when_generation_fails(lab):
    config_id = await lab.config()
    set_id, cases = await lab.eval_set()
    started = await lab.start(config_id, set_id, concurrency=1, max_failed_share=1.0)
    # Words only the question has: the model fails on this case after retrieval.
    status, _ = await lab.work_until_done(eval_llm=CountingLLM(fail_on="How many days"))
    assert status == "succeeded"
    leave = (await lab.results(started["id"]))[cases["leave"]]
    assert leave["error"] and leave["answer"] is None
    # Retrieval had finished before the model failed: its scores and chunks are kept.
    assert leave["metrics"]["recall@1"] == 1.0 and leave["metrics"]["pool_hit@5"] == 1.0
    assert LEAVE in leave["retrieved"][0]["text"] and len(leave["candidates"]) == 5
    assert "faithfulness" not in leave["metrics"] and "cited" not in leave["metrics"]
    metrics = (await lab.get(started["id"]))["summary"]["metrics"]
    assert metrics["recall@1"]["n"] == 4 and metrics["recall@1"]["missing"]["answer_failed"] == 0


async def test_a_run_where_too_many_cases_fail_ends_failed_and_can_be_retried(lab):
    config_id = await lab.config()
    set_id, cases = await lab.eval_set()
    started = await lab.start(config_id, set_id, concurrency=1)  # at most 5% may fail
    # The first case is answered, the other four are not: no early abort applies.
    broken = CountingLLM(fail_on=("ZX-4471", "Every morning", "travel receipts", "wifi password"))

    status, deliveries = await lab.work_until_done(eval_llm=broken)

    assert (status, deliveries) == ("failed", 4)
    run = await lab.get(started["id"])
    assert run["status"] == "failed" and run["retryable"] is True
    assert run["error"].startswith("RunFailed: 4 of 5 cases could not be answered (80%)")
    assert "/retry" in run["error"] and run["finished_at"] is not None
    # The summary is kept, and says it cannot be read as the whole set.
    assert run["summary_final"] is True and run["summary"]["partial"] is True
    assert run["summary"]["cases"]["failed"] == 4
    assert run["summary"]["metrics"]["failure_rate"]["mean"] == pytest.approx(0.8)
    assert run["summary"]["metrics"]["correctness"]["n"] == 1
    job = await get_job(lab.pool, lab.workspace.id, UUID(started["job_id"]))
    assert job["status"] == "failed" and job["attempts"] == 3
    # A failed run cannot be compared with anything.
    other = await lab.run(config_id, set_id)
    r = await lab.client.get("/eval-runs/compare", params={"ids": f"{other['id']},{run['id']}"})
    assert r.status_code == 422 and "finished" in r.json()["detail"]
    assert (await lab.client.post(f"/eval-runs/{other['id']}/retry")).status_code == 409

    # Retried with a provider that works: only the four failed cases are answered again.
    r = await lab.client.post(f"/eval-runs/{started['id']}/retry")
    assert r.status_code == 202, r.text
    assert r.json()["restarted_from_scratch"] is False and r.json()["job_id"] != started["job_id"]
    queued = await lab.get(started["id"])
    assert queued["status"] == "queued" and queued["error"] is None
    assert queued["summary_final"] is False and queued["retryable"] is False
    assert (await lab.client.post(f"/eval-runs/{started['id']}/retry")).status_code == 409
    healthy = CountingLLM()
    assert await lab.work(eval_llm=healthy) == ["succeeded"]
    assert healthy.calls == 4
    run = await lab.get(started["id"])
    assert run["status"] == "succeeded" and run["summary"]["partial"] is False
    assert run["progress"] == {"done": 5, "failed": 0, "total": 5}
    assert run["summary"]["metrics"]["failure_rate"]["mean"] == 0.0
    assert (await lab.results(run["id"]))[cases["fault"]]["error"] is None
    assert (await lab.client.post(f"/eval-runs/{uuid4()}/retry")).status_code == 404


async def test_a_cancelled_run_resumes_without_paying_twice(lab):
    config_id = await lab.config()
    set_id, _cases = await lab.eval_set()
    started = await lab.start(config_id, set_id, concurrency=1)
    job_args = lab.queue.take("eval_run_task")[0]
    ctx = {"pool": lab.pool, "storage": lab.storage}

    first = CountingLLM(cancel_at=3)  # the worker is stopped during the third case
    judge = CountingJudge()
    with pytest.raises(asyncio.CancelledError):
        await eval_run_task(ctx | {"eval_llm": first, "eval_judge": judge}, *job_args)

    job = await get_job(lab.pool, lab.workspace.id, UUID(started["job_id"]))
    # It scored two cases before it was cut off, so it has not used up a try.
    assert job["status"] == "queued" and job["attempts"] == 0 and "cancelled" in job["error"]
    run = await lab.get(started["id"])
    assert run["status"] == "queued" and run["progress"]["done"] == 2
    assert run["summary_final"] is False and run["summary"]["cases"]["completed"] == 2
    assert run["summary"]["partial"] is True
    assert run["summary"]["metrics"]["faithfulness"]["missing"]["not_run"] == 3
    # Two cases answered (embedding + generation each); the third paid its embedding.
    assert await lab.count("select count(*) from usage_log where kind = 'eval_answer'") == 5
    # Cases 1 and 2 have a reference answer: two judge calls each.
    assert (judge.faithfulness_calls, judge.correctness_calls) == (2, 2)
    assert await lab.count("select count(*) from usage_log where kind = 'eval_judge'") == 4

    second = CountingLLM()
    assert await eval_run_task(ctx | {"eval_llm": second, "eval_judge": judge}, *job_args) == (
        "succeeded"
    )

    assert second.calls == 3  # only the three cases the first attempt did not finish
    run = await lab.get(started["id"])
    assert run["status"] == "succeeded" and run["progress"] == {"done": 5, "failed": 0, "total": 5}
    assert run["summary"]["cases"]["completed"] == 5
    # Exactly what a run in one go costs: 5 x 2 answer rows (plus the one embedding
    # of the cut-off attempt), 5 faithfulness and 3 correctness judge calls.
    assert await lab.count("select count(*) from usage_log where kind = 'eval_answer'") == 11
    assert (judge.faithfulness_calls, judge.correctness_calls) == (5, 3)
    assert await lab.count("select count(*) from usage_log where kind = 'eval_judge'") == 8
    assert (
        await lab.count("select count(*) from eval_results where run_id = $1", UUID(started["id"]))
        == 5
    )
    # A third delivery finds nothing to do, and a finished run is not recomputed.
    assert await eval_run_task(ctx | {"eval_llm": second}, *job_args) == "skipped"
    again = CountingLLM()
    summary = await run_eval(lab.pool, lab.workspace.id, UUID(started["id"]), llm=again)
    assert again.calls == 0 and summary == run["summary"]
    assert await lab.count("select count(*) from usage_log where kind = 'eval_answer'") == 11


async def test_an_attempt_that_got_nowhere_uses_up_a_try(lab):
    config_id = await lab.config()
    set_id, _cases = await lab.eval_set()
    started = await lab.start(config_id, set_id, concurrency=1)
    job_args = lab.queue.take("eval_run_task")[0]
    with pytest.raises(asyncio.CancelledError):  # cut off before the first case was scored
        await eval_run_task({"pool": lab.pool, "eval_llm": CountingLLM(cancel_at=1)}, *job_args)
    job = await get_job(lab.pool, lab.workspace.id, UUID(started["job_id"]))
    assert job["status"] == "queued" and job["attempts"] == 1


def test_eval_runs_have_their_own_timeout_and_the_sweeper_respects_it():
    task = next(f for f in WorkerSettings.functions if f.name == "eval_run_task")
    assert task.timeout_s == EVAL_RUN_TIMEOUT_SECONDS == 7200
    assert WorkerSettings.job_timeout < EVAL_RUN_TIMEOUT_SECONDS
    # A run still inside its own timeout must not be taken for dead.
    assert EVAL_RUN_RUNNING_STALE_AFTER > timedelta(seconds=EVAL_RUN_TIMEOUT_SECONDS)
    assert EVAL_RUN_RUNNING_STALE_AFTER > RUNNING_STALE_AFTER


async def test_the_sweeper_leaves_a_long_running_eval_run_alone(lab):
    config_id = await lab.config()
    set_id, _cases = await lab.eval_set()
    started = await lab.start(config_id, set_id)
    lab.queue.take("eval_run_task")
    job_id = UUID(started["job_id"])
    async with workspace_tx(lab.pool, lab.workspace.id) as conn:
        # Running for an hour: far past the ingest timeout, well inside its own.
        await conn.execute(
            "update jobs set status = 'running', attempts = 1,"
            " started_at = now() - interval '1 hour' where id = $1",
            job_id,
        )
    assert await sweep_workspace(lab.pool, lab.queue, lab.workspace.id) == {
        "requeued": 0,
        "failed": 0,
    }
    assert (await get_job(lab.pool, lab.workspace.id, job_id))["status"] == "running"


async def test_a_case_that_failed_is_tried_again_on_resume(lab):
    config_id = await lab.config()
    set_id, cases = await lab.eval_set()
    started = await lab.start(config_id, set_id, concurrency=1)
    job_args = lab.queue.take("eval_run_task")[0]
    ctx = {"pool": lab.pool, "storage": lab.storage}
    # First attempt: the first case fails, the second is scored, then it is cut off.
    flaky = CountingLLM(fail_on="How many days", cancel_at=3)  # words only the question has
    with pytest.raises(asyncio.CancelledError):
        await eval_run_task(ctx | {"eval_llm": flaky}, *job_args)
    assert (await lab.results(started["id"]))[cases["leave"]]["error"]

    healthy = CountingLLM()
    assert await eval_run_task(ctx | {"eval_llm": healthy}, *job_args) == "succeeded"
    assert healthy.calls == 4  # the failed case again, plus the three never reached
    results = await lab.results(started["id"])
    assert results[cases["leave"]]["error"] is None and LEAVE in results[cases["leave"]]["answer"]
    run = await lab.get(started["id"])
    assert run["progress"] == {"done": 5, "failed": 0, "total": 5}


async def test_run_stops_early_when_nothing_can_be_answered(lab):
    config_id = await lab.config()
    set_id, _cases = await lab.eval_set()
    started = await lab.start(config_id, set_id, concurrency=1)
    job_args = lab.queue.take("eval_run_task")[0]
    dead = CountingLLM(fail_on="")  # every call fails

    with pytest.raises(Retry):
        await eval_run_task({"pool": lab.pool, "eval_llm": dead, "storage": None}, *job_args)

    assert dead.calls == ABORT_AFTER_FAILURES == 5
    row = await run_row(lab.pool, lab.workspace.id, started["id"])
    assert row["status"] == "queued" and "could not be answered" in row["error"]
    job = await get_job(lab.pool, lab.workspace.id, UUID(started["job_id"]))
    assert job["status"] == "queued" and job["attempts"] == 1
    # Two more attempts and the run is failed for good, with the reason kept.
    for expected in (Retry, None):
        if expected is Retry:
            with pytest.raises(Retry):
                await eval_run_task({"pool": lab.pool, "eval_llm": dead}, *job_args)
        else:
            assert await eval_run_task({"pool": lab.pool, "eval_llm": dead}, *job_args) == "failed"
    row = await run_row(lab.pool, lab.workspace.id, started["id"])
    assert row["status"] == "failed" and row["finished_at"] is not None
    assert row["error"].startswith("RunAborted: the first 5 cases could not be answered")
    assert "ProviderError: the model provider returned an error" in row["error"]
    assert "upstream said no" not in row["error"] and "example.test" not in row["error"]


async def test_scores_lost_to_a_judge_outage_are_recovered_without_answering_again(lab):
    config_id = await lab.config()
    set_id, cases = await lab.eval_set()
    started = await lab.start(config_id, set_id, concurrency=1)
    job_args = lab.queue.take("eval_run_task")[0]

    class DeadJudge(CountingJudge):
        async def faithfulness(self, question, answer, sources):
            self.faithfulness_calls += 1
            raise RuntimeError("judge is down at https://judge.example.test")

        async def correctness(self, question, answer, reference_answer):
            self.correctness_calls += 1
            raise RuntimeError("judge is down at https://judge.example.test")

    dead, llm = DeadJudge(), CountingLLM()
    with pytest.raises(Retry):
        await eval_run_task({"pool": lab.pool, "eval_llm": llm, "eval_judge": dead}, *job_args)
    assert llm.calls == 3  # stopped once five judge calls in a row had failed
    row = await run_row(lab.pool, lab.workspace.id, started["id"])
    assert row["status"] == "queued" and "the judge failed on its first" in row["error"]
    assert "example.test" not in row["error"]
    # The three answers are stored, unjudged: nothing has a score yet.
    before = await lab.results(started["id"])
    assert sum(1 for r in before.values() if r["answer"]) == 3
    assert all("faithfulness" not in r["metrics"] for r in before.values())
    assert before[cases["leave"]]["judge"]["faithfulness"]["error"].startswith("RuntimeError")
    answers = {c: r["answer"] for c, r in before.items()}
    answer_rows = await lab.count("select count(*) from usage_log where kind = 'eval_answer'")
    assert answer_rows == 6

    # The judge is back. The stored answers are judged; only the two cases that
    # were never reached are answered.
    judge, second = CountingJudge(), CountingLLM()
    assert (
        await eval_run_task({"pool": lab.pool, "eval_llm": second, "eval_judge": judge}, *job_args)
        == "succeeded"
    )
    assert second.calls == 2
    assert (judge.faithfulness_calls, judge.correctness_calls) == (5, 3)
    assert await lab.count("select count(*) from usage_log where kind = 'eval_answer'") == 10
    run = await lab.get(started["id"])
    assert run["status"] == "succeeded"
    assert run["summary"]["judge_errors"] == {"faithfulness": 0, "correctness": 0}
    assert run["summary"]["metrics"]["correctness"]["n"] == 3
    assert run["summary"]["metrics"]["faithfulness"]["n"] == 5
    after = await lab.results(started["id"])
    for case_id, text in answers.items():
        assert after[case_id]["answer"] == text  # judged as stored, not produced again
    leave = after[cases["leave"]]
    assert leave["passed"] == {"faithfulness": True, "correctness": True}
    assert "error" not in leave["judge"]["faithfulness"]
    assert leave["judge_cost_usd"] == pytest.approx(0.003)


async def test_a_judge_the_server_cannot_use_fails_the_run_for_good(lab, monkeypatch):
    config_id = await lab.config()
    set_id, _cases = await lab.eval_set()
    started = await lab.start(config_id, set_id)
    job_args = lab.queue.take("eval_run_task")[0]
    # Switched off between the request and the worker picking the job up.
    monkeypatch.setattr(get_settings(), "enable_fake_providers", False)

    assert await eval_run_task({"pool": lab.pool}, *job_args) == "failed"

    monkeypatch.undo()
    job = await get_job(lab.pool, lab.workspace.id, UUID(started["job_id"]))
    assert job["status"] == "failed" and job["attempts"] == 1
    run = await lab.get(started["id"])
    assert run["status"] == "failed" and "ProviderNotConfigured" in run["error"]
    assert await lab.count("select count(*) from eval_results") == 0


async def test_a_corpus_that_changes_under_a_run_stops_it(lab, monkeypatch):
    monkeypatch.setattr(runner, "CORPUS_CHECK_EVERY", 1)
    config_id = await lab.config()
    set_id, _cases = await lab.eval_set()
    started = await lab.start(config_id, set_id, concurrency=1)
    fingerprint_before = None

    async def upload_during_second_case(call: int) -> None:
        nonlocal fingerprint_before
        if call == 2:
            fingerprint_before = (await lab.get(started["id"]))["corpus"]
            r = await lab.client.post(
                "/documents",
                files={"file": ("late.md", b"# Late\n\nA later note.\n", "text/markdown")},
            )
            assert r.status_code == 201

    llm = CountingLLM(before_call=upload_during_second_case)
    assert await lab.work(eval_llm=llm) == ["failed"]  # not retried: a retry cannot help

    assert llm.calls == 2  # stopped at the next check, not at the end of the set
    run = await lab.get(started["id"])
    assert run["status"] == "failed" and run["retryable"] is True
    assert run["error"].startswith("CorpusChanged: corpus changed during the run")
    assert "'pending'" in run["error"] and "/retry" in run["error"]
    assert run["corpus"] == fingerprint_before and fingerprint_before["documents"] == 2
    # What it scored is kept for inspection, marked as not the whole story.
    assert run["progress"]["done"] == 2 and run["summary"]["partial"] is True
    job = await get_job(lab.pool, lab.workspace.id, UUID(started["job_id"]))
    assert job["status"] == "failed" and job["attempts"] == 1
    assert job["error"].startswith("CorpusChanged")

    # No retry while the index does not cover the corpus.
    r = await lab.client.post(f"/eval-runs/{started['id']}/retry")
    assert r.status_code == 409 and "'pending'" in r.json()["detail"]
    # Once it is rebuilt the run starts over: nothing measured on the old corpus is mixed in.
    assert await lab.config() == config_id
    r = await lab.client.post(f"/eval-runs/{started['id']}/retry")
    assert r.status_code == 202 and r.json()["restarted_from_scratch"] is True
    assert await lab.count("select count(*) from eval_results") == 0
    fresh = CountingLLM()
    assert await lab.work(eval_llm=fresh) == ["succeeded"]
    assert fresh.calls == 5
    run = await lab.get(started["id"])
    assert run["status"] == "succeeded" and run["corpus"]["documents"] == 3
    assert run["corpus"]["hash"] != fingerprint_before["hash"]
    assert run["summary"]["corpus"] == run["corpus"] and run["summary"]["partial"] is False


async def test_a_change_noticed_only_at_the_end_still_fails_the_run(lab):
    # With the periodic check out of reach (5 cases, checked every 20), the check
    # before the summary is what stands between a mixed run and a "succeeded".
    config_id = await lab.config()
    set_id, _cases = await lab.eval_set()
    started = await lab.start(config_id, set_id, concurrency=1)

    async def delete_a_document(call: int) -> None:
        if call == 4:
            r = await lab.client.delete(f"/documents/{lab.documents['handbook.md']}")
            assert r.status_code in (200, 204), r.text

    llm = CountingLLM(before_call=delete_a_document)
    assert await lab.work(eval_llm=llm) == ["failed"]
    run = await lab.get(started["id"])
    assert run["status"] == "failed" and "corpus changed during the run" in run["error"]
    assert run["summary"]["partial"] is True
    with pytest.raises(CorpusChanged):
        await run_eval(lab.pool, lab.workspace.id, UUID(started["id"]), llm=CountingLLM())


async def test_one_run_has_at_most_one_active_job(lab):
    config_id = await lab.config()
    set_id, _cases = await lab.eval_set()
    started = await lab.start(config_id, set_id)
    with pytest.raises(asyncpg.UniqueViolationError):
        async with workspace_tx(lab.pool, lab.workspace.id) as conn:
            await insert_job(conn, lab.workspace.id, EVAL_RUN_JOB_KIND, {"run_id": started["id"]})
    # A job for another run is unaffected, and so is a second one once the first is done.
    assert await lab.work() == ["succeeded"]
    async with workspace_tx(lab.pool, lab.workspace.id) as conn:
        await insert_job(conn, lab.workspace.id, EVAL_RUN_JOB_KIND, {"run_id": started["id"]})


async def test_a_label_cannot_point_at_another_workspaces_result(lab, make_workspace):
    config_id = await lab.config()
    set_id, cases = await lab.eval_set()
    run = await lab.run(config_id, set_id)
    other = await make_workspace()
    insert = (
        "insert into judge_labels (workspace_id, run_id, case_id, metric, passed)"
        " values ($1, $2, $3, 'faithfulness', true)"
    )
    # As the other workspace, with its own workspace id on the row: row-level
    # security allows the row itself, the key to the result must not.
    with pytest.raises(asyncpg.ForeignKeyViolationError):
        async with workspace_tx(lab.pool, other.id) as conn:
            await conn.execute(insert, other.id, UUID(run["id"]), UUID(cases["leave"]))
    # Claiming the owner's workspace id is refused by row-level security.
    with pytest.raises(asyncpg.InsufficientPrivilegeError):
        async with workspace_tx(lab.pool, other.id) as conn:
            await conn.execute(insert, lab.workspace.id, UUID(run["id"]), UUID(cases["leave"]))
    assert await lab.count("select count(*) from judge_labels") == 0
    async with workspace_tx(lab.pool, lab.workspace.id) as conn:  # the owner still can
        await conn.execute(insert, lab.workspace.id, UUID(run["id"]), UUID(cases["leave"]))


async def test_sweeper_recovers_eval_run_jobs(lab, admin_conn):
    config_id = await lab.config()
    set_id, _cases = await lab.eval_set()
    started = await lab.start(config_id, set_id)
    lab.queue.take("eval_run_task")  # the queue loses the job
    job_id, run_id = UUID(started["job_id"]), started["id"]
    listed = await admin_conn.fetch("select workspaces_with_active_jobs() as w")
    assert lab.workspace.id in {r["w"] for r in listed}

    # Fresh: left alone. Stale: back on the queue under a new queue id.
    fresh = await sweep_eval_runs(
        lab.pool, lab.queue, lab.workspace.id, running_stale_after=timedelta(hours=1)
    )
    assert fresh == {"requeued": 0, "failed": 0} and not lab.queue.jobs
    swept = await sweep_workspace(
        lab.pool,
        lab.queue,
        lab.workspace.id,
        queued_stale_after=timedelta(days=1),
        generation_queued_stale_after=timedelta(days=1),
    )
    assert swept == {"requeued": 0, "failed": 0}
    async with workspace_tx(lab.pool, lab.workspace.id) as conn:
        await conn.execute(
            "update jobs set created_at = now() - interval '1 hour' where id = $1", job_id
        )
    assert (await sweep_stale_jobs(lab.pool, lab.queue))["requeued"] >= 1
    assert lab.queue.jobs == [("eval_run_task", (str(job_id), str(lab.workspace.id)))]

    # A worker that died mid-run: one failed attempt, re-queued at once, and resumable.
    lab.queue.take("eval_run_task")
    async with workspace_tx(lab.pool, lab.workspace.id) as conn:
        await conn.execute(
            "update jobs set status = 'running', attempts = 1,"
            " started_at = now() - interval '3 hours' where id = $1",
            job_id,
        )
        await conn.execute("update eval_runs set status = 'running' where id = $1", UUID(run_id))
    swept = await sweep_workspace(lab.pool, lab.queue, lab.workspace.id)
    assert swept == {"requeued": 1, "failed": 0}
    row = await run_row(lab.pool, lab.workspace.id, run_id)
    assert row["status"] == "queued" and "stopped responding" in row["error"]
    assert await lab.work() == ["succeeded"]
    assert (await run_row(lab.pool, lab.workspace.id, run_id))["status"] == "succeeded"


async def test_a_job_no_worker_ever_takes_ends_failed_and_so_does_its_run(lab):
    config_id = await lab.config()
    set_id, _cases = await lab.eval_set()
    started = await lab.start(config_id, set_id)
    lab.queue.take("eval_run_task")
    for _ in range(3):
        swept = await sweep_eval_runs(
            lab.pool,
            lab.queue,
            lab.workspace.id,
            queued_stale_after=timedelta(0),
            running_stale_after=timedelta(hours=1),
        )
        assert swept == {"requeued": 1, "failed": 0}
    swept = await sweep_eval_runs(
        lab.pool,
        lab.queue,
        lab.workspace.id,
        queued_stale_after=timedelta(0),
        running_stale_after=timedelta(hours=1),
    )
    assert swept == {"requeued": 0, "failed": 1}
    row = await run_row(lab.pool, lab.workspace.id, started["id"])
    assert row["status"] == "failed" and "never picked up" in row["error"]


async def test_failing_on_the_hard_cases_does_not_make_a_config_look_better(lab):
    """Twelve cases a working config answers perfectly. A second run of the same
    config cannot answer six of them. Its plain correctness is a perfect 1.0 over
    the six it did answer; nothing about the comparison may call that a tie."""
    config_id, set_id, cases = await lab.plant()
    good = await lab.run(config_id, set_id)
    assert good["summary"]["metrics"]["correctness"]["mean"] == 1.0
    assert good["summary"]["metrics"]["recall@1"]["mean"] == 1.0

    started = await lab.start(config_id, set_id, concurrency=1, max_failed_share=1.0)
    hard = FACT_WORDS[6:]  # cases 7 to 12: the first six are answered before any fails
    status, _ = await lab.work_until_done(eval_llm=CountingLLM(fail_on=hard))
    assert status == "succeeded"
    flaky = await lab.get(started["id"])

    metrics = flaky["summary"]["metrics"]
    assert metrics["correctness"]["mean"] == 1.0 and metrics["correctness"]["n"] == 6
    assert metrics["correctness"]["n_missing"] == 6
    assert metrics["correctness"]["missing"]["answer_failed"] == 6
    assert metrics["failure_rate"]["mean"] == 0.5 and metrics["failure_rate"]["n"] == 12
    assert metrics["correctness_strict"]["mean"] == 0.5 and metrics["correctness_strict"]["n"] == 12
    assert metrics["faithfulness_strict"]["mean"] == 0.5
    assert flaky["summary"]["cases"]["failed"] == 6

    r = await lab.client.get("/eval-runs/compare", params={"ids": f"{good['id']},{flaky['id']}"})
    assert r.status_code == 200, r.text
    [difference] = r.json()["differences"]
    found = difference["metrics"]
    for plain in ("correctness", "faithfulness", "latency_ms", "cost_usd"):
        entry = found[plain]
        assert entry["label"] == "not_comparable", plain
        assert entry["pairs"] == {
            "used": 6,
            "dropped": 6,
            "baseline_only": 6,
            "other_only": 0,
            "reasons": {"baseline": {}, "other": {"answer_failed": 6}},
        }
        assert "6 cases" in entry["reason"]
    # The numbers that cannot be gamed by failing say what happened. Known values:
    # six of twelve differences are -1 (or +1), the rest 0.
    for strict, sign, verdict in (
        ("correctness_strict", -1, "worse"),
        ("faithfulness_strict", -1, "worse"),
        ("failure_rate", 1, "worse"),
    ):
        entry = found[strict]
        assert entry["mean_diff"] == pytest.approx(sign * 0.5) and entry["n"] == 12
        assert entry["pairs"]["dropped"] == 0
        assert (entry["high"] < 0) if sign < 0 else (entry["low"] > 0)
        assert entry["label"] == verdict, strict
    # Retrieval finished before the model failed, so it is still paired on all twelve.
    assert found["recall@1"]["pairs"]["used"] == 12 and found["recall@1"]["mean_diff"] == 0
    assert found["recall@1"]["label"] == "no measurable change"

    # And the diff shows each lost case, although the failed side has no verdict.
    diff = (
        await lab.client.get("/eval-runs/diff", params={"a": good["id"], "b": flaky["id"]})
    ).json()
    assert diff["regressed"] == 6 and diff["improved"] == 0
    assert {c["case_id"] for c in diff["cases"]} == {cases[n] for n in range(7, 13)}
    first = next(c for c in diff["cases"] if c["case_id"] == cases[7])
    assert first["flipped"]["correctness"] == {"a": True, "b": None}
    assert first["flipped"]["answered"] == {"a": True, "b": False}
    assert first["a"]["answer"] and first["b"]["answer"] is None and first["b"]["error"]
    back = (
        await lab.client.get("/eval-runs/diff", params={"a": flaky["id"], "b": good["id"]})
    ).json()
    assert back["improved"] == 6 and back["regressed"] == 0


async def test_compare_labels_a_real_difference_and_diff_lists_the_cases(lab):
    """Same config, same corpus, twelve cases. One run embeds the question; the
    other embeds every question to the same vector, so it retrieves one fixed
    chunk whatever is asked. Known result: recall@1 is 1.0 against at most 1/12."""
    config_id, set_id, cases = await lab.plant()
    sighted = await lab.run(config_id, set_id)
    started = await lab.start(config_id, set_id)
    assert started["ks"] == [1] and started["dropped_ks"] == [3, 5, 10]
    assert await lab.work(eval_embedder=BlindEmbedder()) == ["succeeded"]
    blind = await lab.get(started["id"])

    assert sighted["summary"]["metrics"]["recall@1"]["mean"] == 1.0
    hits = round(blind["summary"]["metrics"]["recall@1"]["mean"] * 12)
    assert hits in (0, 1)  # the one fixed chunk is the gold chunk of at most one case

    r = await lab.client.get("/eval-runs/compare", params={"ids": f"{sighted['id']},{blind['id']}"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["baseline"] == sighted["id"] and body["eval_set"]["version"] == 1
    assert [run["id"] for run in body["runs"]] == [sighted["id"], blind["id"]]
    [difference] = body["differences"]
    assert difference["run_id"] == blind["id"] and difference["warnings"] == []
    assert difference["skipped_metrics"] == []
    for metric in ("recall@1", "hit@1", "mrr", "correctness"):
        entry = difference["metrics"][metric]
        assert entry["n"] == 12 and entry["pairs"]["dropped"] == 0
        assert entry["mean_diff"] == pytest.approx(-(12 - hits) / 12), metric
        # Eleven or twelve of twelve paired differences are -1: no resample of
        # them has a mean of zero or more.
        assert entry["high"] < 0 and entry["low"] >= -1.0
        assert entry["label"] == "worse"
    assert not {m for m in difference["metrics"] if "@" in m and not m.endswith("@1")}
    # Both answer from one chunk and quote it, so every answer is supported.
    assert difference["metrics"]["faithfulness"]["mean_diff"] == 0
    assert difference["metrics"]["faithfulness"]["label"] == "no measurable change"
    assert difference["metrics"]["failure_rate"]["label"] == "no measurable change"

    r = await lab.client.get("/eval-runs/diff", params={"a": sighted["id"], "b": blind["id"]})
    assert r.status_code == 200, r.text
    diff = r.json()
    assert diff["metrics"] == ["faithfulness", "correctness", "hit@1"]  # the largest k measured
    assert diff["regressed"] == 12 - hits and diff["improved"] == 0 and diff["warnings"] == []
    flipped = {c["case_id"]: c for c in diff["cases"]}
    assert len(flipped) == 12 - hits
    case = next(c for n, c in ((n, flipped.get(cases[n])) for n in range(1, 13)) if c)
    assert case["flipped"]["hit@1"] == {"a": True, "b": False}
    assert case["flipped"]["correctness"] == {"a": True, "b": False}
    assert case["question"].startswith("Bay ") and case["reference_answer"] in FACTS
    assert case["reference_answer"] in case["a"]["retrieved"][0]["text"]
    assert case["reference_answer"] not in case["b"]["retrieved"][0]["text"]
    assert case["a"]["answer"] and case["b"]["answer"]
    one = await lab.client.get(
        "/eval-runs/diff", params={"a": sighted["id"], "b": blind["id"], "metric": "faithfulness"}
    )
    assert one.json()["cases"] == [] and one.json()["metrics"] == ["faithfulness"]


# --- pure pieces -------------------------------------------------------------


def test_run_params_bounds():
    judge = {"provider": "fake", "model": "fake"}
    assert RunParams(judge=judge, ks=[5, 1]).ks == [1, 5]
    assert RunParams(judge=judge).max_failed_share == 0.05
    assert RunParams(judge=judge, max_failed_share=0).max_failed_share == 0
    for bad in ({"ks": []}, {"ks": [0]}, {"ks": [101]}, {"ks": [3, 3]}, {"ks": list(range(1, 8))},
                {"match_threshold": 0}, {"match_threshold": 1.1}, {"concurrency": 0},
                {"concurrency": 17}, {"max_failed_share": -0.1}, {"max_failed_share": 1.01},
                {"unknown": 1}):  # fmt: skip
        with pytest.raises(ValueError):
            RunParams(judge=judge, **bad)
    with pytest.raises(ValueError):
        RunParams(judge={"provider": "nobody", "model": "x"})


def test_cutoffs_follow_what_the_model_is_given():
    fake = {"embedder": {"provider": "fake", "model": "fake"},
            "generator": {"provider": "fake", "model": "fake"}}  # fmt: skip
    plain = PipelineSpec(**fake, retriever={"mode": "vector", "top_k": 5})
    cut = cutoffs(plain, [1, 3, 5, 10])
    assert (cut.context_size, cut.ks, cut.dropped_ks) == (5, [1, 3, 5], [10])
    assert (cut.pool_size, cut.pool_ks) == (5, [1, 3, 5])
    reranked = PipelineSpec(
        **fake,
        retriever={"mode": "vector", "top_k": 20},
        reranker={"provider": "fake", "model": "fake", "top_n": 3},
    )
    cut = cutoffs(reranked, [1, 3, 5, 10, 50])
    assert (cut.context_size, cut.ks, cut.dropped_ks) == (3, [1, 3], [5, 10, 50])
    assert (cut.pool_size, cut.pool_ks) == (20, [1, 3, 5, 10])
    assert cutoffs(plain, [10]).ks == []


def test_public_errors_carry_a_class_and_our_own_words_only():
    leaky = ProviderError("POST https://api.example.test/v1 -> 500 {'secret': 'sk-123'}")
    assert public_error(leaky) == "ProviderError: the model provider returned an error"
    assert public_error(ValueError("/srv/app/secret.py line 3")) == (
        "ValueError: unexpected error (details are in the server log)"
    )
    assert (
        public_error(TimeoutError("read timeout on 10.0.0.7")) == "TimeoutError: a call timed out"
    )
    assert public_error(asyncio.CancelledError()).startswith("cancelled")
    # Errors this code words itself are kept whole.
    assert public_error(RunFailed("4 of 5 cases could not be answered")) == (
        "RunFailed: 4 of 5 cases could not be answered"
    )
    assert public_error(CorpusChanged("corpus changed during the run")).startswith("CorpusChanged")


def test_percentile_is_nearest_rank():
    values = [float(v) for v in range(1, 21)]
    assert percentile(values, 50) == 10.0 and percentile(values, 95) == 19.0
    assert percentile([7.0], 95) == 7.0 and percentile([], 50) is None


_ANSWERABLE = {"has_evidence": True, "has_reference": True, "unanswerable": False}


def _row(case_id, metrics=None, *, error=None, latency=100, cost="0.01", refused=False, cited=True,
         judge=None, case=_ANSWERABLE, passed=None):  # fmt: skip
    return {
        "case_id": case_id,
        "error": error,
        "scores_json": json.dumps(
            {"metrics": metrics or {}, "passed": passed or {}, "judge": judge or {}, "case": case}
        ),
        "latency_ms": None if error else latency,
        "cost_usd": None if error else cost,
        "judge_cost_usd": "0.002",
        "refused": None if error else refused,
        "has_valid_citation": None if error else cited,
    }


def test_summarise_counts_what_every_metric_is_missing_and_why():
    rows = [
        _row(1, {"recall@5": 1.0, "correctness": 1.0, "faithfulness": 1.0}, latency=100),
        _row(2, {"recall@5": 0.0, "correctness": 0.0}, latency=300, refused=True),
        _row(
            3,
            {"correctness": 0.0},
            latency=200,
            cited=False,
            judge={"faithfulness": {"error": "x"}},
            case={"has_evidence": False, "has_reference": True, "unanswerable": False},
        ),  # fmt: skip
        _row(4, error="ProviderError: the model provider returned an error"),
    ]
    summary = summarise(rows, total=6)
    assert summary["partial"] is True  # two cases have not been run
    assert summary["cases"] == {"total": 6, "completed": 3, "failed": 1, "refused": 1, "uncited": 1}
    metrics = summary["metrics"]
    assert metrics["recall@5"]["mean"] == 0.5 and metrics["recall@5"]["n"] == 2
    assert metrics["recall@5"]["missing"] == {
        "answer_failed": 1, "judge_error": 0, "not_applicable": 1, "not_run": 2,
    }  # fmt: skip
    assert metrics["recall@5"]["n_missing"] == 4
    assert (
        metrics["correctness"]["n"] == 3 and metrics["correctness"]["missing"]["answer_failed"] == 1
    )
    # Faithfulness: one score, one refusal (nothing to judge), one judge error, one failed answer.
    assert metrics["faithfulness"]["n"] == 1
    assert metrics["faithfulness"]["missing"] == {
        "answer_failed": 1, "judge_error": 1, "not_applicable": 1, "not_run": 2,
    }  # fmt: skip
    # Strict: 1 (scored), 1 (a refusal makes no claim), 0 (judge error), 0 (failed answer).
    assert (
        metrics["faithfulness_strict"]["mean"] == 0.5 and metrics["faithfulness_strict"]["n"] == 4
    )
    assert metrics["correctness_strict"]["mean"] == 0.25 and metrics["correctness_strict"]["n"] == 4
    assert metrics["failure_rate"]["mean"] == 0.25 and metrics["failure_rate"]["n"] == 4
    assert metrics["failure_rate"]["missing"]["not_run"] == 2
    assert metrics["latency_ms"]["mean"] == 200.0 and metrics["latency_ms"]["n"] == 3
    assert summary["latency_ms"] == {"p50": 200.0, "p95": 300.0}
    assert summary["judge_errors"] == {"faithfulness": 1, "correctness": 0}
    assert summary["cost_usd"] == {"answers": 0.03, "judge": 0.008, "total": 0.038,
                                   "per_query": 0.01}  # fmt: skip
    empty = summarise([], total=0)
    assert empty["metrics"] == {} and empty["cost_usd"]["per_query"] is None
    assert empty["partial"] is False


def test_strict_values_exist_for_every_stored_case():
    failed = case_values(_row(1, error="ProviderError: no"))
    assert failed == {"failure_rate": 1.0, "faithfulness_strict": 0.0, "correctness_strict": 0.0}
    # Retrieval that finished before the failure keeps its scores.
    assert case_values(_row(1, {"recall@1": 1.0}, error="ProviderError: no"))["recall@1"] == 1.0
    unanswerable = {"has_evidence": False, "has_reference": False, "unanswerable": True}
    refused = case_values(_row(2, {"refusal_accuracy": 1.0}, refused=True, case=unanswerable))
    assert refused["faithfulness_strict"] == 1.0 and "correctness_strict" not in refused
    unjudged = case_values(_row(3, judge={"correctness": {"error": "x"}}))
    assert unjudged["correctness_strict"] == 0.0 and "correctness" not in unjudged
    assert unjudged["failure_rate"] == 0.0 and unjudged["latency_ms"] == 100.0


def test_labels_know_which_direction_is_better():
    assert label("recall@5", 0.2, True) == "better" and label("recall@5", -0.2, True) == "worse"
    assert label("latency_ms", -40.0, True) == "better" and label("cost_usd", 0.01, True) == "worse"
    assert label("wrongly_refused", -0.3, True) == "better"
    assert (
        label("failure_rate", 0.3, True) == "worse"
        and label("failure_rate", -0.3, True) == "better"
    )
    assert label("recall@5", 0.2, False) == "no measurable change"


def test_paired_differences_count_dropped_pairs_and_refuse_to_label_them():
    cases = [uuid4() for _ in range(12)]
    baseline = {c: {"recall@5": 0.0, "latency_ms": 100.0, "faithfulness": 1.0, "ndcg@10": 1.0}
                for c in cases}  # fmt: skip
    other = {c: {"recall@5": 1.0, "latency_ms": 180.0, "faithfulness": 1.0} for c in cases}
    found = paired_differences(baseline, other)
    diff = found["metrics"]
    assert diff["recall@5"]["n"] == 12 and diff["recall@5"]["mean_diff"] == 1.0
    assert diff["recall@5"]["label"] == "better" and diff["recall@5"]["pairs"]["dropped"] == 0
    assert diff["latency_ms"]["mean_diff"] == 80.0 and diff["latency_ms"]["label"] == "worse"
    assert diff["faithfulness"]["label"] == "no measurable change"
    # A metric only one run measured is listed, not silently left out.
    assert found["skipped_metrics"] == [{"metric": "ndcg@10", "missing_in": "other"}]
    assert "ndcg@10" not in diff

    # Two cases have no latency in the other run (their answers failed there).
    del other[cases[0]]["latency_ms"], other[cases[1]]["latency_ms"]
    rows = {cases[0]: _row(cases[0], error="ProviderError: no"),
            cases[1]: _row(cases[1], error="ProviderError: no")}  # fmt: skip
    latency = paired_differences(baseline, other, other_rows=rows)["metrics"]["latency_ms"]
    assert latency["label"] == "not_comparable" and latency["mean_diff"] == 80.0
    assert latency["pairs"] == {
        "used": 10,
        "dropped": 2,
        "baseline_only": 2,
        "other_only": 0,
        "reasons": {"baseline": {}, "other": {"answer_failed": 2}},
    }
    # A reason given from outside (the runs used different judges, say) wins.
    told = paired_differences(
        baseline, other, unlabelled={"faithfulness": "the runs differ in judge"}
    )
    assert told["metrics"]["faithfulness"]["label"] == "not_comparable"
    assert told["metrics"]["faithfulness"]["reason"] == "the runs differ in judge"
    assert told["metrics"]["recall@5"]["label"] == "better"

    # Mixed differences whose interval straddles zero are not called either way.
    noisy = {c: {"recall@5": float(i % 2)} for i, c in enumerate(cases)}
    flat = {c: {"recall@5": 0.5} for c in cases}
    assert paired_differences(flat, noisy)["metrics"]["recall@5"]["label"] == "no measurable change"
    one = paired_differences({cases[0]: {"mrr": 0.0}}, {cases[0]: {"mrr": 1.0}})["metrics"]["mrr"]
    assert one["n"] == 1 and one["label"] == "too few cases to compare"


def test_a_pass_that_became_a_failed_answer_is_a_flip():
    ok = {"faithfulness": True, "correctness": True}
    a = [_row(1, {"hit@5": 1.0}, passed=ok), _row(2, passed={"faithfulness": False}), _row(3)]
    b = [
        _row(1, {"hit@5": 1.0}, error="ProviderError: no"),  # retrieval done, answer failed
        _row(2, error="ProviderError: no"),
        _row(3, passed=ok),
    ]
    flips = dict(flipped_cases(a, b, ["faithfulness", "correctness", "hit@5"]))
    assert flips[1] == {
        "faithfulness": {"a": True, "b": None},
        "correctness": {"a": True, "b": None},
        "answered": {"a": True, "b": False},
    }  # hit@5 did not flip: both retrieved the evidence
    assert flips[2] == {"answered": {"a": True, "b": False}}  # it was failing already
    assert 3 not in flips
    back = dict(flipped_cases(b, a, ["faithfulness"]))
    assert back[1]["faithfulness"] == {"a": None, "b": True}
