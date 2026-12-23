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
    FAULT,
    LEAVE,
    Q_BOTH,
    Q_FAULT,
    Q_HARD,
    Q_LEAVE,
    RECEIPTS,
    CountingJudge,
    CountingLLM,
    make_lab,
    rank_of,
    run_row,
)

from omni_rag.db import workspace_tx
from omni_rag.evals.compare import label, paired_differences
from omni_rag.evals.runner import (
    ABORT_AFTER_FAILURES,
    EVAL_RUN_JOB_KIND,
    RunParams,
    percentile,
    run_eval,
    summarise,
)
from omni_rag.jobs import get_job, insert_job
from omni_rag.settings import get_settings
from omni_rag.storage import LocalStorage
from omni_rag.worker.evalrun import eval_run_task, sweep_eval_runs
from omni_rag.worker.sweeper import sweep_stale_jobs, sweep_workspace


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

    run = await lab.run(config_id, set_id, ks=[1, 3, 5])

    assert run["status"] == "succeeded" and run["summary_final"] is True
    assert run["progress"] == {"done": 5, "failed": 0, "total": 5}
    results = await lab.results(run["id"])
    assert set(results) == set(cases.values())
    for name, case_ranks in ranks.items():
        got = results[cases[name]]["metrics"]
        for metric, value in expected_retrieval(case_ranks, [1, 3, 5]).items():
            assert got[metric] == pytest.approx(value), (name, metric, got)

    leave = results[cases["leave"]]
    assert LEAVE in leave["answer"] and leave["refused"] is False
    assert leave["passed"] == {"faithfulness": True, "correctness": True}
    assert leave["metrics"]["correctness"] == 1.0 and leave["metrics"]["cited"] == 1.0
    assert leave["retrieved"][0]["rank"] == 1 and LEAVE in leave["retrieved"][0]["text"]
    assert leave["retrieved"][0]["filename"] == "handbook.md"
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
    assert summary["cases"] == {"total": 5, "completed": 5, "failed": 0, "refused": 0, "uncited": 0}
    metrics = summary["metrics"]
    recall = [expected_retrieval(r, [5])["recall@5"] for r in ranks.values()]
    assert metrics["recall@5"]["n"] == 4
    assert metrics["recall@5"]["mean"] == pytest.approx(sum(recall) / 4)
    assert metrics["recall@5"]["low"] <= metrics["recall@5"]["mean"] <= metrics["recall@5"]["high"]
    assert metrics["correctness"]["n"] == 3 and metrics["faithfulness"]["n"] == 5
    assert metrics["refusal_accuracy"] == {"mean": 0.0, "low": 0.0, "high": 0.0, "n": 1}
    assert metrics["latency_ms"]["n"] == 5 and metrics["cost_usd"]["n"] == 5
    assert summary["judge_errors"] == {"faithfulness": 0, "correctness": 0}
    assert summary["latency_ms"]["p50"] <= summary["latency_ms"]["p95"]
    assert set(summary["cost_usd"]) == {"answers", "judge", "total", "per_query"}
    assert summary["params"]["ks"] == [1, 3, 5] and summary["params"]["match_threshold"] == 0.5
    assert summary["eval_set"] == {"name": "main", "version": 1}

    # Eval questions leave no production trace, and their spend has its own kinds.
    assert await lab.count("select count(*) from query_logs") == query_logs
    assert (
        await lab.count("select count(*) from usage_log where kind in ('generate', 'embed_query')")
        == production_usage
    )
    assert await lab.count("select count(*) from usage_log where kind = 'eval_answer'") >= 5
    assert await lab.count("select count(*) from usage_log where kind = 'eval_judge'") == 8
    job = await get_job(lab.pool, lab.workspace.id, UUID(run["job_id"]))
    assert job["status"] == "succeeded" and job["attempts"] == 1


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
    assert answerable["metrics"]["recall@5"] == 0.0
    summary = (await lab.client.get(f"/eval-runs/{started['id']}")).json()["summary"]
    assert summary["cases"]["refused"] == 2 and summary["cases"]["uncited"] == 0


async def test_a_failed_answer_and_a_failed_judge_do_not_stop_the_run(lab):
    config_id = await lab.config()
    set_id, cases = await lab.eval_set()
    started = await lab.start(config_id, set_id, concurrency=1)
    llm = CountingLLM(fail_on="wifi password")  # the unanswerable case cannot be answered
    judge = CountingJudge(fail_on="ZX-4471", error_on="annual leave")

    assert await lab.work(eval_llm=llm, eval_judge=judge) == ["succeeded"]

    run = (await lab.client.get(f"/eval-runs/{started['id']}")).json()
    assert run["status"] == "succeeded"
    assert run["progress"] == {"done": 4, "failed": 1, "total": 5}
    summary = run["summary"]
    assert summary["cases"]["completed"] == 4 and summary["cases"]["failed"] == 1
    # One judge call raised, one came back without a verdict.
    assert summary["judge_errors"] == {"faithfulness": 0, "correctness": 2}
    assert summary["metrics"]["correctness"]["n"] == 1
    assert summary["metrics"]["faithfulness"]["n"] == 4

    results = await lab.results(started["id"])
    failed = results[cases["none"]]
    assert failed["answer"] is None and "ProviderError" in failed["error"]
    assert failed["metrics"] == {} and failed["retrieved"] == []
    fault = results[cases["fault"]]
    assert fault["answer"] and "judge upstream said no" in fault["judge"]["correctness"]["error"]
    assert "correctness" not in fault["metrics"] and fault["passed"] == {"faithfulness": True}
    leave = results[cases["leave"]]
    assert leave["judge"]["correctness"]["error"] == "reply was not a verdict"
    assert "correctness" not in leave["metrics"]
    # The judge that answered without a verdict was still paid, and that is kept.
    assert leave["judge_cost_usd"] == pytest.approx(0.003)
    only_failed = await lab.client.get(
        f"/eval-runs/{started['id']}/results", params={"only": "failed"}
    )
    assert [r["case_id"] for r in only_failed.json()["results"]] == [cases["none"]]
    assert only_failed.json()["total"] == 1
    # The embedding for the failed case was paid before the model refused it.
    assert await lab.count("select count(*) from usage_log where kind = 'eval_answer'") == 9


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
    assert job["status"] == "queued" and job["attempts"] == 1 and "cancelled" in job["error"]
    run = (await lab.client.get(f"/eval-runs/{started['id']}")).json()
    assert run["status"] == "queued" and run["progress"]["done"] == 2
    assert run["summary_final"] is False and run["summary"]["cases"]["completed"] == 2
    judged_before = judge.faithfulness_calls + judge.correctness_calls

    second = CountingLLM()
    assert await eval_run_task(ctx | {"eval_llm": second, "eval_judge": judge}, *job_args) == (
        "succeeded"
    )

    assert second.calls == 3  # only the three cases the first attempt did not finish
    run = (await lab.client.get(f"/eval-runs/{started['id']}")).json()
    assert run["status"] == "succeeded" and run["progress"] == {"done": 5, "failed": 0, "total": 5}
    assert run["summary"]["cases"]["completed"] == 5
    # Faithfulness for 3 more cases; correctness only where there is a reference.
    assert judge.faithfulness_calls + judge.correctness_calls - judged_before <= 6
    assert (
        await lab.count("select count(*) from eval_results where run_id = $1", UUID(started["id"]))
        == 5
    )
    # A third delivery finds nothing to do, and a finished run is not recomputed.
    assert await eval_run_task(ctx | {"eval_llm": second}, *job_args) == "skipped"
    again = CountingLLM()
    summary = await run_eval(lab.pool, lab.workspace.id, UUID(started["id"]), llm=again)
    assert again.calls == 0 and summary == run["summary"]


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
    run = (await lab.client.get(f"/eval-runs/{started['id']}")).json()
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
    assert "upstream said no" in row["error"]


async def test_run_stops_early_when_the_judge_never_works(lab):
    config_id = await lab.config()
    set_id, _cases = await lab.eval_set()
    started = await lab.start(config_id, set_id, concurrency=1)
    job_args = lab.queue.take("eval_run_task")[0]

    class DeadJudge(CountingJudge):
        async def faithfulness(self, question, answer, sources):
            self.faithfulness_calls += 1
            raise RuntimeError("judge is down")

        async def correctness(self, question, answer, reference_answer):
            self.correctness_calls += 1
            raise RuntimeError("judge is down")

    judge, llm = DeadJudge(), CountingLLM()
    with pytest.raises(Retry):
        await eval_run_task({"pool": lab.pool, "eval_llm": llm, "eval_judge": judge}, *job_args)
    assert llm.calls == 3  # stopped once five judge calls in a row had failed
    row = await run_row(lab.pool, lab.workspace.id, started["id"])
    assert row["status"] == "queued" and "the judge failed" in row["error"]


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
    run = (await lab.client.get(f"/eval-runs/{started['id']}")).json()
    assert run["status"] == "failed" and "ProviderNotConfigured" in run["error"]
    assert await lab.count("select count(*) from eval_results") == 0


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
    swept = await sweep_eval_runs(
        lab.pool, lab.queue, lab.workspace.id, running_stale_after=timedelta(minutes=17)
    )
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


# --- pure pieces -------------------------------------------------------------


def test_run_params_bounds():
    judge = {"provider": "fake", "model": "fake"}
    assert RunParams(judge=judge, ks=[5, 1]).ks == [1, 5]
    for bad in ({"ks": []}, {"ks": [0]}, {"ks": [101]}, {"ks": [3, 3]}, {"ks": list(range(1, 8))},
                {"match_threshold": 0}, {"match_threshold": 1.1}, {"concurrency": 0},
                {"concurrency": 17}, {"unknown": 1}):  # fmt: skip
        with pytest.raises(ValueError):
            RunParams(judge=judge, **bad)
    with pytest.raises(ValueError):
        RunParams(judge={"provider": "nobody", "model": "x"})


def test_percentile_is_nearest_rank():
    values = [float(v) for v in range(1, 21)]
    assert percentile(values, 50) == 10.0 and percentile(values, 95) == 19.0
    assert percentile([7.0], 95) == 7.0 and percentile([], 50) is None


def _row(case_id, metrics=None, *, error=None, latency=100, cost="0.01", refused=False, cited=True,
         judge=None):  # fmt: skip
    return {
        "case_id": case_id,
        "error": error,
        "scores_json": json.dumps({"metrics": metrics or {}, "passed": {}, "judge": judge or {}}),
        "latency_ms": None if error else latency,
        "cost_usd": None if error else cost,
        "judge_cost_usd": "0.002",
        "refused": None if error else refused,
        "has_valid_citation": None if error else cited,
    }


def test_summarise_means_cover_only_the_cases_where_a_metric_is_defined():
    rows = [
        _row(1, {"recall@5": 1.0, "correctness": 1.0}, latency=100),
        _row(2, {"recall@5": 0.0}, latency=300, refused=True),
        _row(
            3,
            {"correctness": 0.0},
            latency=200,
            cited=False,
            judge={"faithfulness": {"error": "x"}},
        ),  # fmt: skip
        _row(4, error="ProviderError: no"),
    ]
    summary = summarise(rows, total=5)
    assert summary["cases"] == {"total": 5, "completed": 3, "failed": 1, "refused": 1, "uncited": 1}
    assert (
        summary["metrics"]["recall@5"]["mean"] == 0.5 and summary["metrics"]["recall@5"]["n"] == 2
    )
    assert summary["metrics"]["correctness"]["n"] == 2
    assert summary["metrics"]["latency_ms"]["mean"] == 200.0
    assert summary["latency_ms"] == {"p50": 200.0, "p95": 300.0}
    assert summary["judge_errors"] == {"faithfulness": 1, "correctness": 0}
    assert summary["cost_usd"] == {"answers": 0.03, "judge": 0.006, "total": 0.036,
                                   "per_query": 0.01}  # fmt: skip
    empty = summarise([], total=0)
    assert empty["metrics"] == {} and empty["cost_usd"]["per_query"] is None


def test_labels_know_which_direction_is_better():
    assert label("recall@5", 0.2, True) == "better" and label("recall@5", -0.2, True) == "worse"
    assert label("latency_ms", -40.0, True) == "better" and label("cost_usd", 0.01, True) == "worse"
    assert label("wrongly_refused", -0.3, True) == "better"
    assert label("recall@5", 0.2, False) == "no measurable change"


def test_paired_differences_use_only_cases_both_runs_scored():
    cases = [uuid4() for _ in range(12)]
    baseline = {c: {"recall@5": 0.0, "latency_ms": 100.0, "faithfulness": 1.0} for c in cases}
    other = {c: {"recall@5": 1.0, "latency_ms": 180.0, "faithfulness": 1.0} for c in cases[:10]}
    other[cases[10]] = {}  # failed in the other run
    other[uuid4()] = {"recall@5": 1.0}  # not in the baseline at all
    diff = paired_differences(baseline, other)
    assert diff["recall@5"]["n"] == 10 and diff["recall@5"]["mean_diff"] == 1.0
    assert diff["recall@5"]["label"] == "better"
    assert diff["latency_ms"]["mean_diff"] == 80.0 and diff["latency_ms"]["label"] == "worse"
    assert diff["faithfulness"]["label"] == "no measurable change"
    # Mixed differences whose interval straddles zero are not called either way.
    noisy = {c: {"recall@5": float(i % 2)} for i, c in enumerate(cases)}
    flat = {c: {"recall@5": 0.5} for c in cases}
    assert paired_differences(flat, noisy)["recall@5"]["label"] == "no measurable change"
    one = paired_differences({cases[0]: {"mrr": 0.0}}, {cases[0]: {"mrr": 1.0}})
    assert one["mrr"] == {"n": 1, "label": "too few cases to compare"}
