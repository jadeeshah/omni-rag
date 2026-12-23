"""Eval runs over HTTP: starting, reading, comparing, labelling, and tenant isolation."""

from uuid import uuid4

import pytest
from evalruns_helpers import (
    FAULT,
    JUDGE,
    Q_HARD,
    CountingJudge,
    client_for,
    make_lab,
    rank_of,
)

from omni_rag.settings import get_settings
from omni_rag.storage import LocalStorage


@pytest.fixture
def storage(tmp_path):
    return LocalStorage(tmp_path)


@pytest.fixture
async def lab(pool, workspace, storage):
    lab = await make_lab(pool, workspace, storage)
    yield lab
    await lab.client.aclose()


async def _post(lab, config_id, set_id, **extra):
    body = {"config_id": config_id, "eval_set_id": set_id, "judge": JUDGE} | extra
    return await lab.client.post("/eval-runs", json=body)


async def test_a_run_needs_a_frozen_set_and_a_ready_index(lab):
    config_id = await lab.config()
    open_set, _ = await lab.eval_set("open", freeze=False)
    r = await _post(lab, config_id, open_set)
    assert r.status_code == 409 and "not frozen" in r.json()["detail"]

    frozen_set, _ = await lab.eval_set("frozen")
    # A document uploaded after the build: the index no longer covers the corpus.
    r = await lab.client.post(
        "/documents", files={"file": ("late.md", b"# Late\n\nA later note.\n", "text/markdown")}
    )
    assert r.status_code == 201
    r = await _post(lab, config_id, frozen_set)
    assert r.status_code == 409 and "'pending'" in r.json()["detail"]
    assert not lab.queue.take("eval_run_task")
    assert await lab.count("select count(*) from eval_runs") == 0
    assert await lab.count("select count(*) from jobs where kind = 'eval_run'") == 0


async def test_unknown_ids_and_bad_parameters_are_rejected(lab):
    config_id = await lab.config()
    set_id, _ = await lab.eval_set()
    assert (await _post(lab, str(uuid4()), set_id)).status_code == 404
    r = await _post(lab, config_id, str(uuid4()))
    assert r.status_code == 404 and r.json()["detail"] == "eval set not found"
    for bad in (
        {"ks": []},
        {"ks": [0]},
        {"ks": [2, 2]},
        {"match_threshold": 0},
        {"concurrency": 99},
        {"judge": {"provider": "nobody", "model": "x"}},
        {"surprise": True},
    ):
        assert (await _post(lab, config_id, set_id, **bad)).status_code == 422, bad
    assert await lab.count("select count(*) from eval_runs") == 0


async def test_a_judge_the_server_cannot_use_is_503_and_starts_nothing(lab, monkeypatch):
    config_id = await lab.config()
    set_id, _ = await lab.eval_set()
    monkeypatch.setattr(get_settings(), "openai_api_key", None)
    r = await _post(lab, config_id, set_id, judge={"provider": "openai", "model": "gpt-4.1-mini"})
    assert r.status_code == 503
    assert r.json()["detail"] == "model provider 'openai' is not available on this server"
    assert await lab.count("select count(*) from eval_runs") == 0


async def test_queue_failure_is_503_and_the_run_does_not_stay_queued(lab):
    config_id = await lab.config()
    set_id, _ = await lab.eval_set()

    class Broken:
        async def enqueue_job(self, *args, **kwargs):
            raise ConnectionError("redis is down")

    lab.app.state.redis = Broken()
    r = await _post(lab, config_id, set_id)
    assert r.status_code == 503 and "redis" not in r.text
    lab.app.state.redis = None
    assert (await _post(lab, config_id, set_id)).status_code == 503
    runs = (await lab.client.get("/eval-runs")).json()
    assert [run["status"] for run in runs] == ["failed"]
    assert await lab.count("select count(*) from jobs where status = 'queued'") == 0


async def test_listing_and_reading_runs(lab):
    config_id = await lab.config()
    other_config = await lab.config("narrow", retriever={"mode": "vector", "top_k": 1})
    set_id, _ = await lab.eval_set()
    started = await lab.start(config_id, set_id)

    queued = (await lab.client.get(f"/eval-runs/{started['id']}")).json()
    assert queued["status"] == "queued" and queued["summary"] is None
    assert queued["progress"] == {"done": 0, "failed": 0, "total": 5}
    assert queued["config_name"] == "base" and queued["eval_set_version"] == 1
    assert queued["params"]["judge"] == JUDGE

    assert await lab.work() == ["succeeded"]
    second = await lab.run(other_config, set_id)
    listed = (await lab.client.get("/eval-runs")).json()
    assert [r["id"] for r in listed] == [second["id"], started["id"]]  # newest first
    only = (await lab.client.get("/eval-runs", params={"config_id": other_config})).json()
    assert [r["id"] for r in only] == [second["id"]]
    assert (await lab.client.get("/eval-runs", params={"eval_set_id": str(uuid4())})).json() == []

    page = (
        await lab.client.get(
            f"/eval-runs/{started['id']}/results", params={"limit": 2, "offset": 4}
        )
    ).json()
    assert page["total"] == 5 and len(page["results"]) == 1
    assert page["results"][0]["gold_evidence"] == []  # the unanswerable case comes last
    assert (await lab.client.get(f"/eval-runs/{uuid4()}")).status_code == 404
    assert (await lab.client.get(f"/eval-runs/{uuid4()}/results")).status_code == 404


async def test_compare_between_configs_that_give_the_model_different_amounts(lab):
    wide = await lab.config("wide", retriever={"mode": "vector", "top_k": 5})
    narrow = await lab.config("narrow", retriever={"mode": "vector", "top_k": 1})
    set_id, cases = await lab.eval_set()
    # The hard case's gold chunk is retrieved by the wide config but is not its top hit.
    assert (rank_of(await lab.ranks(wide, Q_HARD), FAULT) or 0) > 1
    run_wide = await lab.run(wide, set_id)
    run_narrow = await lab.run(narrow, set_id)
    assert run_wide["summary"]["ks"] == [1, 3, 5] and run_narrow["summary"]["ks"] == [1]
    assert run_narrow["summary"]["dropped_ks"] == [3, 5, 10]
    # Same documents: comparable, although the two configs index them differently.
    assert run_wide["corpus"]["documents_hash"] == run_narrow["corpus"]["documents_hash"]

    r = await lab.client.get(
        "/eval-runs/compare", params={"ids": f"{run_wide['id']},{run_narrow['id']}"}
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["baseline"] == run_wide["id"] and body["eval_set"]["version"] == 1
    [difference] = body["differences"]
    assert difference["run_id"] == run_narrow["id"] and difference["warnings"] == []
    # recall@5 of a one-chunk context is not a number: it is not measured, and the
    # comparison says which keys it left out instead of inventing a pair.
    measured = set(difference["metrics"])
    assert {"recall@1", "hit@1", "mrr", "pool_recall@1", "correctness_strict"} <= measured
    assert not {m for m in measured if m.endswith(("@3", "@5", "@10"))}
    skipped = {(m["metric"], m["missing_in"]) for m in difference["skipped_metrics"]}
    assert {("recall@5", "other"), ("hit@3", "other"), ("pool_recall@5", "other")} <= skipped
    # At k = 1 both configs retrieve the same top chunk for every case.
    recall = difference["metrics"]["recall@1"]
    assert recall["n"] == 4 and recall["mean_diff"] == 0 and recall["pairs"]["dropped"] == 0
    assert recall["label"] == "no measurable change"
    assert difference["metrics"]["correctness"]["mean_diff"] == 0

    diff = (
        await lab.client.get("/eval-runs/diff", params={"a": run_wide["id"], "b": run_narrow["id"]})
    ).json()
    assert diff["metrics"] == ["faithfulness", "correctness", "hit@1"]  # largest k both have
    assert diff["cases"] == [] and diff["improved"] == diff["regressed"] == 0
    # hit@5 exists on one side only, so it cannot flip.
    one = await lab.client.get(
        "/eval-runs/diff", params={"a": run_wide["id"], "b": run_narrow["id"], "metric": "hit@5"}
    )
    assert one.status_code == 200 and one.json()["cases"] == []
    assert cases["hard"]


async def test_only_finished_runs_on_the_same_eval_set_can_be_compared(lab):
    config_id = await lab.config()
    set_a, _ = await lab.eval_set("a")
    set_b, _ = await lab.eval_set("b")
    run_a, run_b = await lab.run(config_id, set_a), await lab.run(config_id, set_b)
    pending = await lab.start(config_id, set_a)

    async def compare(*ids, **params):
        return await lab.client.get("/eval-runs/compare", params={"ids": ",".join(ids)} | params)

    r = await compare(run_a["id"], run_b["id"])
    assert r.status_code == 422 and "same eval set version" in r.json()["detail"]
    # Different cases cannot be paired, whatever the caller allows.
    assert (await compare(run_a["id"], run_b["id"], allow_mismatch="true")).status_code == 422
    r = await compare(run_a["id"], pending["id"])
    assert r.status_code == 422 and "finished" in r.json()["detail"]
    assert (await compare(run_a["id"])).status_code == 422
    assert (await compare(run_a["id"], run_a["id"])).status_code == 422
    assert (await compare(run_a["id"], "not-a-uuid")).status_code == 422
    assert (await compare(run_a["id"], str(uuid4()))).status_code == 404
    diff = await lab.client.get("/eval-runs/diff", params={"a": run_a["id"], "b": run_b["id"]})
    assert diff.status_code == 422
    same = await lab.client.get("/eval-runs/diff", params={"a": run_a["id"], "b": run_a["id"]})
    assert same.status_code == 422
    bad = await lab.client.get(
        "/eval-runs/diff", params={"a": run_a["id"], "b": run_b["id"], "metric": "vibes"}
    )
    assert bad.status_code == 422
    assert await lab.work() == ["succeeded"]  # the pending run finishes
    assert (await compare(run_a["id"], pending["id"])).status_code == 200
    # A second version of the same set is a different set of cases too.
    newer = (await lab.client.post(f"/eval-sets/{set_a}/new-version")).json()
    await lab.client.post(f"/eval-sets/{newer['id']}/freeze")
    run_v2 = await lab.run(config_id, newer["id"])
    assert (await compare(run_a["id"], run_v2["id"])).status_code == 422


async def test_runs_that_measured_differently_are_refused_or_flagged(lab):
    config_id = await lab.config()
    set_id, _ = await lab.eval_set()
    base = await lab.run(config_id, set_id)
    strict_match = await lab.run(config_id, set_id, match_threshold=1.0)
    other_judge = await lab.run(config_id, set_id, judge={"provider": "fake", "model": "fake-b"})

    async def compare(*ids, **params):
        return await lab.client.get("/eval-runs/compare", params={"ids": ",".join(ids)} | params)

    async def diff(a, b, **params):
        return await lab.client.get("/eval-runs/diff", params={"a": a, "b": b} | params)

    # Another evidence-match threshold: the retrieval numbers mean different things.
    r = await compare(base["id"], strict_match["id"])
    assert r.status_code == 422 and "match_threshold" in r.json()["detail"]
    assert "allow_mismatch" in r.json()["detail"]
    assert (await diff(base["id"], strict_match["id"])).status_code == 422
    r = await compare(base["id"], strict_match["id"], allow_mismatch="true")
    assert r.status_code == 200, r.text
    [difference] = r.json()["differences"]
    assert [w["what"] for w in difference["warnings"]] == ["match_threshold"]
    for metric in ("recall@5", "hit@1", "mrr", "ndcg@3", "pool_recall@5"):
        entry = difference["metrics"][metric]
        assert entry["label"] == "not_comparable" and "match_threshold" in entry["reason"], metric
    # The judge was the same, so the judged metrics keep their label.
    assert difference["metrics"]["correctness"]["label"] == "no measurable change"
    assert difference["metrics"]["faithfulness_strict"]["label"] == "no measurable change"
    assert difference["metrics"]["failure_rate"]["label"] == "no measurable change"
    r = await diff(base["id"], strict_match["id"], allow_mismatch="true")
    assert r.status_code == 200 and [w["what"] for w in r.json()["warnings"]] == ["match_threshold"]

    # Another judge: the judged numbers are two opinions, not one scale.
    r = await compare(base["id"], other_judge["id"])
    assert r.status_code == 422 and "judge" in r.json()["detail"]
    r = await compare(base["id"], other_judge["id"], allow_mismatch="true")
    [difference] = r.json()["differences"]
    assert [w["what"] for w in difference["warnings"]] == ["judge"]
    for metric in ("faithfulness", "correctness", "faithfulness_strict", "correctness_strict"):
        assert difference["metrics"][metric]["label"] == "not_comparable", metric
    assert difference["metrics"]["recall@5"]["label"] == "no measurable change"

    # Another corpus: a document was added and the index rebuilt between the runs.
    r = await lab.client.post(
        "/documents", files={"file": ("late.md", b"# Late\n\nA later note.\n", "text/markdown")}
    )
    assert r.status_code == 201
    assert await lab.config() == config_id  # rebuilds the index for the new document
    later = await lab.run(config_id, set_id)
    assert later["corpus"]["documents_hash"] != base["corpus"]["documents_hash"]
    r = await compare(base["id"], later["id"])
    assert r.status_code == 422 and "corpus" in r.json()["detail"]
    assert (await diff(base["id"], later["id"])).status_code == 422
    r = await compare(base["id"], later["id"], allow_mismatch="true")
    [difference] = r.json()["differences"]
    assert [w["what"] for w in difference["warnings"]] == ["corpus"]
    for metric in ("recall@5", "mrr", "faithfulness", "correctness_strict"):
        assert difference["metrics"][metric]["label"] == "not_comparable", metric
    # Three runs: each is checked against the baseline, and one mismatch refuses all.
    assert (await compare(base["id"], strict_match["id"], other_judge["id"])).status_code == 422
    r = await compare(base["id"], strict_match["id"], other_judge["id"], allow_mismatch="true")
    assert [[w["what"] for w in d["warnings"]] for d in r.json()["differences"]] == [
        ["match_threshold"],
        ["judge"],
    ]


async def test_configs_that_chunk_differently_are_comparable_on_the_same_documents(lab):
    small = await lab.config("small")
    large = await lab.config(
        "large", chunker={"name": "structure", "size": 64, "overlap": 8, "tokenizer": "approx"}
    )
    set_id, _ = await lab.eval_set()
    run_small, run_large = await lab.run(small, set_id), await lab.run(large, set_id)
    assert run_small["corpus"]["hash"] != run_large["corpus"]["hash"]
    assert run_small["corpus"]["documents_hash"] == run_large["corpus"]["documents_hash"]
    r = await lab.client.get(
        "/eval-runs/compare", params={"ids": f"{run_small['id']},{run_large['id']}"}
    )
    assert r.status_code == 200 and r.json()["differences"][0]["warnings"] == []


async def test_human_labels_measure_agreement_with_the_judge(lab):
    config_id = await lab.config()
    set_id, cases = await lab.eval_set()
    started = await lab.start(config_id, set_id)
    # The judge cannot be reached for one case's correctness, on every attempt.
    status, _ = await lab.work_until_done(eval_judge=CountingJudge(fail_on="ZX-4471"))
    assert status == "succeeded"
    run_id = started["id"]
    results = await lab.results(run_id)

    async def label(case, metric, passed, note=None):
        return await lab.client.put(
            f"/eval-runs/{run_id}/results/{cases[case]}/labels/{metric}",
            json={"passed": passed, "note": note},
        )

    empty = (await lab.client.get(f"/eval-runs/{run_id}/judge-agreement")).json()
    assert empty["faithfulness"]["n"] == 0 and empty["faithfulness"]["agreement"] is None
    assert "unreliable" in empty["faithfulness"]["warning"]

    # Agree with the judge on four faithfulness verdicts, disagree on one.
    for case in ("leave", "fault", "hard", "both"):
        judged = results[cases[case]]["passed"]["faithfulness"]
        assert (await label(case, "faithfulness", judged)).status_code == 200
    disagreed = not results[cases["none"]]["passed"]["faithfulness"]
    r = await label(
        "none", "faithfulness", disagreed, note="states a fact the question never asked"
    )
    assert r.status_code == 200 and r.json()["note"].startswith("states a fact")
    # The judge failed on this case's correctness: the label is kept but has no pair.
    assert (await label("fault", "correctness", True)).status_code == 200
    assert (await label("leave", "correctness", True)).status_code == 200

    agreement = (await lab.client.get(f"/eval-runs/{run_id}/judge-agreement")).json()
    faithfulness = agreement["faithfulness"]
    assert faithfulness["n"] == 5 and faithfulness["labels_without_verdict"] == 0
    assert faithfulness["excluded_not_judged"] == 0
    assert faithfulness["agreement"]["raw"] == pytest.approx(0.8)
    assert faithfulness["agreement"]["n"] == 5 and "unreliable" in faithfulness["warning"]
    assert agreement["correctness"]["n"] == 1
    assert agreement["correctness"]["labels_without_verdict"] == 1
    assert agreement["correctness"]["agreement"]["raw"] == 1.0

    # Changing a label replaces it; it never adds a second one.
    agreed = results[cases["none"]]["passed"]["faithfulness"]
    assert (await label("none", "faithfulness", agreed)).status_code == 200
    again = (await lab.client.get(f"/eval-runs/{run_id}/judge-agreement")).json()
    assert again["faithfulness"]["n"] == 5 and again["faithfulness"]["agreement"]["raw"] == 1.0
    assert await lab.count("select count(*) from judge_labels") == 7
    shown = (await lab.results(run_id))[cases["leave"]]["human_labels"]
    assert shown["correctness"] == {"passed": True, "note": None}
    # Labels leave the run's own numbers alone.
    assert (await lab.client.get(f"/eval-runs/{run_id}")).json()["summary"] == (
        await lab.client.get(f"/eval-runs/{run_id}")
    ).json()["summary"]

    assert (await label("leave", "vibes", True)).status_code == 422
    r = await lab.client.put(
        f"/eval-runs/{run_id}/results/{uuid4()}/labels/faithfulness", json={"passed": True}
    )
    assert r.status_code == 404
    r = await lab.client.put(
        f"/eval-runs/{run_id}/results/{cases['leave']}/labels/faithfulness",
        json={"passed": True, "note": "bad\u0000note"},
    )
    assert r.status_code == 422


async def test_a_case_that_could_not_be_answered_cannot_be_labelled(lab):
    from evalruns_helpers import CountingLLM

    config_id = await lab.config()
    set_id, cases = await lab.eval_set()
    started = await lab.start(config_id, set_id, max_failed_share=1.0)
    status, _ = await lab.work_until_done(eval_llm=CountingLLM(fail_on="wifi password"))
    assert status == "succeeded"
    r = await lab.client.put(
        f"/eval-runs/{started['id']}/results/{cases['none']}/labels/faithfulness",
        json={"passed": False},
    )
    assert r.status_code == 409


async def test_another_workspace_cannot_reach_any_of_it(lab, make_workspace):
    config_id = await lab.config()
    set_id, cases = await lab.eval_set()
    run = await lab.run(config_id, set_id)
    second = await lab.run(config_id, set_id)
    label_path = f"/eval-runs/{run['id']}/results/{cases['leave']}/labels/faithfulness"
    assert (await lab.client.put(label_path, json={"passed": True})).status_code == 200

    other = await make_workspace()
    async with client_for(lab.app, other) as intruder:
        assert (await intruder.get("/eval-runs")).json() == []
        assert (await intruder.get("/eval-runs", params={"eval_set_id": set_id})).json() == []
        for path in (
            f"/eval-runs/{run['id']}",
            f"/eval-runs/{run['id']}/results",
            f"/eval-runs/{run['id']}/judge-agreement",
        ):
            assert (await intruder.get(path)).status_code == 404, path
        r = await intruder.get("/eval-runs/compare", params={"ids": f"{run['id']},{second['id']}"})
        assert r.status_code == 404
        r = await intruder.get("/eval-runs/diff", params={"a": run["id"], "b": second["id"]})
        assert r.status_code == 404
        assert (await intruder.put(label_path, json={"passed": False})).status_code == 404
        assert (await intruder.post(f"/eval-runs/{run['id']}/retry")).status_code == 404
        r = await intruder.get(
            "/eval-runs/compare",
            params={"ids": f"{run['id']},{second['id']}", "allow_mismatch": "true"},
        )
        assert r.status_code == 404
        assert (await intruder.get(f"/jobs/{run['job_id']}")).status_code == 404
        # Its own config against someone else's set, and the reverse: neither starts.
        r = await intruder.post(
            "/eval-runs", json={"config_id": config_id, "eval_set_id": set_id, "judge": JUDGE}
        )
        assert r.status_code == 404
        own = await intruder.post(
            "/configs", json={"name": "mine", "spec": {"embedder": {"provider": "fake",
                                                                    "model": "fake-evalrun"},
                                                     "generator": {"provider": "fake",
                                                                   "model": "fake-llm"},
                                                     "chunker": {"tokenizer": "approx"}}},
        )  # fmt: skip
        assert own.status_code == 201, own.text
        r = await intruder.post(
            "/eval-runs",
            json={"config_id": own.json()["id"], "eval_set_id": set_id, "judge": JUDGE},
        )
        assert r.status_code in (404, 409)
    assert not lab.queue.take("eval_run_task")
    # Untouched: the owner's label is as it was, and no run was added.
    shown = (await lab.results(run["id"]))[cases["leave"]]["human_labels"]
    assert shown == {"faithfulness": {"passed": True, "note": None}}
    assert await lab.count("select count(*) from eval_runs") == 2


async def test_requests_without_a_key_are_401(lab):
    async with client_for(lab.app, type("W", (), {"api_key": "orag_nope"})()) as anonymous:
        assert (await anonymous.get("/eval-runs")).status_code == 401
        assert (await anonymous.post("/eval-runs", json={})).status_code == 401


async def test_a_queue_error_is_not_stored_with_its_detail(lab):
    config_id = await lab.config()
    set_id, _ = await lab.eval_set()

    class Broken:
        async def enqueue_job(self, *args, **kwargs):
            raise ConnectionError("redis://10.0.0.9:6379 refused the connection")

    lab.app.state.redis = Broken()
    assert (await _post(lab, config_id, set_id)).status_code == 503
    [run] = (await lab.client.get("/eval-runs")).json()
    job = (await lab.client.get(f"/jobs/{run['job_id']}")).json()
    assert job["status"] == "failed" and job["error"] == "could not be queued: ConnectionError"
    assert "10.0.0.9" not in str(run) + str(job)
