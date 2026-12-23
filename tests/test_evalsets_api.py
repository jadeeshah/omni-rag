"""Eval set endpoints: create, generate, review, freeze, new version, isolation."""

import asyncio
import json
from uuid import UUID, uuid4

import httpx
import pytest
from evalsets_helpers import MemStorage, add_document, cases_of, markdown_doc

from omni_rag.api.main import create_app
from omni_rag.db import workspace_tx
from omni_rag.settings import get_settings
from omni_rag.worker.evalgen import generate_eval_cases_task

GEN = {
    "n_passages": 3,
    "questions_per_passage": 1,
    "seed": 3,
    "passage_words": 40,
    "generator": {"provider": "fake", "model": "fake"},
}
# markdown_doc() repeats each topic, so the sentence alone would be ambiguous;
# with its "note 1." prefix it occurs exactly once in a document.
PASSAGE = (
    "note 1. Database backups are taken every night at two in the morning by the operations team."
)


class QueueStub:
    def __init__(self, fail: bool = False) -> None:
        self.jobs: list[tuple[str, tuple[str, ...]]] = []
        self.fail = fail

    async def enqueue_job(self, name: str, *args: str, _job_id: str) -> None:
        if self.fail:
            raise ConnectionError("redis down")
        self.jobs.append((name, args))


@pytest.fixture
def queue():
    return QueueStub()


@pytest.fixture
def storage():
    return MemStorage()


@pytest.fixture
async def client(pool, storage, queue):
    app = create_app(pool=pool, storage=storage, redis=queue)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as c:
        yield c


def auth(ws):
    return {"Authorization": f"Bearer {ws.api_key}"}


async def make_set(client, ws, name="main") -> dict:
    resp = await client.post("/eval-sets", headers=auth(ws), json={"name": name})
    assert resp.status_code == 201
    return resp.json()


async def run_queued(queue, pool, storage) -> list[str]:
    out = []
    for name, args in queue.jobs:
        assert name == "generate_eval_cases_task"
        out.append(await generate_eval_cases_task({"pool": pool, "storage": storage}, *args))
    queue.jobs.clear()
    return out


async def test_create_list_get_and_name_conflict(client, workspace):
    created = await make_set(client, workspace)
    assert created["version"] == 1 and created["frozen_at"] is None
    assert (
        await client.post("/eval-sets", headers=auth(workspace), json={"name": "main"})
    ).status_code == 409
    assert (
        await client.post("/eval-sets", headers=auth(workspace), json={"name": ""})
    ).status_code == 422
    listed = (await client.get("/eval-sets", headers=auth(workspace))).json()
    assert [(s["name"], s["version"], s["cases"], s["accepted"]) for s in listed] == [
        ("main", 1, 0, 0)
    ]
    got = (await client.get(f"/eval-sets/{created['id']}", headers=auth(workspace))).json()
    assert got["by_review_status"] == {"pending": 0, "accepted": 0, "rejected": 0}
    assert got["by_source"] == {} and got["last_generation"] is None
    assert (await client.get(f"/eval-sets/{uuid4()}", headers=auth(workspace))).status_code == 404
    assert (await client.get("/eval-sets")).status_code == 401


async def test_generate_then_review_flow(client, pool, workspace, queue, storage):
    await add_document(pool, workspace.id, markdown_doc("Alpha"))
    es = await make_set(client, workspace)
    resp = await client.post(f"/eval-sets/{es['id']}/generate", headers=auth(workspace), json=GEN)
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    assert (await client.get(f"/jobs/{job_id}", headers=auth(workspace))).json()[
        "status"
    ] == "queued"
    assert await run_queued(queue, pool, storage) == ["succeeded"]

    detail = (await client.get(f"/eval-sets/{es['id']}", headers=auth(workspace))).json()
    assert detail["by_review_status"] == {"pending": 3, "accepted": 0, "rejected": 0}
    assert detail["by_source"] == {"synthetic": 3}
    last = detail["last_generation"]
    assert last["job_id"] == job_id and last["status"] == "succeeded"
    assert last["result"]["cases_written"] == 3 and last["result"]["passages_failed"] == []

    page = (
        await client.get(
            f"/eval-sets/{es['id']}/cases?review_status=pending&limit=2", headers=auth(workspace)
        )
    ).json()
    assert page["total"] == 3 and len(page["items"]) == 2
    rest = (
        await client.get(f"/eval-sets/{es['id']}/cases?limit=2&offset=2", headers=auth(workspace))
    ).json()
    assert len(rest["items"]) == 1
    case = page["items"][0]
    assert case["source"] == "synthetic" and case["gold_evidence"][0]["passage"]
    assert case["metadata"]["high_overlap"] is False

    # Accept without edits, edit another, reject the third.
    url = f"/eval-cases/{case['id']}"
    accepted = (
        await client.patch(url, headers=auth(workspace), json={"review_status": "accepted"})
    ).json()
    assert accepted["review_status"] == "accepted" and "edited" not in accepted["metadata"]
    assert accepted["question"] == case["question"]

    second = page["items"][1]
    edited = (
        await client.patch(
            f"/eval-cases/{second['id']}",
            headers=auth(workspace),
            json={"question": "  When are nightly copies made?  ", "review_status": "accepted"},
        )
    ).json()
    assert edited["question"] == "When are nightly copies made?"
    assert edited["metadata"]["edited"] is True and edited["metadata"]["job_id"] == job_id
    assert edited["reference_answer"] == second["reference_answer"]  # untouched fields stay

    third = rest["items"][0]
    await client.patch(
        f"/eval-cases/{third['id']}", headers=auth(workspace), json={"review_status": "rejected"}
    )
    detail = (await client.get(f"/eval-sets/{es['id']}", headers=auth(workspace))).json()
    assert detail["by_review_status"] == {"pending": 0, "accepted": 2, "rejected": 1}
    only_rejected = (
        await client.get(
            f"/eval-sets/{es['id']}/cases?review_status=rejected", headers=auth(workspace)
        )
    ).json()
    assert [c["id"] for c in only_rejected["items"]] == [third["id"]]
    assert (
        await client.get(f"/eval-sets/{es['id']}/cases?source=human", headers=auth(workspace))
    ).json()["total"] == 0


async def test_generate_request_bounds_and_unavailable_cases(client, pool, workspace, monkeypatch):
    es = await make_set(client, workspace)
    url = f"/eval-sets/{es['id']}/generate"
    for bad in (
        {**GEN, "n_passages": 0},
        {**GEN, "n_passages": 501},
        {**GEN, "questions_per_passage": 3},
        {**GEN, "seed": -1},
        {**GEN, "passage_words": 5},
        {**GEN, "parser": {"name": "nope"}},
        {**GEN, "generator": {"provider": "fake", "model": "gpt-4.1-mini"}},
        {k: v for k, v in GEN.items() if k != "generator"},
    ):
        assert (await client.post(url, headers=auth(workspace), json=bad)).status_code == 422, bad
    assert (
        await client.post(f"/eval-sets/{uuid4()}/generate", headers=auth(workspace), json=GEN)
    ).status_code == 404

    # A provider this server cannot use is refused up front, with nothing queued.
    monkeypatch.setattr(get_settings(), "openai_api_key", None)
    body = {**GEN, "generator": {"provider": "openai", "model": "gpt-4.1-mini"}}
    resp = await client.post(url, headers=auth(workspace), json=body)
    assert resp.status_code == 503 and resp.json()["detail"] == (
        "model provider 'openai' is not available on this server"
    )
    async with workspace_tx(pool, workspace.id) as conn:
        assert await conn.fetchval("select count(*) from jobs") == 0


async def test_generate_with_queue_down_fails_the_job_and_returns_503(pool, storage, workspace):
    app = create_app(pool=pool, storage=storage, redis=QueueStub(fail=True))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as c:
        es = await make_set(c, workspace)
        resp = await c.post(f"/eval-sets/{es['id']}/generate", headers=auth(workspace), json=GEN)
        assert resp.status_code == 503
        detail = (await c.get(f"/eval-sets/{es['id']}", headers=auth(workspace))).json()
        assert detail["last_generation"]["status"] == "failed"
    app = create_app(pool=pool, storage=storage)  # no queue at all
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as c:
        assert (
            await c.post(f"/eval-sets/{es['id']}/generate", headers=auth(workspace), json=GEN)
        ).status_code == 503


async def test_human_cases_and_evidence_validation(client, pool, workspace):
    doc_id = await add_document(pool, workspace.id, markdown_doc("Alpha"))
    unparsed = await add_document(pool, workspace.id, b"x", "raw.md", parsed=False)
    es = await make_set(client, workspace)
    url = f"/eval-sets/{es['id']}/cases"

    ok = await client.post(
        url,
        headers=auth(workspace),
        json={
            "question": "When are backups taken, and who rotates on Tuesdays?",
            "reference_answer": "At 2am; the oncall engineer.",
            "gold_evidence": [
                # Whitespace differences from the parsed text are fine.
                {"document_id": str(doc_id), "page": 1, "passage": PASSAGE.replace(" ", "\n  ", 3)},
                {
                    "document_id": str(doc_id),
                    "passage": "note 1. The oncall engineer rotates every Tuesday",
                },
            ],
        },
    )
    assert ok.status_code == 201
    case = ok.json()
    assert (case["source"], case["review_status"]) == ("human", "accepted")
    # A page left out is filled in from where the passage is found.
    assert [e["page"] for e in case["gold_evidence"]] == [1, 1]
    assert case["metadata"] == {"unanswerable": False}

    unanswerable = await client.post(
        url,
        headers=auth(workspace),
        json={"question": "What is the CEO's favourite colour?", "unanswerable": True},
    )
    assert unanswerable.status_code == 201
    assert unanswerable.json()["gold_evidence"] == [] and unanswerable.json()["metadata"] == {
        "unanswerable": True
    }

    def ev(**item):
        return {"question": "Q?", "gold_evidence": [{"document_id": str(doc_id), **item}]}

    bad = {
        "not in document": ev(passage="Backups are taken hourly by robots."),
        "blank passage": ev(passage="   "),
        "empty passage": ev(passage=""),
        "page zero": ev(passage=PASSAGE, page=0),
        "unknown document": {
            "question": "Q?",
            "gold_evidence": [{"document_id": str(uuid4()), "passage": PASSAGE}],
        },
        "unparsed document": {
            "question": "Q?",
            "gold_evidence": [{"document_id": str(unparsed), "passage": "x"}],
        },
        "unanswerable with evidence": {**ev(passage=PASSAGE), "unanswerable": True},
        "no question": {"question": ""},
    }
    for label, body in bad.items():
        resp = await client.post(url, headers=auth(workspace), json=body)
        assert resp.status_code == 422, label
    not_found = await client.post(url, headers=auth(workspace), json=bad["not in document"])
    assert "does not occur" in not_found.json()["detail"]
    assert (await client.get(url, headers=auth(workspace))).json()["total"] == 2

    # Editing evidence goes through the same check.
    patch_url = f"/eval-cases/{case['id']}"
    resp = await client.patch(
        patch_url,
        headers=auth(workspace),
        json={"gold_evidence": [{"document_id": str(doc_id), "passage": "made up"}]},
    )
    assert resp.status_code == 422
    resp = await client.patch(
        patch_url,
        headers=auth(workspace),
        json={"gold_evidence": [{"document_id": str(doc_id), "passage": PASSAGE}]},
    )
    assert resp.status_code == 200 and len(resp.json()["gold_evidence"]) == 1
    assert resp.json()["metadata"]["edited"] is True
    for body in (
        {"question": None},
        {"gold_evidence": None},
        {"review_status": None},
        {"review_status": "maybe"},
    ):
        assert (
            await client.patch(patch_url, headers=auth(workspace), json=body)
        ).status_code == 422
    cleared = await client.patch(
        patch_url, headers=auth(workspace), json={"reference_answer": None}
    )
    assert cleared.status_code == 200 and cleared.json()["reference_answer"] is None
    # An unanswerable case cannot be given evidence later.
    resp = await client.patch(
        f"/eval-cases/{unanswerable.json()['id']}",
        headers=auth(workspace),
        json={"gold_evidence": [{"document_id": str(doc_id), "passage": PASSAGE}]},
    )
    assert resp.status_code == 422
    assert (
        await client.patch(f"/eval-cases/{uuid4()}", headers=auth(workspace), json={})
    ).status_code == 404


async def test_freeze_makes_the_set_and_its_cases_immutable(client, pool, workspace, queue):
    doc_id = await add_document(pool, workspace.id, markdown_doc("Alpha"))
    es = await make_set(client, workspace)
    base = f"/eval-sets/{es['id']}"
    # Nothing accepted yet: cannot freeze.
    assert (await client.post(f"{base}/freeze", headers=auth(workspace))).status_code == 409
    case = (
        await client.post(
            f"{base}/cases",
            headers=auth(workspace),
            json={
                "question": "When?",
                "gold_evidence": [{"document_id": str(doc_id), "passage": PASSAGE}],
            },
        )
    ).json()
    frozen = await client.post(f"{base}/freeze", headers=auth(workspace))
    assert (
        frozen.status_code == 200 and frozen.json()["frozen_at"] and frozen.json()["accepted"] == 1
    )

    assert (await client.post(f"{base}/freeze", headers=auth(workspace))).status_code == 409
    assert (
        await client.post(f"{base}/cases", headers=auth(workspace), json={"question": "New?"})
    ).status_code == 409
    assert (
        await client.patch(
            f"/eval-cases/{case['id']}", headers=auth(workspace), json={"review_status": "rejected"}
        )
    ).status_code == 409
    assert (
        await client.post(f"{base}/generate", headers=auth(workspace), json=GEN)
    ).status_code == 409
    assert queue.jobs == []
    after = (await client.get(f"/eval-cases/{case['id']}", headers=auth(workspace))).json()
    assert after == case  # unchanged
    assert (await client.get(f"{base}/cases", headers=auth(workspace))).json()["total"] == 1


async def test_new_version_copies_only_accepted_cases(client, pool, workspace, queue, storage):
    await add_document(pool, workspace.id, markdown_doc("Alpha"))
    es = await make_set(client, workspace)
    base = f"/eval-sets/{es['id']}"
    await client.post(f"{base}/generate", headers=auth(workspace), json=GEN)
    await run_queued(queue, pool, storage)
    items = (await client.get(f"{base}/cases", headers=auth(workspace))).json()["items"]
    await client.patch(
        f"/eval-cases/{items[0]['id']}", headers=auth(workspace), json={"review_status": "accepted"}
    )
    await client.patch(
        f"/eval-cases/{items[1]['id']}", headers=auth(workspace), json={"review_status": "rejected"}
    )
    await client.post(f"{base}/freeze", headers=auth(workspace))

    v2 = await client.post(f"{base}/new-version", headers=auth(workspace))
    assert v2.status_code == 201
    body = v2.json()
    assert (body["name"], body["version"], body["frozen_at"], body["cases_copied"]) == (
        "main",
        2,
        None,
        1,
    )
    copied = (await client.get(f"/eval-sets/{body['id']}/cases", headers=auth(workspace))).json()[
        "items"
    ]
    assert len(copied) == 1 and copied[0]["id"] != items[0]["id"]
    assert copied[0]["question"] == items[0]["question"]
    assert copied[0]["gold_evidence"] == items[0]["gold_evidence"]
    assert copied[0]["review_status"] == "accepted" and copied[0]["source"] == "synthetic"
    assert copied[0]["metadata"]["copied_from"] == items[0]["id"]

    # The new version is editable; the frozen one still is not.
    assert (
        await client.patch(
            f"/eval-cases/{copied[0]['id']}", headers=auth(workspace), json={"question": "Changed?"}
        )
    ).status_code == 200
    assert (await client.get(f"{base}/cases", headers=auth(workspace))).json()["total"] == 3
    # Generating into v2 does not reuse the passage the copied case already covers.
    await client.post(f"/eval-sets/{body['id']}/generate", headers=auth(workspace), json=GEN)
    await run_queued(queue, pool, storage)
    keys = [c["meta"]["passage_key"] for c in await cases_of(pool, workspace.id, UUID(body["id"]))]
    assert len(keys) == len(set(keys)) and len(keys) >= 2
    # A third version numbers from the highest existing one, whichever set it starts from.
    v3 = (await client.post(f"{base}/new-version", headers=auth(workspace))).json()
    assert v3["version"] == 3
    assert (
        await client.post(f"/eval-sets/{uuid4()}/new-version", headers=auth(workspace))
    ).status_code == 404


async def test_another_workspace_cannot_touch_a_set_its_cases_or_documents(
    client, pool, make_workspace, queue
):
    a, b = await make_workspace(), await make_workspace()
    doc_a = await add_document(pool, a.id, markdown_doc("Alpha"))
    es = await make_set(client, a)
    case = (
        await client.post(
            f"/eval-sets/{es['id']}/cases",
            headers=auth(a),
            json={
                "question": "When?",
                "gold_evidence": [{"document_id": str(doc_a), "passage": PASSAGE}],
            },
        )
    ).json()
    base = f"/eval-sets/{es['id']}"

    assert (await client.get("/eval-sets", headers=auth(b))).json() == []
    assert (await client.get(base, headers=auth(b))).status_code == 404
    assert (await client.get(f"{base}/cases", headers=auth(b))).status_code == 404
    assert (
        await client.post(f"{base}/cases", headers=auth(b), json={"question": "Q?"})
    ).status_code == 404
    assert (await client.post(f"{base}/generate", headers=auth(b), json=GEN)).status_code == 404
    assert (await client.post(f"{base}/freeze", headers=auth(b))).status_code == 404
    assert (await client.post(f"{base}/new-version", headers=auth(b))).status_code == 404
    assert (await client.get(f"/eval-cases/{case['id']}", headers=auth(b))).status_code == 404
    assert (
        await client.patch(
            f"/eval-cases/{case['id']}", headers=auth(b), json={"review_status": "rejected"}
        )
    ).status_code == 404
    assert queue.jobs == []

    # B cannot cite A's document as evidence in its own set, and learns nothing about it.
    own = await make_set(client, b)
    resp = await client.post(
        f"/eval-sets/{own['id']}/cases",
        headers=auth(b),
        json={
            "question": "When?",
            "gold_evidence": [{"document_id": str(doc_a), "passage": PASSAGE}],
        },
    )
    assert (
        resp.status_code == 422 and resp.json()["detail"] == "gold_evidence[1]: document not found"
    )
    # Same name is free in another workspace, and A's data is untouched.
    assert own["name"] == "main" and own["version"] == 1
    unchanged = (await client.get(f"/eval-cases/{case['id']}", headers=auth(a))).json()
    assert unchanged == case
    assert (await client.get(base, headers=auth(a))).json()["frozen_at"] is None


# --- review fixes ------------------------------------------------------------


async def test_only_one_generation_job_per_set_is_active_at_a_time(
    client, pool, workspace, queue, storage
):
    await add_document(pool, workspace.id, markdown_doc("Alpha", repeat=3))
    es = await make_set(client, workspace)
    other = await make_set(client, workspace, "other")
    url = f"/eval-sets/{es['id']}/generate"

    responses = await asyncio.gather(
        *(client.post(url, headers=auth(workspace), json=GEN) for _ in range(6))
    )
    codes = sorted(r.status_code for r in responses)
    assert codes == [202] + [409] * 5
    assert "already" in next(r for r in responses if r.status_code == 409).json()["detail"]
    assert len(queue.jobs) == 1
    # Another set is not blocked.
    assert (
        await client.post(f"/eval-sets/{other['id']}/generate", headers=auth(workspace), json=GEN)
    ).status_code == 202

    assert await run_queued(queue, pool, storage) == ["succeeded", "succeeded"]
    # Once the job is finished the set takes a new one, and no question is written twice.
    assert (await client.post(url, headers=auth(workspace), json=GEN)).status_code == 202
    assert await run_queued(queue, pool, storage) == ["succeeded"]
    cases = await cases_of(pool, workspace.id, UUID(es["id"]))
    questions = [c["question"] for c in cases]
    passages = [c["meta"]["passage_key"] for c in cases]
    assert len(cases) >= 4 and len(set(questions)) == len(cases) == len(set(passages))


async def test_freezing_while_a_generation_job_runs_stops_it(
    client, pool, workspace, queue, storage
):
    """The freeze arrives over HTTP while the worker is in the middle of the job."""
    from omni_rag.types import LLMResult

    for name in ("Alpha", "Beta"):
        doc_id = await add_document(pool, workspace.id, markdown_doc(name, repeat=6), f"{name}.md")
    es = await make_set(client, workspace)
    base = f"/eval-sets/{es['id']}"
    accepted = await client.post(
        f"{base}/cases",
        headers=auth(workspace),
        json={
            "question": "When are backups taken?",
            "gold_evidence": [{"document_id": str(doc_id), "passage": PASSAGE}],
        },
    )
    assert accepted.status_code == 201
    started = await client.post(
        f"{base}/generate", headers=auth(workspace), json={**GEN, "n_passages": 20}
    )
    assert started.status_code == 202

    class FreezeOverHttp:
        model = "scripted"
        calls = 0
        freeze_status = None

        async def complete(self, system, user, *, max_tokens, temperature):
            type(self).calls += 1
            n = type(self).calls
            if n == 4:
                resp = await client.post(f"{base}/freeze", headers=auth(workspace))
                type(self).freeze_status = resp.status_code
            text = json.dumps(
                {"items": [{"question": f"Query {n} on arrangements?", "reference_answer": "A."}]}
            )
            return LLMResult(text=text, input_tokens=10, output_tokens=5, cost_usd=0.0)

    (name, args) = queue.jobs.pop()
    ctx = {"pool": pool, "storage": storage, "eval_writer": FreezeOverHttp()}
    assert await generate_eval_cases_task(ctx, *args) == "failed"
    assert FreezeOverHttp.freeze_status == 200 and FreezeOverHttp.calls < 20

    detail = (await client.get(base, headers=auth(workspace))).json()
    assert detail["frozen_at"] is not None
    assert detail["last_generation"]["status"] == "failed"
    assert "frozen" in detail["last_generation"]["error"]
    # Whatever was written before the freeze stays; nothing was added after it.
    async with workspace_tx(pool, workspace.id) as conn:
        late = await conn.fetchval(
            "select count(*) from eval_cases c join eval_sets s on s.id = c.eval_set_id"
            " where s.id = $1 and c.created_at > s.frozen_at",
            UUID(es["id"]),
        )
    assert late == 0
    total = (await client.get(f"{base}/cases", headers=auth(workspace))).json()["total"]
    assert 1 <= total < 21


async def test_blank_questions_are_rejected_on_create_and_edit(client, pool, workspace):
    es = await make_set(client, workspace)
    url = f"/eval-sets/{es['id']}/cases"
    for question in ("   ", "\n\t", "bad\u0000byte"):
        resp = await client.post(url, headers=auth(workspace), json={"question": question})
        assert resp.status_code == 422, repr(question)
    case = (
        await client.post(url, headers=auth(workspace), json={"question": "  Padded?  "})
    ).json()
    assert case["question"] == "Padded?"
    patch_url = f"/eval-cases/{case['id']}"
    assert (
        await client.patch(patch_url, headers=auth(workspace), json={"question": "   "})
    ).status_code == 422
    unchanged = await client.patch(
        patch_url, headers=auth(workspace), json={"question": " Padded? "}
    )
    assert unchanged.status_code == 200 and "edited" not in unchanged.json()["metadata"]
    assert (await client.get(patch_url, headers=auth(workspace))).json()["question"] == "Padded?"


async def test_evidence_needs_a_meaningful_passage_on_a_page_it_occurs_on(client, pool, workspace):
    # Two pages: the backups sentence is on page 1, the oncall sentence on page 2.
    page_one = "Database backups are taken every night at two in the morning. Error code ZX-4417."
    page_two = "The oncall engineer rotates every Tuesday at ten. Database backups are checked."
    text = page_one + "\n\f" + page_two
    doc_id = await add_document(pool, workspace.id, text.encode(), "paged.md", parsed=False)
    layout = {"pages": [[1, 0, len(page_one) + 2], [2, len(page_one) + 2, len(text)]]}
    async with workspace_tx(pool, workspace.id) as conn:
        await conn.execute(
            "insert into parsed_docs (workspace_id, document_id, parser_config_hash, text,"
            " layout_json) values ($1, $2, 'test-parser', $3, $4::jsonb)",
            workspace.id,
            doc_id,
            text,
            json.dumps(layout),
        )
    es = await make_set(client, workspace)
    url = f"/eval-sets/{es['id']}/cases"

    async def post(**item):
        body = {"question": "Q?", "gold_evidence": [{"document_id": str(doc_id), **item}]}
        return await client.post(url, headers=auth(workspace), json=body)

    # Nothing to pin down: fewer than two letters or digits.
    for passage in ("e", "%", "-- !"):
        resp = await post(passage=passage)
        assert resp.status_code == 422 and "letters or digits" in resp.json()["detail"], passage
    # Short exact facts are fine when they occur once; the page is filled in.
    for passage, page in (("ZX-4417", 1), ("every Tuesday", 2), ("at two in", 1), ("ten", 2)):
        resp = await post(passage=passage)
        assert resp.status_code == 201, passage
        assert resp.json()["gold_evidence"][0]["page"] == page
    # A given page must be one the passage occurs on.
    assert (await post(passage="every Tuesday at ten", page=2)).status_code == 201
    wrong = await post(passage="every Tuesday at ten", page=1)
    assert wrong.status_code == 422 and "page 1" in wrong.json()["detail"]
    assert (await post(passage="ZX-4417", page=9999)).status_code == 422
    # Occurring more than once is ambiguous: a page must say which one is meant.
    for passage in ("Database backups", "Database", "at"):
        unclear = await post(passage=passage)
        assert unclear.status_code == 422, passage
        assert "ambiguous" in unclear.json()["detail"] and "page" in unclear.json()["detail"]
    for page in (1, 2):
        resp = await post(passage="Database backups", page=page)
        assert resp.status_code == 201
        assert resp.json()["gold_evidence"][0]["page"] == page
    # Editing goes through the same checks.
    case = (await post(passage="ZX-4417")).json()
    bad = await client.patch(
        f"/eval-cases/{case['id']}",
        headers=auth(workspace),
        json={"gold_evidence": [{"document_id": str(doc_id), "passage": "ZX-4417", "page": 2}]},
    )
    assert bad.status_code == 422


async def test_a_given_page_is_refused_when_the_document_has_no_page_information(
    client, pool, workspace
):
    text = "The quarterly restore drill is led by the platform team."
    doc_id = await add_document(pool, workspace.id, text.encode(), "nopages.md", parsed=False)
    async with workspace_tx(pool, workspace.id) as conn:
        await conn.execute(
            "insert into parsed_docs (workspace_id, document_id, parser_config_hash, text)"
            " values ($1, $2, 'test-parser', $3)",
            workspace.id,
            doc_id,
            text,
        )
    es = await make_set(client, workspace)
    url = f"/eval-sets/{es['id']}/cases"
    item = {"document_id": str(doc_id), "passage": "restore drill"}
    ok = await client.post(
        url, headers=auth(workspace), json={"question": "Q?", "gold_evidence": [item]}
    )
    assert ok.status_code == 201 and ok.json()["gold_evidence"][0]["page"] is None
    refused = await client.post(
        url, headers=auth(workspace), json={"question": "Q?", "gold_evidence": [item | {"page": 1}]}
    )
    assert refused.status_code == 422 and "no page information" in refused.json()["detail"]


async def test_short_exact_facts_are_valid_evidence_in_any_script(client, pool, workspace):
    text = (
        "The office moved to Paris in 2019 when the CEO signed the lease. Coffee costs $4.50, "
        "margins rose 42% and the depot is 12 km away. 支社は東京にあります。保存期間は三十天です。"
    )
    doc_id = await add_document(pool, workspace.id, text.encode(), "facts.md", parsed=False)
    async with workspace_tx(pool, workspace.id) as conn:
        await conn.execute(
            "insert into parsed_docs (workspace_id, document_id, parser_config_hash, text)"
            " values ($1, $2, 'test-parser', $3)",
            workspace.id,
            doc_id,
            text,
        )
    es = await make_set(client, workspace)
    url = f"/eval-sets/{es['id']}/cases"

    async def post(passage):
        body = {
            "question": "Q?",
            "gold_evidence": [{"document_id": str(doc_id), "passage": passage}],
        }
        return await client.post(url, headers=auth(workspace), json=body)

    for fact in ("Paris", "2019", "CEO", "$4.50", "42%", "12 km", "東京", "三十天"):
        resp = await post(fact)
        assert resp.status_code == 201, (fact, resp.text)
    # No pages to tell two occurrences apart: the only way out is a longer quote.
    unclear = await post("the")
    assert unclear.status_code == 422
    assert "ambiguous" in unclear.json()["detail"] and "longer passage" in unclear.json()["detail"]
    assert (await post("the CEO signed")).status_code == 201


async def test_unstorable_text_is_a_422_on_every_field_never_a_500(client, pool, workspace):
    doc_id = await add_document(pool, workspace.id, markdown_doc("Alpha"))
    hdr = auth(workspace) | {"content-type": "application/json"}
    for bad in ("\x00", "\ud800"):
        assert (
            await client.post("/eval-sets", headers=hdr, content=json.dumps({"name": f"n{bad}"}))
        ).status_code == 422, repr(bad)
    assert (
        await client.post("/eval-sets", headers=hdr, json={"name": " \u200b "})
    ).status_code == 422
    es = await make_set(client, workspace)
    url = f"/eval-sets/{es['id']}/cases"
    case = (await client.post(url, headers=hdr, json={"question": "Fine?"})).json()
    evidence = [{"document_id": str(doc_id), "passage": PASSAGE}]
    for bad in ("\x00", "\ud800"):
        bodies = {
            "question": {"question": f"Why{bad}?"},
            "reference_answer": {"question": "Why?", "reference_answer": f"Because{bad}."},
            "passage": {
                "question": "Why?",
                "gold_evidence": [{"document_id": str(doc_id), "passage": PASSAGE + bad}],
            },
        }
        for field, body in bodies.items():
            raw = json.dumps(body)  # ensure_ascii keeps the surrogate as an escape
            created = await client.post(url, headers=hdr, content=raw)
            assert created.status_code == 422, (field, repr(bad), created.text)
            assert field in created.text
            patch = {k: v for k, v in body.items() if k != "question" or field == "question"}
            edited = await client.patch(
                f"/eval-cases/{case['id']}", headers=hdr, content=json.dumps(patch)
            )
            assert edited.status_code == 422, (field, repr(bad), edited.text)
    # Questions with nothing to read (zero-width only) are refused too.
    for blank in ("\u200b\u200d", "\ufeff \u200e"):
        assert (await client.post(url, headers=hdr, json={"question": blank})).status_code == 422
    # Nothing was written by any of the refused requests.
    assert (await client.get(url, headers=hdr)).json()["total"] == 1
    ok = await client.patch(
        f"/eval-cases/{case['id']}", headers=hdr, json={"gold_evidence": evidence}
    )
    assert ok.status_code == 200


async def test_a_generation_that_plans_nothing_is_shown_as_failed_with_its_reason(
    client, pool, workspace, queue, storage
):
    # A document with nothing usable: a label and a row of numbers.
    await add_document(
        pool, workspace.id, b"# T\n\n## A\n\nToo short.\n\n## B\n\n1 2 3 4 5 6 7 8 9\n"
    )
    es = await make_set(client, workspace)
    resp = await client.post(f"/eval-sets/{es['id']}/generate", headers=auth(workspace), json=GEN)
    assert resp.status_code == 202
    assert await run_queued(queue, pool, storage) == ["failed"]

    last = (await client.get(f"/eval-sets/{es['id']}", headers=auth(workspace))).json()[
        "last_generation"
    ]
    assert last["status"] == "failed" and last["error"].startswith("nothing to generate")
    assert "no usable passage" in last["no_passages_reason"]
    assert last["result"]["planned"] == 0 and last["result"]["cases_written"] == 0
    job = (await client.get(f"/jobs/{resp.json()['job_id']}", headers=auth(workspace))).json()
    assert job["status"] == "failed" and "no usable passage" in job["result"]["no_passages_reason"]
    # The set is not left blocked by the failed job.
    again = await client.post(f"/eval-sets/{es['id']}/generate", headers=auth(workspace), json=GEN)
    assert again.status_code == 202


async def test_short_sections_generate_cases_over_http(client, pool, workspace, queue, storage):
    text = (
        b"# Ops\n\n## Backups\n\nDatabase backups run every night at two in the morning and are"
        b" kept for thirty five days in a second region.\n\n## Deploys\n\nDeploys are frozen from"
        b" Friday noon until Monday morning. The rollback command is documented under error code"
        b" ZX-4417 in the runbook.\n"
    )
    await add_document(pool, workspace.id, text)
    es = await make_set(client, workspace)
    body = GEN | {"n_passages": 2, "passage_words": 40}
    resp = await client.post(f"/eval-sets/{es['id']}/generate", headers=auth(workspace), json=body)
    assert resp.status_code == 202
    assert await run_queued(queue, pool, storage) == ["succeeded"]
    last = (await client.get(f"/eval-sets/{es['id']}", headers=auth(workspace))).json()[
        "last_generation"
    ]
    assert last["no_passages_reason"] is None
    assert (last["result"]["planned"], last["result"]["cases_written"]) == (2, 2)
