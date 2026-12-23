"""Shared set-up for eval-run tests: a small indexed corpus, a frozen eval set
written by hand, and model stand-ins that can be told to fail."""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

import httpx
from arq import Retry

from omni_rag.api.main import create_app
from omni_rag.db import workspace_tx
from omni_rag.embedders._http import ProviderError
from omni_rag.evals.judges import FakeJudge, JudgeVerdict
from omni_rag.generation.clients import FakeLLM
from omni_rag.types import EmbedResult
from omni_rag.worker.evalrun import eval_run_task
from omni_rag.worker.settings import ingest_document_task

LEAVE = "Employees receive twenty five days of annual leave each calendar year."
RECEIPTS = "Receipts for travel expenses must be submitted within thirty days of the trip."
FAULT = "Fault code ZX-4471 means the coolant pump impeller has seized and must be replaced."
CHECK = "Check the coolant level every morning before the first shift starts."

HANDBOOK = f"# Staff handbook\n\n## Leave policy\n\n{LEAVE}\n\n## Expenses\n\n{RECEIPTS}\n".encode()
RUNBOOK = f"# Pump runbook\n\n## Fault codes\n\n{FAULT}\n\n## Routine checks\n\n{CHECK}\n".encode()

Q_LEAVE = "How many days of annual leave do employees receive each calendar year?"
Q_FAULT = "What does fault code ZX-4471 mean for the coolant pump impeller?"
# Worded like the routine-check section, but asks for a fact from the fault-code
# section: vector search puts the wrong chunk first.
Q_HARD = (
    "Every morning before the first shift starts we check the coolant level;"
    " which part must be replaced?"
)
Q_BOTH = "What is checked every morning, and when must travel receipts be submitted?"
Q_NONE = "What is the wifi password for the office?"

JUDGE = {"provider": "fake", "model": "fake"}

# A second, larger corpus: twelve one-sentence sections that share almost no
# words, and one question per section that repeats its sentence. Retrieval with
# a working embedder puts the right chunk first for every one of them, and no
# other chunk holds half of a section's words.
FACTS = [
    "Amber crew replaces the turbine seal each January using torque wrench T-11.",
    "Gasket inspections belong to Birch squad and happen every second Friday.",
    "Cobalt technicians flush the manifold with solvent before any welding starts.",
    "Rotor balancing requires the Dune group to book the vibration rig overnight.",
    "Solenoid failures are logged by Ember staff in the purple binder near dock nine.",
    "Fjord operators grease bearing housings after six hundred running hours.",
    "The diaphragm supplier Garnet ships spare membranes from Rotterdam within a week.",
    "Harbor electricians calibrate flywheel sensors against the Geneva reference clock.",
    "Indigo apprentices may adjust the governor only while a supervisor watches.",
    "Injector nozzles clog when Juniper diesel sits longer than ninety days.",
    "Kelp divers examine the piston cooling intake below the waterline every autumn.",
    "Lumen auditors sign the regulator certificate after pressure reaches forty bar.",
]
# One word per fact that nothing else in the corpus has, cases 1 to 12.
FACT_WORDS = ("Amber", "Birch", "Cobalt", "Dune", "Ember", "Fjord", "Garnet", "Harbor",
              "Indigo", "Juniper", "Kelp", "Lumen")  # fmt: skip
PLANT = (
    "# Plant manual\n\n"
    + "".join(f"## Bay {n}\n\n{fact}\n\n" for n, fact in enumerate(FACTS, start=1))
).encode()


def spec(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "parser": {"name": "pypdf"},
        "chunker": {"name": "structure", "size": 32, "overlap": 4, "tokenizer": "approx"},
        "embedder": {"provider": "fake", "model": "fake-evalrun"},
        "retriever": {"mode": "vector", "top_k": 5},
        "generator": {"provider": "fake", "model": "fake-llm"},
    }
    return base | overrides


class Queue:
    """Stands in for Redis: records what the API enqueued, by task name."""

    def __init__(self) -> None:
        self.jobs: list[tuple[str, tuple[str, ...]]] = []

    async def enqueue_job(self, name: str, *args: str, _job_id: str) -> None:
        self.jobs.append((name, args))

    def take(self, name: str) -> list[tuple[str, ...]]:
        taken = [args for n, args in self.jobs if n == name]
        self.jobs = [(n, args) for n, args in self.jobs if n != name]
        return taken


@dataclass
class Lab:
    pool: Any
    workspace: Any
    storage: Any
    queue: Queue = field(default_factory=Queue)
    client: httpx.AsyncClient = field(init=False)
    documents: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        app = create_app(pool=self.pool, storage=self.storage, redis=self.queue)
        self.client = client_for(app, self.workspace)
        self.app = app

    async def upload(self) -> None:
        for name, body in (("handbook.md", HANDBOOK), ("runbook.md", RUNBOOK)):
            r = await self.client.post("/documents", files={"file": (name, body, "text/markdown")})
            assert r.status_code in (200, 201), r.text
            self.documents[name] = r.json()["id"]

    async def config(self, name: str = "base", **overrides: Any) -> str:
        """Create a config and build its index. Returns the config id."""
        r = await self.client.post("/configs", json={"name": name, "spec": spec(**overrides)})
        assert r.status_code in (200, 201), r.text
        config_id = r.json()["id"]
        assert (await self.client.post(f"/configs/{config_id}/index")).status_code == 202
        ctx = {"pool": self.pool, "storage": self.storage}
        for args in self.queue.take("ingest_document_task"):
            assert await ingest_document_task(ctx, *args) == "succeeded"
        state = (await self.client.get(f"/configs/{config_id}/index")).json()
        assert state["status"] == "ready", state
        return str(config_id)

    async def ranks(self, config_id: str, question: str) -> list[str]:
        """Texts of the chunks the config retrieves for a question, best first."""
        r = await self.client.post(f"/configs/{config_id}/query", json={"question": question})
        assert r.status_code == 200, r.text
        return [c["text"] for c in r.json()["retrieved"]]

    async def eval_set(self, name: str = "main", *, freeze: bool = True) -> tuple[str, dict]:
        """A hand-written set. Returns (set id, {label: case id})."""
        r = await self.client.post("/eval-sets", json={"name": name})
        assert r.status_code == 201, r.text
        set_id = r.json()["id"]
        handbook, runbook = self.documents["handbook.md"], self.documents["runbook.md"]
        wanted = {
            "leave": {
                "question": Q_LEAVE,
                "reference_answer": LEAVE,
                "gold_evidence": [{"document_id": handbook, "passage": LEAVE}],
            },
            "fault": {
                "question": Q_FAULT,
                "reference_answer": FAULT,
                "gold_evidence": [{"document_id": runbook, "passage": FAULT}],
            },
            "hard": {
                "question": Q_HARD,
                "reference_answer": "The coolant pump impeller must be replaced.",
                "gold_evidence": [{"document_id": runbook, "passage": FAULT}],
            },
            "both": {
                "question": Q_BOTH,
                "gold_evidence": [
                    {"document_id": runbook, "passage": CHECK},
                    {"document_id": handbook, "passage": RECEIPTS},
                ],
            },
            "none": {"question": Q_NONE, "unanswerable": True},
        }
        cases = {}
        for label, body in wanted.items():
            r = await self.client.post(f"/eval-sets/{set_id}/cases", json=body)
            assert r.status_code == 201, r.text
            cases[label] = r.json()["id"]
        if freeze:
            assert (await self.client.post(f"/eval-sets/{set_id}/freeze")).status_code == 200
        return set_id, cases

    async def start(self, config_id: str, set_id: str, **params: Any) -> dict:
        body = {"config_id": config_id, "eval_set_id": set_id, "judge": JUDGE} | params
        r = await self.client.post("/eval-runs", json=body)
        assert r.status_code == 202, r.text
        return r.json()

    async def work(self, **ctx: Any) -> list[str]:
        """Run every queued eval-run job once, as the worker would."""
        base = {"pool": self.pool, "storage": self.storage} | ctx
        return [await eval_run_task(base, *args) for args in self.queue.take("eval_run_task")]

    async def work_until_done(self, **ctx: Any) -> tuple[str, int]:
        """Deliver the one queued eval-run job again and again, as the queue does
        after a retry, until it stops asking. Returns (final status, deliveries)."""
        base = {"pool": self.pool, "storage": self.storage} | ctx
        [args] = self.queue.take("eval_run_task")
        for delivery in range(1, 12):
            try:
                return await eval_run_task(base, *args), delivery
            except Retry:
                continue
        raise AssertionError("the job never stopped retrying")

    async def plant(self) -> tuple[str, str, dict[int, str]]:
        """Upload the twelve-fact corpus, build a config that gives the model its
        single best chunk, and write a frozen set with one case per fact.
        Returns (config id, set id, {n: case id})."""
        r = await self.client.post(
            "/documents", files={"file": ("plant.md", PLANT, "text/markdown")}
        )
        assert r.status_code in (200, 201), r.text
        self.documents["plant.md"] = r.json()["id"]
        config_id = await self.config("plant", retriever={"mode": "vector", "top_k": 1})
        r = await self.client.post("/eval-sets", json={"name": "plant"})
        assert r.status_code == 201, r.text
        set_id = r.json()["id"]
        cases = {}
        for n, fact in enumerate(FACTS, start=1):
            body = {
                "question": f"Bay {n}: {fact}",
                "reference_answer": fact,
                "gold_evidence": [{"document_id": self.documents["plant.md"], "passage": fact}],
            }
            r = await self.client.post(f"/eval-sets/{set_id}/cases", json=body)
            assert r.status_code == 201, r.text
            cases[n] = r.json()["id"]
        assert (await self.client.post(f"/eval-sets/{set_id}/freeze")).status_code == 200
        return config_id, set_id, cases

    async def get(self, run_id: str) -> dict:
        r = await self.client.get(f"/eval-runs/{run_id}")
        assert r.status_code == 200, r.text
        return r.json()

    async def run(self, config_id: str, set_id: str, **params: Any) -> dict:
        """Start a run, work it, and return it as the API reports it."""
        started = await self.start(config_id, set_id, **params)
        assert await self.work() == ["succeeded"]
        r = await self.client.get(f"/eval-runs/{started['id']}")
        assert r.status_code == 200, r.text
        return r.json()

    async def results(self, run_id: str) -> dict[str, dict]:
        r = await self.client.get(f"/eval-runs/{run_id}/results", params={"limit": 200})
        assert r.status_code == 200, r.text
        return {row["case_id"]: row for row in r.json()["results"]}

    async def count(self, sql: str, *args: Any) -> int:
        async with workspace_tx(self.pool, self.workspace.id) as conn:
            return int(await conn.fetchval(sql, *args))


def client_for(app: Any, workspace: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
        headers={"Authorization": f"Bearer {workspace.api_key}"},
    )


async def make_lab(pool: Any, workspace: Any, storage: Any) -> Lab:
    lab = Lab(pool, workspace, storage)
    await lab.upload()
    return lab


def rank_of(texts: list[str], sentence: str) -> int | None:
    """1-based rank of the chunk holding `sentence`, None when it was not retrieved."""
    return next((i for i, text in enumerate(texts, start=1) if sentence in text), None)


class CountingLLM(FakeLLM):
    """The offline LLM, counting calls; fails or cancels when told to."""

    def __init__(
        self,
        *,
        fail_on: str | tuple[str, ...] | None = None,
        cancel_at: int | None = None,
        before_call: Callable[[int], Awaitable[None]] | None = None,
    ) -> None:
        super().__init__("fake-llm")
        self.calls = 0
        self.fail_on = (fail_on,) if isinstance(fail_on, str) else fail_on
        self.cancel_at = cancel_at
        self.before_call = before_call

    async def complete(self, system: str, user: str, *, max_tokens: int, temperature: float):
        self.calls += 1
        if self.before_call is not None:
            await self.before_call(self.calls)
        if self.cancel_at is not None and self.calls == self.cancel_at:
            raise asyncio.CancelledError
        if self.fail_on is not None and any(words in user for words in self.fail_on):
            # What a real client raises: upstream detail that must never be stored.
            raise ProviderError("https://api.example.test/v1/chat returned 500: upstream said no")
        return await super().complete(system, user, max_tokens=max_tokens, temperature=temperature)


class BlindEmbedder:
    """Embeds every query to the same vector, so retrieval ignores the question."""

    model = "fake-evalrun"
    dimension = 64

    async def embed(self, texts: list[str]) -> EmbedResult:
        return EmbedResult(vectors=[[1.0] + [0.0] * 63 for _ in texts], tokens=1, cost_usd=0.0)


class CountingJudge(FakeJudge):
    def __init__(self, *, fail_on: str | None = None, error_on: str | None = None) -> None:
        super().__init__("fake")
        self.faithfulness_calls = 0
        self.correctness_calls = 0
        self.fail_on = fail_on
        self.error_on = error_on

    async def faithfulness(self, question, answer, sources) -> JudgeVerdict:
        self.faithfulness_calls += 1
        verdict = await super().faithfulness(question, answer, sources)
        return JudgeVerdict(
            verdict.score, verdict.passed, verdict.reason, 40, 10, 0.002, verdict.error
        )

    async def correctness(self, question, answer, reference_answer) -> JudgeVerdict:
        self.correctness_calls += 1
        if self.fail_on is not None and self.fail_on in question:
            raise ProviderError("judge upstream said no")
        if self.error_on is not None and self.error_on in question:
            return JudgeVerdict(0.0, False, "", 30, 5, 0.001, "reply was not a verdict")
        verdict = await super().correctness(question, answer, reference_answer)
        return JudgeVerdict(
            verdict.score, verdict.passed, verdict.reason, 30, 5, 0.001, verdict.error
        )


async def run_row(pool: Any, workspace_id: UUID, run_id: str) -> dict:
    async with workspace_tx(pool, workspace_id) as conn:
        row = await conn.fetchrow("select * from eval_runs where id = $1", UUID(run_id))
    return dict(row)
