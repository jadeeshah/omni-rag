# Omni RAG

A RAG tuning lab. Ingest a corpus, describe a pipeline as a versioned config
(parser, chunker, embedder, vector store, retriever, generator), measure configs against one
eval set, and promote the winner to a production endpoint.

**Status: weeks 1-4 of 6.** Built so far: multi-tenant foundations, ingestion,
vector, keyword and hybrid retrieval, reranking, query rewrite, answers with
citations and tracing, eval-set generation with review, and eval runs with
metrics, confidence intervals, run comparison and a per-case diff. Not built
yet: the control panel, deployments and the production endpoint, feedback,
rate limits and the CI eval gate.

## What works today

- **Tenancy.** Every table carries `workspace_id` with row-level security. The
  app connects as a non-superuser role and sets the workspace per transaction
  (`omni_rag.db.workspace_tx`). API keys are stored hashed.
- **Configs.** A pipeline spec is immutable and hashed per stage, so two
  configs that share a parser and chunker reuse the same chunks.
- **Ingestion.** Upload is idempotent on content hash. An index build queues
  one job per (document, config); each job parses, chunks and embeds, skips
  work that already exists, and retries up to three times before failing alone.
- **Parsers.** PDF via `pypdf` or `docling` (optional extra); Markdown, plain
  text and HTML directly.
- **Chunkers.** `fixed`, `recursive`, `structure` (never crosses a heading).
  Every chunk is an exact slice of the parsed text with page numbers and a
  heading path.
- **Embeddings.** OpenAI or local models behind one interface. Indexing cost
  is logged per document and config.
- **Vector stores.** The store is a config stage: `pgvector` (default) or
  `qdrant`. Postgres stays the system of record for chunk text and metadata; a
  store holds only vectors and the ids needed to filter. Two configs that
  differ only in their store share parsed docs and chunks.
- **Retrieval.** `vector`, `keyword` (Postgres full-text) or `hybrid`, which
  fuses the two with reciprocal rank fusion weighted by `alpha`. Keyword search
  always runs in Postgres, whichever vector store the config uses.
- **Query transform and reranking.** Optional query rewrite or HyDE before
  retrieval, and an optional reranker (local cross-encoder or Cohere) after it.
- **Query.** `answer(question, config)` generates with numbered citations,
  flags answers with no valid citation, and refuses when the documents lack the
  answer. Each stage is a span in the trace, with its cost and latency.
- **Eval sets.** Passages are sampled independently of any chunker; an LLM
  writes paraphrased questions; gold evidence is stored as quoted passages, not
  chunk ids. Cases are reviewed (accept, edit, reject), sets are frozen, and a
  new version copies the accepted cases.

- **Eval runs.** A run puts one config through one frozen eval-set version
  using the same `answer()` as production. Per case it records retrieval
  scores (recall@k, hit@k, nDCG@k, MRR, coverage@k) from the gold passages,
  LLM-judged faithfulness and correctness, refusal accuracy on unanswerable
  cases, latency and cost. Every aggregate has a 95% bootstrap interval, and
  says how many cases it is missing and why. A k larger than the number of
  chunks the model is given is dropped rather than reported; `pool_recall@k`
  scores the list a reranker chose from. Cases whose answer failed cannot
  flatter a config: `failure_rate`, `faithfulness_strict` and
  `correctness_strict` count them, and a run with too many of them
  (`max_failed_share`, 5% by default) ends failed and can be retried.
  `compare` gives paired differences against a baseline run, labelled better,
  worse or no measurable change; a metric with a value in only one of the two
  runs for some case is labelled not comparable, with the dropped pairs
  counted. Runs are comparable only on the same eval set version, documents,
  evidence-match threshold and judge (`allow_mismatch=true` compares anyway
  and flags it); a run stops if the corpus changes under it. `diff` lists the
  cases that flipped, including answers that were lost. Human labels on judged
  answers give a judge-agreement figure. Eval spend is logged apart from
  production query spend.

## Run it locally

```bash
docker compose up -d            # Postgres with pgvector, Redis
cp .env.example .env
uv sync
uv run omnirag migrate
uv run omnirag create-workspace demo     # prints the API key once
uv run omnirag serve                     # API on :8000
uv run arq omni_rag.worker.settings.WorkerSettings   # worker, second terminal
```

```bash
KEY=orag_...
curl -H "Authorization: Bearer $KEY" -F "file=@handbook.pdf" localhost:8000/documents
curl -H "Authorization: Bearer $KEY" -H "content-type: application/json" \
  -d '{"name": "baseline", "spec": {}}' localhost:8000/configs
curl -H "Authorization: Bearer $KEY" -X POST localhost:8000/configs/<id>/index
curl -H "Authorization: Bearer $KEY" localhost:8000/configs/<id>/index
curl -H "Authorization: Bearer $KEY" -H "content-type: application/json" \
  -d '{"question": "How many days of leave?"}' localhost:8000/configs/<id>/query
```

The default spec uses OpenAI for embeddings and generation and needs
`OPENAI_API_KEY`. To run with no keys and no network, set
`ENABLE_FAKE_PROVIDERS=true` (already set in `.env.example`; keep it off in
production) and use the offline providers:

```json
{
  "chunker": {"name": "structure", "size": 256, "overlap": 32, "tokenizer": "approx"},
  "embedder": {"provider": "fake", "model": "fake-64"},
  "generator": {"provider": "fake", "model": "fake"}
}
```

## Config spec

| Stage | Options today |
| --- | --- |
| `parser.name` | `pypdf`, `docling` |
| `chunker` | `name`: `fixed`, `recursive`, `structure`; `size`, `overlap` in tokens; `tokenizer`: `cl100k_base`, `approx` |
| `embedder` | `provider`: `openai`, `sentence-transformers`, `fake`; `model` |
| `vector_store.name` | `pgvector`, `qdrant` |
| `query.mode` | `none`, `rewrite`, `hyde` |
| `retriever` | `mode`: `vector`, `keyword`, `hybrid`; `top_k`; `alpha` (1.0 = vector only); `candidate_pool` |
| `reranker` (optional) | `provider`: `sentence-transformers`, `cohere`, `fake`; `model`; `top_n` |
| `generator` | `provider`: `openai`, `anthropic`, `fake`; `model`, `prompt_id`, `max_tokens`, `temperature` |

The tokenizer is part of the config hash. `cl100k_base` needs tiktoken to
download its vocabulary once; there is no silent fallback to `approx`, because
the two put chunk boundaries in different places.

## Vector stores

Every store implements one small contract (`omni_rag.types.VectorStore`), and
one test suite (`tests/test_vectorstores.py`) runs against all of them.

- **pgvector** keeps vectors in the application database, one table per
  embedding model. Tenant isolation is row-level security, enforced by
  Postgres.
- **Qdrant** needs the `qdrant` extra and `QDRANT_URL`. One collection per
  embedding model, shared by all workspaces. Tenant isolation is an
  application-side `workspace_id` filter that every read and delete goes
  through, not a database guarantee. Retrieval then reads the chunks from
  Postgres under row-level security, so an id from another workspace would
  resolve to nothing.

Qdrant has only been exercised in the client's embedded in-memory mode
(`QDRANT_LOCATION=:memory:`), not against a Qdrant server. Payload indexes
are created on a server but do nothing in embedded mode, so that path is
untested.

Deleting a document removes its vectors from external stores first, then the
row, then the stored file. If a store cannot be reached the delete fails with
503 and the document stays.

## Tests

```bash
uv run pytest        # needs Postgres with pgvector on localhost:5432
uv run ruff check src tests && uv run mypy
```

Tests run against a real Postgres as the app role, so row-level security is
exercised, and use the offline providers, so they need no API keys.

## Layout

```
migrations/            SQL schema, RLS policies, per-model embedding tables
src/omni_rag/
  config_spec.py       pipeline spec and per-stage hashes
  types.py             contracts every stage implements
  db.py                pool and workspace-scoped transactions
  api/                 FastAPI routes
  ingest.py, jobs.py   idempotent ingestion steps and the job table
  worker/              arq worker and enqueue
  parsers/ chunkers/ embedders/ vectorstores/ retrieval/ rerank/ generation/
  query_transform.py   query rewrite and HyDE
  evalsets/            passage sampling, question generation, evidence checks
  evals/               evidence matching, metrics, bootstrap statistics, judges, runner
  pipeline.py          answer()
  tracing.py           spans, optional Langfuse export
```
