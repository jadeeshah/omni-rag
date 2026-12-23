-- Omni RAG schema, v0.
-- Run as the owner role. The app connects as rag_app (no BYPASSRLS), so every
-- policy below applies to it. The owner bypasses RLS and is used only for
-- migrations and workspace/API-key bootstrap.

create extension if not exists vector;

create or replace function app_workspace_id() returns uuid
language sql stable as $$
  select nullif(current_setting('app.workspace_id', true), '')::uuid
$$;

create table workspaces (
  id uuid primary key default gen_random_uuid(),
  name text not null,
  owner_id text,
  created_at timestamptz not null default now()
);

create table api_keys (
  id uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references workspaces(id) on delete cascade,
  name text not null default 'default',
  key_hash text not null unique,
  rate_limit_per_min int not null default 60,
  daily_budget_usd numeric(10, 4) not null default 5,
  created_at timestamptz not null default now(),
  revoked_at timestamptz
);

create table documents (
  id uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references workspaces(id) on delete cascade,
  filename text not null,
  source_uri text not null,
  mime_type text not null,
  content_hash text not null,
  size_bytes bigint not null,
  status text not null default 'uploaded'
    check (status in ('uploaded', 'processing', 'ready', 'failed')),
  error text,
  created_at timestamptz not null default now(),
  unique (workspace_id, content_hash)
);

create table parsed_docs (
  id uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references workspaces(id) on delete cascade,
  document_id uuid not null references documents(id) on delete cascade,
  parser_config_hash text not null,
  text text not null,
  layout_json jsonb not null default '{}',
  created_at timestamptz not null default now(),
  unique (document_id, parser_config_hash)
);

create table chunks (
  id uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references workspaces(id) on delete cascade,
  document_id uuid not null references documents(id) on delete cascade,
  parsed_doc_id uuid not null references parsed_docs(id) on delete cascade,
  chunk_config_hash text not null,
  ordinal int not null,
  text text not null,
  metadata_json jsonb not null default '{}',
  token_count int not null,
  tsv tsvector generated always as (to_tsvector('english', text)) stored,
  unique (parsed_doc_id, chunk_config_hash, ordinal)
);
create index chunks_ws_cfg_idx on chunks (workspace_id, chunk_config_hash);
create index chunks_tsv_idx on chunks using gin (tsv);

-- Registry of per-model embedding tables (global, not tenant data).
-- model_key is "<provider>:<model>", so the same name under two providers never collides.
create table embedding_models (
  model_key text primary key,
  dimension int not null,
  table_name text not null unique,
  created_at timestamptz not null default now()
);

create table pipeline_configs (
  id uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references workspaces(id) on delete cascade,
  name text not null,
  spec_json jsonb not null,
  spec_hash text not null,
  created_at timestamptz not null default now(),
  unique (workspace_id, spec_hash)
);

create table indexes (
  id uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references workspaces(id) on delete cascade,
  config_id uuid not null unique references pipeline_configs(id) on delete cascade,
  status text not null default 'pending'
    check (status in ('pending', 'building', 'ready', 'failed')),
  chunk_count int not null default 0,
  built_at timestamptz
);

create table eval_sets (
  id uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references workspaces(id) on delete cascade,
  name text not null,
  version int not null default 1,
  frozen_at timestamptz,
  created_at timestamptz not null default now(),
  unique (workspace_id, name, version)
);

create table eval_cases (
  id uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references workspaces(id) on delete cascade,
  eval_set_id uuid not null references eval_sets(id) on delete cascade,
  question text not null,
  reference_answer text,
  -- list of {document_id, page, passage}; independent of any parser or chunker
  gold_evidence_json jsonb not null default '[]',
  source text not null check (source in ('synthetic', 'human', 'production_trace')),
  reviewed boolean not null default false,
  created_at timestamptz not null default now()
);

create table eval_runs (
  id uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references workspaces(id) on delete cascade,
  config_id uuid not null references pipeline_configs(id) on delete cascade,
  eval_set_id uuid not null references eval_sets(id) on delete cascade,
  status text not null default 'queued'
    check (status in ('queued', 'running', 'succeeded', 'failed')),
  started_at timestamptz,
  finished_at timestamptz,
  summary_json jsonb
);

create table eval_results (
  run_id uuid not null references eval_runs(id) on delete cascade,
  case_id uuid not null references eval_cases(id) on delete cascade,
  workspace_id uuid not null references workspaces(id) on delete cascade,
  retrieved_chunk_ids uuid[] not null default '{}',
  answer text,
  scores_json jsonb not null default '{}',
  latency_ms int,
  cost_usd numeric(12, 6),
  primary key (run_id, case_id)
);

create table deployments (
  id uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references workspaces(id) on delete cascade,
  config_id uuid not null references pipeline_configs(id) on delete cascade,
  promoted_at timestamptz not null default now(),
  promoted_by text
);

create table query_logs (
  id uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references workspaces(id) on delete cascade,
  deployment_id uuid references deployments(id) on delete set null,
  config_id uuid not null references pipeline_configs(id) on delete cascade,
  question text not null,
  answer text not null,
  chunk_ids uuid[] not null default '{}',
  latency_ms int not null,
  cost_usd numeric(12, 6) not null default 0,
  trace_id text not null,
  trace_json jsonb not null default '{}',
  created_at timestamptz not null default now()
);

create table feedback (
  id uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references workspaces(id) on delete cascade,
  query_log_id uuid not null references query_logs(id) on delete cascade,
  rating int,
  corrected_answer text,
  corrected_evidence_json jsonb,
  note text,
  created_at timestamptz not null default now()
);

create table jobs (
  id uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references workspaces(id) on delete cascade,
  kind text not null,
  payload jsonb not null default '{}',
  status text not null default 'queued'
    check (status in ('queued', 'running', 'succeeded', 'failed')),
  attempts int not null default 0,
  max_attempts int not null default 3,
  error text,
  created_at timestamptz not null default now(),
  started_at timestamptz,
  finished_at timestamptz
);
-- At most one active ingest job per (document, config): a second index build
-- cannot queue duplicate work.
create unique index jobs_active_ingest_uidx
  on jobs ((payload->>'document_id'), (payload->>'config_id'))
  where kind = 'ingest_document' and status in ('queued', 'running');

-- Every model call that costs money, so indexing and query cost can be
-- reported per config.
create table usage_log (
  id uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references workspaces(id) on delete cascade,
  kind text not null check (kind in ('embed_index', 'embed_query', 'generate')),
  model text not null,
  tokens int not null default 0,
  cost_usd numeric(12, 6) not null default 0,
  config_id uuid references pipeline_configs(id) on delete set null,
  document_id uuid references documents(id) on delete set null,
  created_at timestamptz not null default now()
);

-- Row-level security: one policy per tenant table.
alter table workspaces enable row level security;
create policy tenant_isolation on workspaces
  using (id = app_workspace_id()) with check (id = app_workspace_id());

do $$
declare t text;
begin
  foreach t in array array[
    'api_keys', 'documents', 'parsed_docs', 'chunks', 'pipeline_configs', 'indexes',
    'eval_sets', 'eval_cases', 'eval_runs', 'eval_results', 'deployments',
    'query_logs', 'feedback', 'jobs', 'usage_log'
  ] loop
    execute format('alter table %I enable row level security', t);
    execute format(
      'create policy tenant_isolation on %I using (workspace_id = app_workspace_id()) '
      'with check (workspace_id = app_workspace_id())', t);
  end loop;
end $$;

-- API-key lookup happens before the workspace is known, so it runs as owner.
-- search_path: pg_catalog is searched first implicitly and pg_temp is pinned last,
-- so a caller's temp table cannot shadow the tables a definer function reads.
create or replace function auth_lookup_key(p_key_hash text)
returns table (key_id uuid, workspace_id uuid, rate_limit_per_min int, daily_budget_usd numeric)
language sql security definer set search_path = public, pg_temp as $$
  select k.id, k.workspace_id, k.rate_limit_per_min, k.daily_budget_usd
  from api_keys k
  where k.key_hash = p_key_hash and k.revoked_at is null
$$;

-- One embeddings table per model: fixed dimension, own HNSW index, own policy.
-- p_key is "<provider>:<model>". The app only passes keys built from a
-- validated spec (allow-listed models) and a dimension from server-side
-- embedder code, never from a request. The table name ends in a hash of the
-- key, so distinct keys can never share a table or produce an empty name.
create or replace function ensure_embedding_table(p_key text, p_dim int)
returns text
language plpgsql security definer set search_path = public, pg_temp as $$
declare
  v_table text;
  v_slug text;
  v_existing_dim int;
begin
  select table_name, dimension into v_table, v_existing_dim
  from embedding_models where model_key = p_key;
  if found then
    if v_existing_dim <> p_dim then
      raise exception 'embedding model % is registered with dimension %, not %',
        p_key, v_existing_dim, p_dim;
    end if;
    return v_table;
  end if;

  if p_key !~ '^[a-z][a-z-]*:[A-Za-z0-9][A-Za-z0-9._/-]*$' or length(p_key) > 200 then
    raise exception 'invalid embedding model key %', p_key;
  end if;
  if p_dim < 1 or p_dim > 16000 then
    raise exception 'invalid embedding dimension %', p_dim;
  end if;
  v_slug := left(trim(both '_' from regexp_replace(lower(p_key), '[^a-z0-9]+', '_', 'g')), 40);
  v_table := 'embeddings_' || v_slug || '_' || left(md5(p_key), 8);

  execute format(
    'create table %I ('
    '  chunk_id uuid primary key references chunks(id) on delete cascade,'
    '  workspace_id uuid not null references workspaces(id) on delete cascade,'
    '  embedding vector(%s) not null)', v_table, p_dim);
  execute format('create index on %I (workspace_id)', v_table);
  -- pgvector HNSW supports at most 2000 dimensions; larger models scan exactly.
  if p_dim <= 2000 then
    execute format('create index on %I using hnsw (embedding vector_cosine_ops)', v_table);
  end if;
  execute format('alter table %I enable row level security', v_table);
  execute format(
    'create policy tenant_isolation on %I using (workspace_id = app_workspace_id()) '
    'with check (workspace_id = app_workspace_id())', v_table);
  if exists (select 1 from pg_roles where rolname = 'rag_app') then
    execute format('grant select, insert, update, delete on %I to rag_app', v_table);
  end if;
  insert into embedding_models (model_key, dimension, table_name)
    values (p_key, p_dim, v_table);
  return v_table;
end $$;

-- The sweeper needs to know which workspaces have unfinished ingest jobs; it
-- returns ids only, and each workspace is then swept inside its own scope.
create or replace function workspaces_with_active_jobs() returns setof uuid
language sql security definer set search_path = public, pg_temp as $$
  select distinct j.workspace_id from public.jobs j
  where j.kind = 'ingest_document' and j.status in ('queued', 'running')
$$;

do $$
begin
  if exists (select 1 from pg_roles where rolname = 'rag_app') then
    grant usage on schema public to rag_app;
    grant select, insert, update, delete on all tables in schema public to rag_app;
    revoke insert, update, delete on embedding_models from rag_app;
    -- Created by the migration runner before this file runs; the app has no use for it.
    if to_regclass('public.schema_migrations') is not null then
      revoke all on schema_migrations from rag_app;
    end if;
    grant execute on function auth_lookup_key(text) to rag_app;
    grant execute on function ensure_embedding_table(text, int) to rag_app;
    grant execute on function workspaces_with_active_jobs() to rag_app;
  end if;
end $$;
revoke execute on function auth_lookup_key(text) from public;
revoke execute on function ensure_embedding_table(text, int) from public;
revoke execute on function workspaces_with_active_jobs() from public;
