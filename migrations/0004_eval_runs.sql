-- Week 4: eval runs. One run = one config against one frozen eval-set version.

alter table eval_runs
  add column created_at timestamptz not null default now(),
  -- judge spec, ks, evidence-match threshold, concurrency: what the numbers depend on
  add column params_json jsonb not null default '{}',
  add column total_cases int not null default 0,
  add column error text,
  add column job_id uuid references jobs(id) on delete set null;
create index eval_runs_set_idx on eval_runs (eval_set_id, created_at desc);

alter table eval_results
  -- [{rank, chunk_id, document_id, score}] in the order the model saw them. Chunk
  -- text is not copied: chunks are immutable and are re-read when shown.
  add column retrieved_json jsonb not null default '[]',
  add column citations_json jsonb not null default '[]',
  add column refused boolean,
  add column has_valid_citation boolean,
  add column stage_latency_json jsonb not null default '{}',
  add column input_tokens int not null default 0,
  add column output_tokens int not null default 0,
  -- cost_usd is what answering cost; judging is kept apart so cost per query
  -- stays comparable with production.
  add column judge_cost_usd numeric(12, 6) not null default 0,
  -- set when the answer could not be produced; such a case is retried on resume
  add column error text,
  add column created_at timestamptz not null default now();

-- Human verdicts on judged answers, to measure how far the LLM judge can be trusted.
create table judge_labels (
  id uuid primary key default gen_random_uuid(),
  workspace_id uuid not null references workspaces(id) on delete cascade,
  run_id uuid not null,
  case_id uuid not null,
  metric text not null check (metric in ('faithfulness', 'correctness')),
  passed boolean not null,
  note text,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  unique (run_id, case_id, metric),
  foreign key (run_id, case_id) references eval_results (run_id, case_id) on delete cascade
);
alter table judge_labels enable row level security;
create policy tenant_isolation on judge_labels
  using (workspace_id = app_workspace_id()) with check (workspace_id = app_workspace_id());
do $$
begin
  if exists (select 1 from pg_roles where rolname = 'rag_app') then
    grant select, insert, update, delete on judge_labels to rag_app;
  end if;
end $$;

-- Eval spend is logged under its own kinds, so production query cost
-- ('generate', 'embed_query', ...) is never mixed with it.
alter table usage_log drop constraint usage_log_kind_check;
alter table usage_log add constraint usage_log_kind_check check (
  kind in ('embed_index', 'embed_query', 'generate', 'query_transform', 'rerank',
           'eval_generate', 'eval_answer', 'eval_judge')
);

-- One active job per eval run.
create unique index jobs_active_evalrun_uidx on jobs ((payload->>'run_id'))
  where kind = 'eval_run' and status in ('queued', 'running');

-- The sweeper also recovers eval-run jobs.
create or replace function workspaces_with_active_jobs() returns setof uuid
language sql security definer set search_path = public, pg_temp as $$
  select distinct j.workspace_id from public.jobs j
  where j.kind in ('ingest_document', 'generate_eval_cases', 'eval_run')
    and j.status in ('queued', 'running')
$$;
