-- Week 3: review workflow for eval cases, and usage kinds for the new stages.

alter table eval_cases
  add column review_status text not null default 'pending'
    check (review_status in ('pending', 'accepted', 'rejected')),
  -- how the case was produced: generator model, source passage overlap, edits
  add column metadata_json jsonb not null default '{}';
update eval_cases set review_status = 'accepted' where reviewed;
alter table eval_cases drop column reviewed;
create index eval_cases_set_status_idx on eval_cases (eval_set_id, review_status);

alter table usage_log drop constraint usage_log_kind_check;
alter table usage_log add constraint usage_log_kind_check check (
  kind in ('embed_index', 'embed_query', 'generate', 'query_transform', 'rerank', 'eval_generate')
);

-- The sweeper also recovers eval-generation jobs whose worker died.
create or replace function workspaces_with_active_jobs() returns setof uuid
language sql security definer set search_path = public, pg_temp as $$
  select distinct j.workspace_id from public.jobs j
  where j.kind in ('ingest_document', 'generate_eval_cases') and j.status in ('queued', 'running')
$$;
