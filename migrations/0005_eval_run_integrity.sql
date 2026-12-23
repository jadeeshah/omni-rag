-- Eval-run integrity: what a run measured against, what the reranker chose
-- from, and labels that cannot point across workspaces.

alter table eval_runs
  -- What was indexed when the run started: a hash over the workspace's documents
  -- and their content hashes, the config's chunk hash, embedder and vector store,
  -- plus the counts it was made from. Two runs are comparable only when it matches.
  add column corpus_json jsonb;

alter table eval_results
  -- The list retrieval returned before reranking (same shape as retrieved_json);
  -- equal to retrieved_json when the config has no reranker.
  add column candidates_json jsonb not null default '[]';

-- A label must belong to the workspace of the result it labels. The old key
-- (run_id, case_id) let a row in one workspace reference another's result.
alter table eval_results
  add constraint eval_results_workspace_run_case_key unique (workspace_id, run_id, case_id);

do $$
declare c text;
begin
  for c in
    select conname from pg_constraint
    where conrelid = 'judge_labels'::regclass and contype = 'f'
      and confrelid = 'eval_results'::regclass
  loop
    execute format('alter table judge_labels drop constraint %I', c);
  end loop;
end $$;

-- Rows that already point across workspaces (none can exist through the API)
-- would block the new key; they are not valid labels.
delete from judge_labels l
where not exists (
  select 1 from eval_results r
  where r.workspace_id = l.workspace_id and r.run_id = l.run_id and r.case_id = l.case_id
);

alter table judge_labels
  add constraint judge_labels_result_fkey
  foreign key (workspace_id, run_id, case_id)
  references eval_results (workspace_id, run_id, case_id) on delete cascade;
