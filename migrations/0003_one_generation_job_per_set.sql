-- One active generation job per eval set. Two jobs running at once would each
-- plan their passages and check for duplicate questions on their own.

-- Any set that already has several active jobs keeps the newest; the index
-- could not be built otherwise.
update jobs j set status = 'failed', finished_at = now(),
  error = 'superseded: another generation job is active for this eval set'
where j.kind = 'generate_eval_cases' and j.status in ('queued', 'running')
  and exists (
    select 1 from jobs newer
    where newer.kind = 'generate_eval_cases' and newer.status in ('queued', 'running')
      and newer.workspace_id = j.workspace_id
      and newer.payload->>'eval_set_id' = j.payload->>'eval_set_id'
      and (newer.created_at, newer.id) > (j.created_at, j.id)
  );

create unique index jobs_active_evalgen_uidx on jobs ((payload->>'eval_set_id'))
  where kind = 'generate_eval_cases' and status in ('queued', 'running');
