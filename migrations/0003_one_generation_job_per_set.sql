-- One active generation job per eval set. Two jobs running at once would each
-- plan their passages and check for duplicate questions on their own.

-- Any set that already has several active jobs keeps one; the index could not
-- be built otherwise. A job that is already running is kept in preference to
-- one still queued (it has progress to lose); among jobs of the same status the
-- newest is kept.
update jobs j set status = 'failed', finished_at = now(),
  error = 'superseded: another generation job is active for this eval set'
where j.kind = 'generate_eval_cases' and j.status in ('queued', 'running')
  and j.id <> (
    select keep.id from jobs keep
    where keep.kind = 'generate_eval_cases' and keep.status in ('queued', 'running')
      and keep.workspace_id = j.workspace_id
      and keep.payload->>'eval_set_id' = j.payload->>'eval_set_id'
    order by (keep.status = 'running') desc, keep.created_at desc, keep.id desc
    limit 1
  );

create unique index jobs_active_evalgen_uidx on jobs ((payload->>'eval_set_id'))
  where kind = 'generate_eval_cases' and status in ('queued', 'running');
