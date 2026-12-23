"""Row-level security: the app role sees only the workspace set for the transaction."""

import asyncpg
import pytest

from omni_rag.db import workspace_tx


async def _add_doc(pool: asyncpg.Pool, ws_id, name: str) -> None:
    async with workspace_tx(pool, ws_id) as conn:
        await conn.execute(
            "insert into documents (workspace_id, filename, source_uri, mime_type, content_hash,"
            " size_bytes) values ($1, $2, 'local://x', 'text/plain', $2, 1)",
            ws_id,
            name,
        )


async def test_workspace_cannot_read_another_workspaces_rows(pool, make_workspace):
    a, b = await make_workspace(), await make_workspace()
    await _add_doc(pool, a.id, "a-doc")
    await _add_doc(pool, b.id, "b-doc")
    async with workspace_tx(pool, a.id) as conn:
        names = [r["filename"] for r in await conn.fetch("select filename from documents")]
    assert names == ["a-doc"]


async def test_no_workspace_set_sees_nothing(pool, workspace):
    await _add_doc(pool, workspace.id, "doc")
    async with pool.acquire() as conn:
        assert await conn.fetchval("select count(*) from documents") == 0
        assert await conn.fetchval("select count(*) from workspaces") == 0


async def test_cannot_write_into_another_workspace(pool, make_workspace):
    a, b = await make_workspace(), await make_workspace()
    with pytest.raises(asyncpg.InsufficientPrivilegeError):
        async with workspace_tx(pool, a.id) as conn:
            await conn.execute(
                "insert into documents (workspace_id, filename, source_uri, mime_type,"
                " content_hash, size_bytes) values ($1, 'x', 'local://x', 'text/plain', 'h', 1)",
                b.id,
            )


async def test_setting_does_not_leak_across_pooled_connections(pool, workspace):
    await _add_doc(pool, workspace.id, "doc")
    async with workspace_tx(pool, workspace.id) as conn:
        assert await conn.fetchval("select count(*) from documents") == 1
    # Same pool, after the transaction ended: the setting must be gone.
    for _ in range(5):
        async with pool.acquire() as conn:
            assert await conn.fetchval("select count(*) from documents") == 0


async def _add_chunk_with_vector(pool: asyncpg.Pool, ws_id, table: str) -> None:
    async with workspace_tx(pool, ws_id) as conn:
        doc_id = await conn.fetchval(
            "insert into documents (workspace_id, filename, source_uri, mime_type, content_hash,"
            " size_bytes) values ($1, 'v-doc', 'local://x', 'text/plain', 'v-hash', 1)"
            " returning id",
            ws_id,
        )
        parsed_id = await conn.fetchval(
            "insert into parsed_docs (workspace_id, document_id, parser_config_hash, text)"
            " values ($1, $2, 'p', 'hello') returning id",
            ws_id,
            doc_id,
        )
        chunk_id = await conn.fetchval(
            "insert into chunks (workspace_id, document_id, parsed_doc_id, chunk_config_hash,"
            " ordinal, text, token_count) values ($1, $2, $3, 'c', 0, 'hello', 1) returning id",
            ws_id,
            doc_id,
            parsed_id,
        )
        await conn.execute(
            f"insert into {table} (chunk_id, workspace_id, embedding) values ($1, $2, $3)",
            chunk_id,
            ws_id,
            [0.1, 0.2, 0.3],
        )


async def test_embedding_rows_are_tenant_isolated(pool, make_workspace):
    a, b = await make_workspace(), await make_workspace()
    async with workspace_tx(pool, a.id) as conn:
        table = await conn.fetchval("select ensure_embedding_table('fake:fake-iso', 3)")
    await _add_chunk_with_vector(pool, a.id, table)
    async with workspace_tx(pool, a.id) as conn:
        assert await conn.fetchval(f"select count(*) from {table}") == 1
    async with workspace_tx(pool, b.id) as conn:
        assert await conn.fetchval(f"select count(*) from {table}") == 0
    async with pool.acquire() as conn:
        assert await conn.fetchval(f"select count(*) from {table}") == 0


async def test_embedding_table_is_stable_per_key_and_dimension_is_fixed(pool, workspace):
    async with workspace_tx(pool, workspace.id) as conn:
        table = await conn.fetchval("select ensure_embedding_table('fake:fake-dim', 3)")
        again = await conn.fetchval("select ensure_embedding_table('fake:fake-dim', 3)")
    assert table == again and table.startswith("embeddings_fake_fake_dim_")
    with pytest.raises(asyncpg.RaiseError, match="registered with dimension 3"):
        async with workspace_tx(pool, workspace.id) as conn:
            await conn.fetchval("select ensure_embedding_table('fake:fake-dim', 4)")


async def test_keys_that_slug_alike_get_distinct_tables(pool, workspace):
    """`m-x` and `m_x` reduce to the same slug; the hash suffix keeps them apart."""
    async with workspace_tx(pool, workspace.id) as conn:
        t1 = await conn.fetchval("select ensure_embedding_table('sentence-transformers:m-x', 3)")
        t2 = await conn.fetchval("select ensure_embedding_table('sentence-transformers:m_x', 3)")
        t3 = await conn.fetchval("select ensure_embedding_table('sentence-transformers:m/x', 3)")
    assert len({t1, t2, t3}) == 3
    assert all(t.startswith("embeddings_sentence_transformers_m_x_") for t in (t1, t2, t3))


async def test_same_model_name_under_two_providers_gets_two_tables(pool, workspace):
    async with workspace_tx(pool, workspace.id) as conn:
        # Different dimensions too: one provider's registration cannot block the other's.
        t1 = await conn.fetchval("select ensure_embedding_table('openai:shared-name', 8)")
        t2 = await conn.fetchval("select ensure_embedding_table('fake:shared-name', 4)")
    assert t1 != t2


@pytest.mark.parametrize("key", ["!!!", "fake:!!!", "no-provider", ":model", "fake:", "a:b c"])
async def test_malformed_model_keys_are_rejected_by_the_database(pool, workspace, key):
    with pytest.raises(asyncpg.RaiseError, match="invalid embedding model key"):
        async with workspace_tx(pool, workspace.id) as conn:
            await conn.fetchval("select ensure_embedding_table($1, 3)", key)


async def test_temp_table_cannot_hijack_api_key_lookup(pool, workspace):
    """The definer function must read the real api_keys even if the caller shadows it."""
    async with pool.acquire() as conn, conn.transaction():
        await conn.execute(
            "create temp table api_keys (id uuid, workspace_id uuid, key_hash text,"
            " rate_limit_per_min int, daily_budget_usd numeric, revoked_at timestamptz)"
            " on commit drop"
        )
        await conn.execute(
            "insert into api_keys values (gen_random_uuid(), $1, 'forged', 1, 1, null)",
            workspace.id,
        )
        assert await conn.fetch("select * from auth_lookup_key('forged')") == []


async def test_app_role_cannot_touch_migration_bookkeeping_or_the_registry(pool):
    async with pool.acquire() as conn:
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await conn.execute("delete from schema_migrations")
        with pytest.raises(asyncpg.InsufficientPrivilegeError):
            await conn.execute(
                "insert into embedding_models (model_key, dimension, table_name)"
                " values ('fake:x', 3, 'documents')"
            )


async def test_one_active_ingest_job_per_document_and_config(pool, workspace):
    insert = (
        "insert into jobs (workspace_id, kind, payload, status) values ($1, 'ingest_document',"
        ' \'{"document_id": "d1", "config_id": "c1"}\'::jsonb, $2)'
    )
    async with workspace_tx(pool, workspace.id) as conn:
        await conn.execute(insert, workspace.id, "succeeded")
        await conn.execute(insert, workspace.id, "queued")
    with pytest.raises(asyncpg.UniqueViolationError):
        async with workspace_tx(pool, workspace.id) as conn:
            await conn.execute(insert, workspace.id, "running")


async def test_app_role_is_not_superuser_and_cannot_bypass_rls(pool):
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "select rolsuper, rolbypassrls from pg_roles where rolname = current_user"
        )
    assert row["rolsuper"] is False and row["rolbypassrls"] is False
