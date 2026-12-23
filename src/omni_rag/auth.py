"""API keys: shown once at creation, stored only as a sha256 hash."""

import hashlib
import secrets
from dataclasses import dataclass
from decimal import Decimal
from uuid import UUID

import asyncpg

KEY_PREFIX = "orag_"


@dataclass(frozen=True)
class AuthContext:
    workspace_id: UUID
    key_id: UUID
    rate_limit_per_min: int
    daily_budget_usd: Decimal


def generate_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(32)


def hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode()).hexdigest()


async def authenticate(pool: asyncpg.Pool, raw_key: str) -> AuthContext | None:
    """Resolve a raw key to its workspace, or None if unknown or revoked."""
    if not raw_key.startswith(KEY_PREFIX):
        return None
    async with pool.acquire() as conn:
        row = await conn.fetchrow("select * from auth_lookup_key($1)", hash_key(raw_key))
    if row is None:
        return None
    return AuthContext(
        workspace_id=row["workspace_id"],
        key_id=row["key_id"],
        rate_limit_per_min=row["rate_limit_per_min"],
        daily_budget_usd=row["daily_budget_usd"],
    )
