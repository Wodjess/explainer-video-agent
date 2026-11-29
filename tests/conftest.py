from __future__ import annotations

import fakeredis
import pytest

from app.store import JobStore


@pytest.fixture
async def store() -> JobStore:
    s = JobStore.__new__(JobStore)
    s.redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    yield s
    await s.redis.flushall()
    await s.redis.aclose()
