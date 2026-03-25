"""CRUD operations for voice profiles with pgvector similarity search."""

from __future__ import annotations

import numpy as np
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from vocal_id_gatekeeper.config import settings
from vocal_id_gatekeeper.db.models import AuthLog, VoiceProfile


async def count_active_profiles(session: AsyncSession) -> int:
    result = await session.execute(
        select(func.count()).where(VoiceProfile.is_active.is_(True))
    )
    return result.scalar_one()


async def add_profile(
    session: AsyncSession,
    label: str,
    embedding: np.ndarray,
    audio_hash: str,
) -> VoiceProfile:
    count = await count_active_profiles(session)
    if count >= settings.max_voice_profiles:
        raise ValueError(
            f"Maximum of {settings.max_voice_profiles} voice profiles reached. "
            "Delete an existing profile before adding a new one."
        )

    profile = VoiceProfile(
        label=label,
        embedding=embedding.tolist(),
        audio_hash=audio_hash,
    )
    session.add(profile)
    await session.commit()
    await session.refresh(profile)
    return profile


async def get_all_active_profiles(session: AsyncSession) -> list[VoiceProfile]:
    result = await session.execute(
        select(VoiceProfile).where(VoiceProfile.is_active.is_(True)).order_by(VoiceProfile.created_at)
    )
    return list(result.scalars().all())


async def get_profile_by_id(session: AsyncSession, profile_id: int) -> VoiceProfile | None:
    result = await session.execute(
        select(VoiceProfile).where(VoiceProfile.id == profile_id)
    )
    return result.scalar_one_or_none()


async def delete_profile(session: AsyncSession, profile_id: int) -> bool:
    result = await session.execute(
        delete(VoiceProfile).where(VoiceProfile.id == profile_id)
    )
    await session.commit()
    return result.rowcount > 0


async def find_nearest_profile(
    session: AsyncSession,
    query_embedding: np.ndarray,
) -> tuple[VoiceProfile | None, float]:
    """Find the closest active profile by cosine distance.

    Returns (profile, cosine_distance). Lower distance = more similar.
    cosine_distance = 1 - cosine_similarity.
    """
    query_vec = query_embedding.tolist()
    result = await session.execute(
        select(
            VoiceProfile,
            VoiceProfile.embedding.cosine_distance(query_vec).label("distance"),
        )
        .where(VoiceProfile.is_active.is_(True))
        .order_by("distance")
        .limit(1)
    )
    row = result.first()
    if row is None:
        return None, 1.0
    return row[0], float(row[1])


async def log_auth_attempt(
    session: AsyncSession,
    matched_profile_id: int | None,
    similarity_score: float | None,
    granted: bool,
) -> AuthLog:
    log = AuthLog(
        matched_profile_id=matched_profile_id,
        similarity_score=similarity_score,
        granted=granted,
    )
    session.add(log)
    await session.commit()
    return log
