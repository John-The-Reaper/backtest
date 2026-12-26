"""Provider-independent news models."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, field_validator


class NewsArticle(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    article_id: str
    headline: str
    summary: str = ""
    author: str | None = None
    created_at: datetime
    updated_at: datetime
    url: str | None = None
    content: str | None = None
    symbols: tuple[str, ...] = ()
    source: str

    @field_validator("created_at", "updated_at", mode="before")
    @classmethod
    def normalize_news_time(cls, value: datetime | str) -> datetime:
        parsed = value if isinstance(value, datetime) else datetime.fromisoformat(value)
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC)

    @field_validator("symbols", mode="before")
    @classmethod
    def normalize_symbols(cls, value: list[str] | tuple[str, ...]) -> tuple[str, ...]:
        return tuple(dict.fromkeys(symbol.strip().upper() for symbol in value if symbol.strip()))
