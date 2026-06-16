from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Dict, Iterable, Mapping, Protocol
from zoneinfo import ZoneInfo

BOGOTA_TZ = ZoneInfo("America/Bogota")


class MemoryStoreReader(Protocol):
    def get_history(self, user_id: str, limit: int = 50) -> list[Mapping[str, str]]: ...

PROGRESS_EVENT_PREFIX = "progress_event:"
VALID_PROGRESS_EVENTS = {
    "nutrition_logged": "nutrition_logged_count",
    "exercise_logged": "exercise_logged_count",
    "meditation_completed": "meditation_completed_count",
    "planning_created": "planning_created_count",
}


@dataclass(frozen=True)
class MunayProgressDaily:
    user_id: str
    date_yyyy_mm_dd: str
    nutrition_logged_count: int
    exercise_logged_count: int
    meditation_completed_count: int
    planning_created_count: int
    total_actions_count: int

    def to_dict(self) -> Dict[str, int | str]:
        return {
            "user_id": self.user_id,
            "date_yyyy_mm_dd": self.date_yyyy_mm_dd,
            "nutrition_logged_count": self.nutrition_logged_count,
            "exercise_logged_count": self.exercise_logged_count,
            "meditation_completed_count": self.meditation_completed_count,
            "planning_created_count": self.planning_created_count,
            "total_actions_count": self.total_actions_count,
        }


def _parse_timestamp(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=BOGOTA_TZ)
    return parsed


def _iter_daily_progress_events(
    history: Iterable[Mapping[str, str]],
    *,
    target_date: date,
) -> Iterable[str]:
    for item in history:
        if item.get("module") != "assistant":
            continue
        message = item.get("message", "")
        if not message.startswith(PROGRESS_EVENT_PREFIX):
            continue
        event_name = message[len(PROGRESS_EVENT_PREFIX) :]
        if event_name not in VALID_PROGRESS_EVENTS:
            continue

        timestamp_raw = item.get("timestamp")
        if not timestamp_raw:
            continue
        timestamp = _parse_timestamp(timestamp_raw)
        if timestamp is None:
            continue
        if timestamp.astimezone(BOGOTA_TZ).date() != target_date:
            continue

        yield event_name


def build_munay_progress_daily(
    *,
    user_id: str,
    target_date: date,
    history: Iterable[Mapping[str, str]],
) -> MunayProgressDaily:
    counters = {field_name: 0 for field_name in VALID_PROGRESS_EVENTS.values()}

    for event_name in _iter_daily_progress_events(history, target_date=target_date):
        counters[VALID_PROGRESS_EVENTS[event_name]] += 1

    total_actions_count = sum(counters.values())
    return MunayProgressDaily(
        user_id=user_id,
        date_yyyy_mm_dd=target_date.isoformat(),
        nutrition_logged_count=counters["nutrition_logged_count"],
        exercise_logged_count=counters["exercise_logged_count"],
        meditation_completed_count=counters["meditation_completed_count"],
        planning_created_count=counters["planning_created_count"],
        total_actions_count=total_actions_count,
    )


def get_progress_daily_for_user(
    *,
    memory_store: MemoryStoreReader,
    user_id: str,
    target_date: date,
    history_limit: int = 5000,
) -> MunayProgressDaily:
    history = memory_store.get_history(user_id, limit=history_limit)
    return build_munay_progress_daily(user_id=user_id, target_date=target_date, history=history)
