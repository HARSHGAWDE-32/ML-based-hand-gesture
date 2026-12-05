from collections import deque
from dataclasses import dataclass
from datetime import datetime
from threading import Lock


@dataclass(frozen=True, slots=True)
class LiveEvent:
    name: str
    timestamp: datetime
    detail: str


class LiveEventLog:
    def __init__(self):
        self._events = deque(maxlen=50)
        self._lock = Lock()

    def record(self, name: str, detail: str):
        with self._lock:
            self._events.append(LiveEvent(name, datetime.now(), detail))

    def snapshot(self) -> tuple[LiveEvent, ...]:
        with self._lock:
            return tuple(self._events)
