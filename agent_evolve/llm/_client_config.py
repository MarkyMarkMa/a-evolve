"""Provider transport configuration shared by direct and isolated clients."""

from __future__ import annotations

import os


def transport_timeout_seconds(value: float | int | None = None) -> float:
    if value is not None:
        return max(0.0, float(value))
    raw = os.environ.get("LLM_TRANSPORT_TIMEOUT_SEC", "0")
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 0.0
