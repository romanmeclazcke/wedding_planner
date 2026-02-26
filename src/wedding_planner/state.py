from __future__ import annotations

from threading import Lock
from typing import Any, Dict

_STATE: Dict[str, Any] = {}
_LOCK = Lock()


def get_state_snapshot() -> Dict[str, Any]:
    """Return a shallow copy of the shared state."""
    with _LOCK:
        return dict(_STATE)


def update_state_snapshot(patch: Dict[str, Any]) -> Dict[str, Any]:
    """Update shared state with a patch and return the updated snapshot."""
    with _LOCK:
        _STATE.update(patch)
        return dict(_STATE)


def set_state_snapshot(new_state: Dict[str, Any]) -> Dict[str, Any]:
    """Replace shared state and return the updated snapshot."""
    with _LOCK:
        _STATE.clear()
        _STATE.update(new_state)
        return dict(_STATE)


def clear_state() -> None:
    """Clear all shared state."""
    with _LOCK:
        _STATE.clear()
