"""Small protocols used by the adapter layer."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol


class StateSource(Protocol):
    def read_state(self) -> Sequence[float]:
        """Return the current Piper 7D state."""


class ImageSource(Protocol):
    def read_images(self) -> Mapping[str, Any]:
        """Return images keyed by canonical LeRobot observation image keys."""


class ActionSink(Protocol):
    def write_action(self, action: Sequence[float]) -> Sequence[float]:
        """Write and return a Piper 7D action."""
