"""Generic single-object tracker interface.

The rest of the application depends on `TargetTracker`, never a specific
backend (OpenCV CSRT today; ByteTrack/BoT-SORT/a learned tracker later),
so the tracking algorithm can be swapped without touching
`target_manager.py` or the live application.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

BoxXYXY = tuple[float, float, float, float]


class TargetTracker(ABC):
    """A single-object tracker: seed it with one box, then advance frame by frame."""

    @abstractmethod
    def initialize(self, frame: np.ndarray, bbox_xyxy: BoxXYXY) -> None:
        """(Re)start tracking `bbox_xyxy` (pixel coords) in `frame`."""
        raise NotImplementedError

    @abstractmethod
    def update(self, frame: np.ndarray) -> tuple[bool, BoxXYXY | None]:
        """Advance one frame. Returns (success, new_bbox_xyxy or None)."""
        raise NotImplementedError

    @abstractmethod
    def reset(self) -> None:
        """Stop tracking; `active` becomes False until `initialize` runs again."""
        raise NotImplementedError

    @property
    @abstractmethod
    def active(self) -> bool:
        raise NotImplementedError
