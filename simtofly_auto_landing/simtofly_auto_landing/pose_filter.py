
"""
SIMTOFLY 3D Pose Filter

EMA-based smoothing for ArUco marker positions.

pose_filter.py — Independent per-marker 3D position filtering using an Exponential Moving Average (EMA).

Input:
    Marker position (x, y, z) in meters.

Output:
    Filtered marker position (x, y, z) in meters.

Each marker ID has an independent filter history.
"""

import math
from typing import Dict, Optional, Tuple


Position = Tuple[float, float, float]


class PoseFilter:

    def __init__(
        self,
        alpha: float = 0.35,
        max_jump_m: Optional[float] = None,
    ):
        """
        Args:
            alpha:
                EMA smoothing factor, between 0.0 and 1.0.
                Nadir README uses 0.35.

            max_jump_m:
                Optional maximum allowed distance between
                consecutive measurements, in meters.

                None disables jump rejection. Keep it disabled
                initially until we measure your detector noise.
        """

        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be greater than 0 and <= 1")

        if max_jump_m is not None and max_jump_m <= 0.0:
            raise ValueError("max_jump_m must be positive or None")

        self.alpha = float(alpha)
        self.max_jump_m = max_jump_m

        # One independent filtered position per marker ID.
        self._filtered: Dict[int, Position] = {}

    @staticmethod
    def _valid_position(position) -> bool:
        """Check that position contains three finite numbers."""

        if position is None or len(position) != 3:
            return False

        try:
            return all(
                math.isfinite(float(value))
                for value in position
            )
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _distance(a: Position, b: Position) -> float:
        """Euclidean distance between two 3D positions."""

        return math.sqrt(
            (a[0] - b[0]) ** 2
            + (a[1] - b[1]) ** 2
            + (a[2] - b[2]) ** 2
        )

    def update(self, marker_id: int, position) -> Optional[Position]:
        """
        Add a new position measurement.

        Returns:
            Filtered (x, y, z) tuple, or None if invalid/rejected.
        """

        marker_id = int(marker_id)

        if not self._valid_position(position):
            return None

        measurement: Position = (
            float(position[0]),
            float(position[1]),
            float(position[2]),
        )

        previous = self._filtered.get(marker_id)

        # First measurement initializes the filter.
        if previous is None:
            self._filtered[marker_id] = measurement
            return measurement

        # Optional sudden-jump rejection.
        if self.max_jump_m is not None:
            jump = self._distance(previous, measurement)

            if jump > self.max_jump_m:
                return None

        # Exponential moving average.
        a = self.alpha

        filtered: Position = (
            a * measurement[0] + (1.0 - a) * previous[0],
            a * measurement[1] + (1.0 - a) * previous[1],
            a * measurement[2] + (1.0 - a) * previous[2],
        )

        self._filtered[marker_id] = filtered

        return filtered

    def reset(self, marker_id: Optional[int] = None) -> None:
        """
        Reset one marker or all marker histories.

        Call reset(marker_id) when that marker is lost.
        Call reset() to clear every marker.
        """

        if marker_id is None:
            self._filtered.clear()
        else:
            self._filtered.pop(int(marker_id), None)

    def get(self, marker_id: int) -> Optional[Position]:
        """Return the latest filtered position for a marker."""

        return self._filtered.get(int(marker_id))

    def has_data(self, marker_id: int) -> bool:
        """Check whether a marker has an initialized filter."""

        return int(marker_id) in self._filtered
