"""Timestamp alignment between independent raw streams.

Two matching strategies live here, for two genuinely different kinds of
secondary stream:

* `match_nearest` -- one-to-one nearest-neighbour within an explicit
  tolerance. Used for telemetry (a measurement is a snapshot of the world
  at one instant; borrowing one across time would misrepresent it) and for
  front_left<->front_right camera pairing. Each primary sample is matched
  to the closest not-yet-used secondary sample, and only if
  |delta| <= tolerance_s; anything outside tolerance is unmatched, never
  dropped silently and never repaired.
* `match_latest_before` -- bounded sample-and-hold. Used for a body-space
  Twist command: unlike a telemetry snapshot, a command is semantically
  "active until superseded," so the same command may legitimately back
  several consecutive frames, not just the single nearest one. See its own
  docstring.

Neither function interpolates. A matched pair always carries the
secondary sample's own original timestamp and value, exactly as recorded.

Inputs must be timestamp-sorted per stream; out-of-order input is an error,
not something to re-sort silently, because out-of-order raw timestamps are
themselves a data-quality finding.
"""
from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class Match:
    primary_index: int
    secondary_index: int
    delta_s: float  # secondary_ts - primary_ts, signed, exactly as observed


@dataclass(frozen=True)
class AlignmentResult:
    matches: list[Match]
    unmatched_primary: list[int]
    unmatched_secondary: list[int]


def _check_sorted(times: Sequence[float], name: str) -> None:
    for a, b in zip(times, times[1:]):
        if b < a:
            raise ValueError(f"{name} timestamps are not monotonic ({b} follows {a}); refusing to re-sort raw data")


def match_nearest(primary_times: Sequence[float], secondary_times: Sequence[float], tolerance_s: float) -> AlignmentResult:
    if tolerance_s < 0:
        raise ValueError("tolerance_s must be >= 0")
    _check_sorted(primary_times, "primary")
    _check_sorted(secondary_times, "secondary")

    used = [False] * len(secondary_times)
    matches: list[Match] = []
    unmatched_primary: list[int] = []

    for p_idx, p_ts in enumerate(primary_times):
        pos = bisect.bisect_left(secondary_times, p_ts)
        candidates = [i for i in (pos - 1, pos, pos + 1, pos - 2, pos + 2) if 0 <= i < len(secondary_times) and not used[i]]
        best = None
        for c in candidates:
            delta = secondary_times[c] - p_ts
            if best is None or abs(delta) < abs(best[1]):
                best = (c, delta)
        if best is not None and abs(best[1]) <= tolerance_s:
            used[best[0]] = True
            matches.append(Match(primary_index=p_idx, secondary_index=best[0], delta_s=best[1]))
        else:
            unmatched_primary.append(p_idx)

    unmatched_secondary = [i for i, u in enumerate(used) if not u]
    return AlignmentResult(matches=matches, unmatched_primary=unmatched_primary, unmatched_secondary=unmatched_secondary)


def match_latest_before(
    target_timestamps: Sequence[float], source_timestamps: Sequence[float], max_age_s: float,
) -> AlignmentResult:
    """Bounded sample-and-hold: each target (camera frame) is matched to the
    most recent source (command) sample with `source_ts <= target_ts`, and
    only if the resulting age (`target_ts - source_ts`) is <= `max_age_s`.

    This is deliberately NOT one-to-one like `match_nearest` -- the same
    held command may legitimately back several consecutive targets, since a
    body-space Twist command stays semantically active until a newer one
    supersedes it. `Match.delta_s` is `source_ts - target_ts` (always <= 0
    here); a caller wanting the command's age for a given match computes
    `-delta_s`.

    A source sample exactly at the target's timestamp counts as "before"
    (age 0) -- the operator's command for this exact instant is not treated
    as missing. A future source sample is never matched backward to an
    earlier target, no matter how close. Nothing is interpolated: a match
    always carries the source sample's own original timestamp.
    """
    if max_age_s < 0:
        raise ValueError("max_age_s must be >= 0")
    _check_sorted(target_timestamps, "target")
    _check_sorted(source_timestamps, "source")

    used = [False] * len(source_timestamps)
    matches: list[Match] = []
    unmatched_primary: list[int] = []

    for t_idx, t_ts in enumerate(target_timestamps):
        # bisect_right places the insertion point after any source timestamps equal to
        # t_ts, so index-1 is the latest source sample with source_ts <= t_ts (duplicates
        # among source timestamps resolve deterministically to the last one in the list).
        pos = bisect.bisect_right(source_timestamps, t_ts) - 1
        if pos < 0:
            unmatched_primary.append(t_idx)
            continue
        source_ts = source_timestamps[pos]
        age = t_ts - source_ts
        if age <= max_age_s:
            used[pos] = True
            matches.append(Match(primary_index=t_idx, secondary_index=pos, delta_s=source_ts - t_ts))
        else:
            unmatched_primary.append(t_idx)

    unmatched_secondary = [i for i, u in enumerate(used) if not u]
    return AlignmentResult(matches=matches, unmatched_primary=unmatched_primary, unmatched_secondary=unmatched_secondary)
