"""Timestamp alignment between independent raw streams.

Matching is one-to-one nearest-neighbour within an explicit tolerance:

* each primary sample is matched to the closest not-yet-used secondary
  sample, and only if |delta| <= tolerance_s;
* anything outside tolerance on either side is reported as unmatched -- it is
  never silently dropped and never repaired;
* no value is interpolated. A matched pair carries the secondary sample's
  own original timestamp and value.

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
