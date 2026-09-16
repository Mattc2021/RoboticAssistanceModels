#!/usr/bin/env python
"""Live camera grounding with persistent target tracking (Day 4.75).

Grounding DINO + the Day 3.75 reranker acquire a target; a CSRT tracker
then follows it frame-to-frame so semantic inference only has to run on
acquisition, periodic verification, and reacquisition after loss -- not
every frame. See src/tracking/target_manager.py for the state machine.

Type a natural-language prompt and Enter (in this terminal) to change what
the live overlay is looking for -- no restart, no model reload, and the
old target's tracker is reset immediately.

Example:
    python scripts/live_grounding.py --camera 0
    python scripts/live_grounding.py --camera 0 --prompt "red backpack"

Terminal commands (type + Enter; anything else becomes the new prompt):
    ok [n]              mark the current target correct (n = competing object count, optional)
    fail <category> [n] mark it wrong; category one of:
                         NO_DETECTION, WRONG_CATEGORY, WRONG_INSTANCE, BAD_BOX,
                         SPATIAL_FAILURE, ATTRIBUTE_FAILURE, FLICKER, OTHER
    help                print this again
    quit / exit         stop

Video-window keys:
    s  save a screenshot (raw + annotated + a JSON sidecar with detections)
    d  toggle the all-candidates debug overlay
    q / ESC  quit
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from grounding.grounding_dino import DEFAULT_CHECKPOINT, GroundingDINOModel  # noqa: E402
from grounding.spatial_reranker_v2 import (  # noqa: E402
    DEFAULT_CENTER_MODE,
    DEFAULT_MIN_OVERRIDE_MARGIN,
    SpatialRerankerV2,
    compute_cluster_center,
    compute_geometry,
    spatial_score_v2,
)
from tracking.opencv_tracker import OpenCVCSRTTracker  # noqa: E402
from tracking.target_manager import StepInfo, TargetManager, TargetObservation, TargetState, TrackingConfig  # noqa: E402

FAILURE_CATEGORIES = [
    "NO_DETECTION", "WRONG_CATEGORY", "WRONG_INSTANCE", "BAD_BOX",
    "SPATIAL_FAILURE", "ATTRIBUTE_FAILURE", "FLICKER", "OTHER",
]

JUDGMENT_FIELDS = [
    "timestamp", "prompt", "target_id", "state", "bbox", "detector_confidence",
    "reranker_score", "outcome", "failure_type", "num_competing_objects",
]

FRAME_FIELDS = [
    "frame_id", "timestamp", "session_id", "target_id", "prompt", "target_state",
    "bbox_source", "bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2",
    "bbox_center_x", "bbox_center_y", "bbox_width", "bbox_height",
    "target_visible", "tracker_success", "detector_confidence", "reranker_score",
    "dino_called", "dino_latency_ms", "tracker_latency_ms",
    "semantic_verification", "reacquisition_attempt", "reacquisition_success",
    "identity_switch", "bbox_jitter",
]

EVENT_FIELDS = ["timestamp", "frame_id", "session_id", "target_id", "event_type", "detail"]

_HELP_TEXT = __doc__.split("Terminal commands", 1)[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=None, help="Requested camera FPS; camera-dependent, not guaranteed")
    parser.add_argument("--prompt", default="person", help="Initial target expression")

    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", default=None, help="'cuda' or 'cpu'; default: cuda if available")
    parser.add_argument("--confidence-threshold", type=float, default=0.3)
    parser.add_argument("--confidence-weight", type=float, default=0.4)
    parser.add_argument("--spatial-weight", type=float, default=0.6)
    parser.add_argument("--min-override-margin", type=float, default=DEFAULT_MIN_OVERRIDE_MARGIN)
    parser.add_argument("--ordinal-reranking-enabled", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--center-mode", choices=["cluster_2d", "horizontal_cluster"], default=DEFAULT_CENTER_MODE)
    parser.add_argument("--enable-candidate-filter", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--enable-subregion-suppression", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--tracking-enabled", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--semantic-verification-interval-ms", type=float, default=500.0)
    parser.add_argument("--max-failed-updates", type=int, default=3)
    parser.add_argument("--verification-iou-threshold", type=float, default=0.3)
    parser.add_argument("--min-valid-box-size", type=float, default=4.0)

    parser.add_argument("--debug-candidates", action="store_true", help="Start with the all-candidates debug overlay on")
    parser.add_argument("--no-display", action="store_true", help="Headless: no cv2 window (for a machine with no GUI, e.g. a rover)")
    parser.add_argument("--record-video", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--video-fps", type=float, default=7.0, help="Playback FPS baked into the saved video file")
    parser.add_argument("--max-frames", type=int, default=None, help="Auto-exit after N loop iterations (testing/automation)")
    parser.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "outputs" / "live_tracking")
    return parser.parse_args()


class LatestFrameCamera:
    """Grabs frames continuously in the background; readers always get the
    newest one. No queue, so a slow consumer never falls behind on a
    backlog of stale frames -- it always processes whatever is current.
    """

    def __init__(self, index: int, width: int, height: int, fps: int | None):
        self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)
        if width:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height:
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps:
            self.cap.set(cv2.CAP_PROP_FPS, fps)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera index {index}")

        self.actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.actual_fps = self.cap.get(cv2.CAP_PROP_FPS)

        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._frame_id = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = frame
                self._frame_id += 1

    def read(self) -> tuple[int | None, np.ndarray | None]:
        with self._lock:
            if self._frame is None:
                return None, None
            return self._frame_id, self._frame.copy()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self.cap.release()


@dataclass
class PendingCommand:
    kind: str  # "prompt" | "ok" | "fail" | "quit" | "help"
    text: str = ""
    category: str | None = None
    num_competing: int | None = None


class TerminalController:
    """Reads terminal commands in the background: a new prompt, ok/fail
    judgments, or quit. Kept off the cv2 window's single-key toggles so
    the two input surfaces don't fight over keyboard focus.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queue: list[PendingCommand] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                line = input()
            except EOFError:
                break
            cmd = self._parse(line)
            if cmd is not None:
                with self._lock:
                    self._queue.append(cmd)
                if cmd.kind == "quit":
                    break

    @staticmethod
    def _parse(line: str) -> PendingCommand | None:
        line = line.strip()
        if not line:
            return None
        lowered = line.lower()
        if lowered in ("quit", "exit"):
            return PendingCommand(kind="quit")
        if lowered in ("help", "?"):
            return PendingCommand(kind="help")
        if lowered == "ok" or lowered.startswith("ok "):
            parts = line.split()
            n = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else None
            return PendingCommand(kind="ok", num_competing=n)
        if lowered.startswith("fail"):
            parts = line.split()[1:]
            category = "OTHER"
            n = None
            for part in parts:
                if part.isdigit():
                    n = int(part)
                elif part.upper() in FAILURE_CATEGORIES:
                    category = part.upper()
            return PendingCommand(kind="fail", category=category, num_competing=n)
        return PendingCommand(kind="prompt", text=line)

    def poll(self) -> list[PendingCommand]:
        with self._lock:
            pending, self._queue = self._queue, []
        return pending

    def stop(self) -> None:
        self._stop.set()


class CsvLogger:
    def __init__(self, path: Path, fields: list[str]) -> None:
        self.path = path
        self._file = path.open("w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=fields)
        self._writer.writeheader()
        self._rows_since_flush = 0

    def write(self, row: dict, *, flush: bool = False) -> None:
        self._writer.writerow(row)
        self._rows_since_flush += 1
        if flush or self._rows_since_flush >= 20:
            self._file.flush()
            self._rows_since_flush = 0

    def close(self) -> None:
        self._file.flush()
        self._file.close()


def frame_row(obs: TargetObservation, step: StepInfo, *, frame_id: int, session_id: str) -> dict:
    bbox = obs.bbox_xyxy
    cx = cy = w = h = None
    if bbox:
        x1, y1, x2, y2 = bbox
        cx, cy, w, h = (x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1
    return {
        "frame_id": frame_id,
        "timestamp": obs.timestamp,
        "session_id": session_id,
        "target_id": obs.target_id,
        "prompt": obs.prompt,
        "target_state": obs.state.value,
        "bbox_source": obs.source,
        "bbox_x1": bbox[0] if bbox else None,
        "bbox_y1": bbox[1] if bbox else None,
        "bbox_x2": bbox[2] if bbox else None,
        "bbox_y2": bbox[3] if bbox else None,
        "bbox_center_x": cx,
        "bbox_center_y": cy,
        "bbox_width": w,
        "bbox_height": h,
        "target_visible": bbox is not None,
        "tracker_success": obs.tracking_success,
        "detector_confidence": obs.detector_confidence,
        "reranker_score": obs.reranker_score,
        "dino_called": step.dino_called,
        "dino_latency_ms": round(step.dino_latency_ms, 2),
        "tracker_latency_ms": round(step.tracker_latency_ms, 3),
        "semantic_verification": step.semantic_verification,
        "reacquisition_attempt": step.reacquisition_attempt,
        "reacquisition_success": step.reacquisition_success,
        "identity_switch": step.identity_switch,
        "bbox_jitter": round(step.bbox_jitter, 4) if step.bbox_jitter is not None else None,
    }


def _candidate_scores(candidates, reranking_result, frame_shape) -> dict[int, float | None]:
    if reranking_result is None or not reranking_result.constraints.supported or reranking_result.constraints.ordinal is not None:
        return {}
    h, w = frame_shape[:2]
    cluster_center = (0.5, 0.5)
    if reranking_result.constraints.center:
        geoms = [compute_geometry(p.bbox_xyxy, image_width=w, image_height=h) for p in candidates]
        cluster_center = compute_cluster_center(geoms, mode=reranking_result.center_mode)
    scores = {}
    for p in candidates:
        geom = compute_geometry(p.bbox_xyxy, image_width=w, image_height=h)
        scores[id(p)] = spatial_score_v2(geom, reranking_result.constraints, cluster_center, center_mode=reranking_result.center_mode)
    return scores


_STATE_COLORS = {
    TargetState.TRACKING: (0, 255, 0),
    TargetState.VERIFYING: (0, 255, 255),
    TargetState.ACQUIRING: (255, 200, 0),
    TargetState.REACQUIRING: (0, 128, 255),
    TargetState.LOST: (0, 0, 255),
    TargetState.NO_TARGET: (180, 180, 180),
}


def render_overlay(
    frame: np.ndarray,
    obs: TargetObservation,
    step: StepInfo,
    manager: TargetManager,
    *,
    debug: bool,
    fps: float,
) -> np.ndarray:
    frame = frame.copy()
    color = _STATE_COLORS.get(obs.state, (255, 255, 255))

    if debug and manager.last_candidates:
        scores = _candidate_scores(manager.last_candidates, manager.last_reranking_result, frame.shape)
        for rank, pred in enumerate(manager.last_candidates, start=1):
            x1, y1, x2, y2 = (int(v) for v in pred.bbox_xyxy)
            is_selected = obs.bbox_xyxy is not None and pred.bbox_xyxy == obs.bbox_xyxy
            c = (0, 255, 0) if is_selected else (128, 128, 128)
            cv2.rectangle(frame, (x1, y1), (x2, y2), c, 1 if not is_selected else 3)
            s_score = scores.get(id(pred))
            s_str = f" sp={s_score:.2f}" if s_score is not None else ""
            cv2.putText(
                frame, f"#{rank} {pred.score:.2f}{s_str}", (x1 + 2, max(y1 - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA,
            )
    elif obs.bbox_xyxy is not None:
        x1, y1, x2, y2 = (int(v) for v in obs.bbox_xyxy)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        conf_str = f"conf={obs.detector_confidence:.2f}" if obs.detector_confidence is not None else ""
        score_str = f"final={obs.reranker_score:.2f}" if obs.reranker_score is not None else ""
        cv2.putText(
            frame, f"{obs.prompt}  {conf_str}  {score_str}",
            (x1, max(y1 - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA,
        )

    h = frame.shape[0]
    hud_lines = [
        f"Prompt: {obs.prompt}   Target ID: {obs.target_id}   State: {obs.state.value}",
        f"FPS: {fps:.1f}   DINO: {step.dino_latency_ms:.0f} ms   Tracker: {step.tracker_latency_ms:.1f} ms",
        f"Source: {obs.source}   DINO called: {step.dino_called}   Candidates: {len(manager.last_candidates)}",
    ]
    bar_h = 24 * len(hud_lines) + 12
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (frame.shape[1], h), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
    for i, line in enumerate(hud_lines):
        cv2.putText(
            frame, line, (8, h - bar_h + 20 + 24 * i),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
        )
    if obs.bbox_xyxy is None:
        cv2.putText(frame, f"{obs.state.value}", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
    return frame


def save_screenshot(frame: np.ndarray, annotated: np.ndarray, obs: TargetObservation, manager: TargetManager, out_dir: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    shot_dir = out_dir / "screenshots" / stamp
    shot_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(shot_dir / "raw.jpg"), frame)
    cv2.imwrite(str(shot_dir / "annotated.jpg"), annotated)

    payload = {
        "timestamp_utc": stamp,
        "prompt": obs.prompt,
        "target_id": obs.target_id,
        "state": obs.state.value,
        "source": obs.source,
        "candidates": [
            {"bbox_xyxy": list(p.bbox_xyxy), "score": p.score, "label": p.label} for p in manager.last_candidates
        ],
        "selected_target": {"bbox_xyxy": list(obs.bbox_xyxy)} if obs.bbox_xyxy else None,
        "detector_confidence": obs.detector_confidence,
        "reranker_score": obs.reranker_score,
    }
    (shot_dir / "info.json").write_text(json.dumps(payload, indent=2, default=str))
    return shot_dir


def main() -> None:
    args = parse_args()

    print(f"Loading {args.checkpoint} ...")
    model = GroundingDINOModel(args.checkpoint, device=args.device, confidence_threshold=args.confidence_threshold)
    reranker = SpatialRerankerV2(
        confidence_weight=args.confidence_weight,
        spatial_weight=args.spatial_weight,
        min_override_margin=args.min_override_margin,
        ordinal_reranking_enabled=args.ordinal_reranking_enabled,
        center_mode=args.center_mode,
        enable_candidate_filter=args.enable_candidate_filter,
        enable_subregion_suppression=args.enable_subregion_suppression,
    )
    tracking_config = TrackingConfig(
        enabled=args.tracking_enabled,
        semantic_verification_interval_ms=args.semantic_verification_interval_ms,
        max_failed_updates=args.max_failed_updates,
        verification_iou_threshold=args.verification_iou_threshold,
        min_valid_box_size=args.min_valid_box_size,
    )
    manager = TargetManager(model, reranker, OpenCVCSRTTracker, tracking_config)
    print(f"Model loaded on {model.device}.")

    camera = LatestFrameCamera(args.camera, args.width, args.height, args.fps)
    print(f"Camera {args.camera}: {camera.actual_width}x{camera.actual_height} @ requested {args.fps or 'native'} FPS")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    session_id = f"tracking_{timestamp}"
    run_dir = args.output_dir / session_id
    run_dir.mkdir(parents=True, exist_ok=True)

    config_dump = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config_dump["session_id"] = session_id
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config_dump, default_flow_style=False, sort_keys=False))

    frames_log = CsvLogger(run_dir / "frames.csv", FRAME_FIELDS)
    events_log = CsvLogger(run_dir / "events.csv", EVENT_FIELDS)
    judgments_log = CsvLogger(run_dir / "failures.csv", JUDGMENT_FIELDS)

    video_writer = None
    if args.record_video and not args.no_display:
        video_path = run_dir / "videos" / "session.mp4"
        video_path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        video_writer = cv2.VideoWriter(str(video_path), fourcc, args.video_fps, (camera.actual_width, camera.actual_height))

    terminal = TerminalController()
    print(_HELP_TEXT)
    print(f"Session: {run_dir}")

    manager.set_prompt(args.prompt)
    debug = args.debug_candidates
    last_frame_id = -1
    frame_count = 0
    last_state = manager.state

    def log_event(event_type: str, detail: str = "") -> None:
        events_log.write(
            {
                "timestamp": time.time(), "frame_id": frame_count, "session_id": session_id,
                "target_id": manager.target_id, "event_type": event_type, "detail": detail,
            },
            flush=True,
        )

    log_event("SESSION_START", args.prompt)

    latest_frame: np.ndarray | None = None
    latest_obs: TargetObservation | None = None
    fps_history: list[float] = []

    try:
        while True:
            for cmd in terminal.poll():
                if cmd.kind == "quit":
                    raise KeyboardInterrupt
                if cmd.kind == "help":
                    print(_HELP_TEXT)
                elif cmd.kind == "prompt":
                    manager.set_prompt(cmd.text)
                    log_event("PROMPT_CHANGE", cmd.text)
                    print(f"[prompt updated] {cmd.text}")
                elif cmd.kind in ("ok", "fail") and latest_obs is not None:
                    outcome = "SUCCESS" if cmd.kind == "ok" else "FAILURE"
                    judgments_log.write(
                        {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "prompt": latest_obs.prompt,
                            "target_id": latest_obs.target_id,
                            "state": latest_obs.state.value,
                            "bbox": list(round(v, 1) for v in latest_obs.bbox_xyxy) if latest_obs.bbox_xyxy else None,
                            "detector_confidence": latest_obs.detector_confidence,
                            "reranker_score": latest_obs.reranker_score,
                            "outcome": outcome,
                            "failure_type": cmd.category or "",
                            "num_competing_objects": cmd.num_competing if cmd.num_competing is not None else "",
                        },
                        flush=True,
                    )
                    print(f"[logged] {outcome}" + (f" ({cmd.category})" if cmd.category else ""))

            frame_id, frame = camera.read()
            if frame is None or frame_id == last_frame_id:
                time.sleep(0.005)
                continue
            last_frame_id = frame_id

            t_start = time.perf_counter()
            obs, step = manager.step(frame)
            loop_ms = (time.perf_counter() - t_start) * 1000.0
            fps_history.append(1000.0 / loop_ms if loop_ms > 0 else 0.0)
            fps_history = fps_history[-20:]
            fps = sum(fps_history) / len(fps_history)
            frame_count += 1
            latest_frame, latest_obs = frame, obs

            frames_log.write(frame_row(obs, step, frame_id=frame_count, session_id=session_id))
            if obs.state != last_state:
                log_event("STATE_CHANGE", f"{last_state.value} -> {obs.state.value}")
                last_state = obs.state
            if step.identity_switch:
                log_event("IDENTITY_SWITCH", f"target_id={obs.target_id}")

            annotated = render_overlay(frame, obs, step, manager, debug=debug, fps=fps)
            if video_writer is not None:
                video_writer.write(annotated)

            if not args.no_display:
                cv2.imshow("live_grounding", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("d"):
                    debug = not debug
                elif key == ord("s"):
                    path = save_screenshot(frame, annotated, obs, manager, run_dir)
                    print(f"[screenshot] {path}")

            if args.max_frames is not None and frame_count >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        log_event("SESSION_END")
        camera.stop()
        terminal.stop()
        frames_log.close()
        events_log.close()
        judgments_log.close()
        if video_writer is not None:
            video_writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()
        print(f"\nSession written to {run_dir}")
        print(f"Summarize with: python scripts/summarize_tracking_session.py {run_dir}")


if __name__ == "__main__":
    main()
