#!/usr/bin/env python
"""Live camera grounding: Grounding DINO + the Day 3.75 reranker on a webcam feed.

Type a natural-language prompt and Enter (in this terminal) to change what
the live overlay is looking for -- no restart, no model reload.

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
from PIL import Image

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from evaluation.grounding_metrics import rank_predictions  # noqa: E402
from grounding.grounding_dino import DEFAULT_CHECKPOINT, GroundingDINOModel  # noqa: E402
from grounding.spatial_reranker_v2 import (  # noqa: E402
    DEFAULT_CENTER_MODE,
    DEFAULT_MIN_OVERRIDE_MARGIN,
    SpatialRerankerV2,
    compute_cluster_center,
    compute_geometry,
    spatial_score_v2,
)

FAILURE_CATEGORIES = [
    "NO_DETECTION", "WRONG_CATEGORY", "WRONG_INSTANCE", "BAD_BOX",
    "SPATIAL_FAILURE", "ATTRIBUTE_FAILURE", "FLICKER", "OTHER",
]
SESSION_LOG_FIELDS = [
    "timestamp", "prompt", "num_candidates", "selected_bbox", "selected_confidence",
    "final_score", "dino_latency_ms", "reranker_latency_ms", "total_latency_ms",
    "outcome", "failure_type", "num_competing_objects",
]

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

    parser.add_argument("--debug-candidates", action="store_true", help="Start with the all-candidates overlay on")
    parser.add_argument("--no-display", action="store_true", help="Headless: no cv2 window (for a machine with no GUI, e.g. a rover)")
    parser.add_argument("--max-frames", type=int, default=None, help="Auto-exit after N inference cycles (testing/automation)")
    parser.add_argument("--output-dir", type=Path, default=_REPO_ROOT / "outputs" / "live_grounding")
    return parser.parse_args()


class LatestFrameCamera:
    """Grabs frames continuously in the background; readers always get the
    newest one. No queue, so a slow consumer (Grounding DINO at ~7 FPS on a
    30 FPS camera) never falls behind on a backlog of stale frames -- it
    just always processes whatever is current, per the live frame-strategy
    requirement.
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
        self._last_capture_latency_ms = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.perf_counter()
            ok, frame = self.cap.read()
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if not ok:
                time.sleep(0.01)
                continue
            with self._lock:
                self._frame = frame
                self._frame_id += 1
                self._last_capture_latency_ms = latency_ms

    def read(self) -> tuple[int | None, np.ndarray | None, float]:
        with self._lock:
            if self._frame is None:
                return None, None, 0.0
            return self._frame_id, self._frame.copy(), self._last_capture_latency_ms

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
    judgments for the live evaluation log, or quit. Keeping this on one
    thread (rather than also reading keys from the cv2 window for text)
    avoids two things fighting over stdin/keyboard focus.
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


class SessionLogger:
    """One row per manually-judged command (`ok`/`fail`), not per frame --
    this is what Day 4's success-rate/latency metrics get computed from.
    """

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = run_dir / "session_log.csv"
        is_new = not self.path.exists()
        self._file = self.path.open("a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=SESSION_LOG_FIELDS)
        if is_new:
            self._writer.writeheader()
            self._file.flush()

    def log(self, output: "InferenceOutput", outcome: str, failure_type: str | None, num_competing: int | None) -> None:
        top = output.reranked[0] if output.reranked else None
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "prompt": output.prompt,
            "num_candidates": len(output.predictions),
            "selected_bbox": list(round(v, 1) for v in top.bbox_xyxy) if top else None,
            "selected_confidence": round(top.score, 4) if top else None,
            "final_score": round(output.reranking_result.final_score, 4) if output.reranking_result else None,
            "dino_latency_ms": round(output.dino_latency_ms, 2),
            "reranker_latency_ms": round(output.reranker_latency_ms, 4),
            "total_latency_ms": round(output.total_latency_ms, 2),
            "outcome": outcome,
            "failure_type": failure_type or "",
            "num_competing_objects": num_competing if num_competing is not None else "",
        }
        self._writer.writerow(row)
        self._file.flush()

    def close(self) -> None:
        self._file.close()


@dataclass
class InferenceOutput:
    frame: np.ndarray
    prompt: str
    predictions: list  # raw, confidence-sorted
    reranked: list  # final order after rerank
    reranking_result: object | None
    dino_latency_ms: float
    reranker_latency_ms: float
    total_latency_ms: float
    capture_latency_ms: float


def run_inference_on_frame(model, reranker, frame_bgr: np.ndarray, prompt: str) -> InferenceOutput:
    image = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

    t0 = time.perf_counter()
    raw_predictions = model.predict(image, prompt)
    dino_latency_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    reranked, reranking_result = reranker(
        raw_predictions, prompt, image_width=image.width, image_height=image.height
    )
    reranker_latency_ms = (time.perf_counter() - t1) * 1000.0

    return InferenceOutput(
        frame=frame_bgr,
        prompt=prompt,
        predictions=rank_predictions(raw_predictions),
        reranked=reranked,
        reranking_result=reranking_result,
        dino_latency_ms=dino_latency_ms,
        reranker_latency_ms=reranker_latency_ms,
        total_latency_ms=dino_latency_ms + reranker_latency_ms,
        capture_latency_ms=0.0,
    )


def _candidate_scores(output: InferenceOutput) -> dict[int, float | None]:
    """Best-effort spatial score per candidate (by id) for the debug overlay."""
    rr = output.reranking_result
    if rr is None or not rr.constraints.supported or rr.constraints.ordinal is not None:
        return {}
    h, w = output.frame.shape[:2]
    cluster_center = (0.5, 0.5)
    if rr.constraints.center:
        geoms = [compute_geometry(p.bbox_xyxy, image_width=w, image_height=h) for p in output.predictions]
        cluster_center = compute_cluster_center(geoms, mode=rr.center_mode)
    scores = {}
    for p in output.predictions:
        geom = compute_geometry(p.bbox_xyxy, image_width=w, image_height=h)
        scores[id(p)] = spatial_score_v2(geom, rr.constraints, cluster_center, center_mode=rr.center_mode)
    return scores


def render_overlay(output: InferenceOutput, *, debug: bool, fps: float) -> np.ndarray:
    frame = output.frame.copy()
    top = output.reranked[0] if output.reranked else None

    if debug:
        spatial_scores = _candidate_scores(output)
        for rank, pred in enumerate(output.predictions, start=1):
            x1, y1, x2, y2 = (int(v) for v in pred.bbox_xyxy)
            is_selected = top is not None and pred.bbox_xyxy == top.bbox_xyxy and pred.score == top.score
            color = (0, 255, 0) if is_selected else (128, 128, 128)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1 if not is_selected else 3)
            s_score = spatial_scores.get(id(pred))
            s_str = f" sp={s_score:.2f}" if s_score is not None else ""
            cv2.putText(
                frame, f"#{rank} {pred.score:.2f}{s_str}", (x1 + 2, max(y1 - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA,
            )
    elif top is not None:
        x1, y1, x2, y2 = (int(v) for v in top.bbox_xyxy)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
        final_score = output.reranking_result.final_score if output.reranking_result else top.score
        cv2.putText(
            frame, f"{output.prompt}  conf={top.score:.2f}  final={final_score:.2f}",
            (x1, max(y1 - 8, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA,
        )

    h = frame.shape[0]
    hud_lines = [
        f"Prompt: {output.prompt}",
        f"FPS: {fps:.1f}   Inference: {output.dino_latency_ms:.0f} ms   Reranker: {output.reranker_latency_ms:.2f} ms",
        f"Candidates: {len(output.predictions)}"
        + (f"   Applied: {output.reranking_result.reranking_applied}" if output.reranking_result else ""),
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
    if not top:
        cv2.putText(frame, "no detections", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    return frame


def save_screenshot(output: InferenceOutput, annotated: np.ndarray, out_dir: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    shot_dir = out_dir / "screenshots" / stamp
    shot_dir.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(shot_dir / "raw.jpg"), output.frame)
    cv2.imwrite(str(shot_dir / "annotated.jpg"), annotated)

    top = output.reranked[0] if output.reranked else None
    payload = {
        "timestamp_utc": stamp,
        "prompt": output.prompt,
        "detections": [
            {"bbox_xyxy": list(p.bbox_xyxy), "score": p.score, "label": p.label} for p in output.predictions
        ],
        "selected_target": (
            {"bbox_xyxy": list(top.bbox_xyxy), "score": top.score, "label": top.label} if top else None
        ),
        "reranking_applied": output.reranking_result.reranking_applied if output.reranking_result else None,
        "reranking_reason": output.reranking_result.reason if output.reranking_result else None,
        "dino_latency_ms": output.dino_latency_ms,
        "reranker_latency_ms": output.reranker_latency_ms,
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
    print(f"Model loaded on {model.device}.")

    camera = LatestFrameCamera(args.camera, args.width, args.height, args.fps)
    print(f"Camera {args.camera}: {camera.actual_width}x{camera.actual_height} @ requested {args.fps or 'native'} FPS")

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = args.output_dir / f"session_{timestamp}"
    logger = SessionLogger(run_dir)
    print(f"Session log: {logger.path}")

    terminal = TerminalController()
    print(_HELP_TEXT)

    prompt = args.prompt
    debug = args.debug_candidates
    last_frame_id = -1
    latest_output: InferenceOutput | None = None
    fps_history: list[float] = []
    frame_count = 0

    try:
        while True:
            for cmd in terminal.poll():
                if cmd.kind == "quit":
                    raise KeyboardInterrupt
                if cmd.kind == "help":
                    print(_HELP_TEXT)
                elif cmd.kind == "prompt":
                    prompt = cmd.text
                    print(f"[prompt updated] {prompt}")
                elif cmd.kind == "ok" and latest_output is not None:
                    logger.log(latest_output, "SUCCESS", None, cmd.num_competing)
                    print("[logged] SUCCESS")
                elif cmd.kind == "fail" and latest_output is not None:
                    logger.log(latest_output, "FAILURE", cmd.category, cmd.num_competing)
                    print(f"[logged] FAILURE ({cmd.category})")

            frame_id, frame, capture_latency_ms = camera.read()
            if frame is None or frame_id == last_frame_id:
                time.sleep(0.005)
                continue
            last_frame_id = frame_id

            t_start = time.perf_counter()
            output = run_inference_on_frame(model, reranker, frame, prompt)
            output.capture_latency_ms = capture_latency_ms
            loop_ms = (time.perf_counter() - t_start) * 1000.0
            fps_history.append(1000.0 / loop_ms if loop_ms > 0 else 0.0)
            fps_history = fps_history[-20:]
            fps = sum(fps_history) / len(fps_history)
            latest_output = output
            frame_count += 1

            annotated = render_overlay(output, debug=debug, fps=fps)

            if not args.no_display:
                cv2.imshow("live_grounding", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("d"):
                    debug = not debug
                elif key == ord("s"):
                    path = save_screenshot(output, annotated, run_dir)
                    print(f"[screenshot] {path}")

            if args.max_frames is not None and frame_count >= args.max_frames:
                break
    except KeyboardInterrupt:
        pass
    finally:
        camera.stop()
        terminal.stop()
        logger.close()
        if not args.no_display:
            cv2.destroyAllWindows()
        print(f"\nSession log written to {logger.path}")
        print(f"Summarize with: python scripts/summarize_live_session.py {run_dir}")


if __name__ == "__main__":
    main()
