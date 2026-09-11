"""Draw ground-truth/predicted boxes, expression, confidence, and IoU."""
from __future__ import annotations

from pathlib import Path

from PIL import Image as PILImage
from PIL import ImageDraw, ImageFont

from evaluation.grounding_metrics import iou_xyxy, rank_predictions
from grounding.base import GroundingPrediction

BoxXYXY = tuple[float, float, float, float]

_PRED_COLORS = ["red", "orange", "yellow"]
_GT_COLOR = "lime"
_HEADER_HEIGHT = 62


def _font():
    try:
        return ImageFont.truetype("arial.ttf", 14)
    except OSError:
        return ImageFont.load_default()


def draw_grounding(
    image: PILImage.Image,
    *,
    expression: str,
    gt_box: BoxXYXY,
    predictions: list[GroundingPrediction],
    max_predictions: int = 3,
) -> PILImage.Image:
    """Return a new RGB image annotated with the GT box, top predictions, and a header.

    The header shows the expression plus each shown prediction's confidence
    and IoU against GT, so a saved image is enough for failure analysis
    without cross-referencing predictions.csv.
    """
    base = image.convert("RGB")
    canvas = PILImage.new("RGB", (base.width, base.height + _HEADER_HEIGHT), "black")
    canvas.paste(base, (0, _HEADER_HEIGHT))
    draw = ImageDraw.Draw(canvas)
    font = _font()

    def offset_box(box: BoxXYXY) -> BoxXYXY:
        x1, y1, x2, y2 = box
        return (x1, y1 + _HEADER_HEIGHT, x2, y2 + _HEADER_HEIGHT)

    draw.rectangle(offset_box(gt_box), outline=_GT_COLOR, width=3)
    draw.text((gt_box[0] + 2, gt_box[1] + _HEADER_HEIGHT + 2), "GT", fill=_GT_COLOR, font=font)

    ranked = rank_predictions(predictions)[:max_predictions]
    pred_summaries = []
    for i, pred in enumerate(ranked):
        color = _PRED_COLORS[i % len(_PRED_COLORS)]
        draw.rectangle(offset_box(pred.bbox_xyxy), outline=color, width=2)
        iou = iou_xyxy(gt_box, pred.bbox_xyxy)
        px1, py1 = pred.bbox_xyxy[0], pred.bbox_xyxy[1] + _HEADER_HEIGHT
        draw.text((px1 + 2, py1 + 2), f"#{i + 1} {pred.score:.2f}", fill=color, font=font)
        pred_summaries.append(f"#{i + 1}: score={pred.score:.2f} IoU={iou:.2f}")

    expression_line = f'"{expression}"'
    max_chars = max(1, canvas.width // 7)
    if len(expression_line) > max_chars:
        expression_line = expression_line[: max_chars - 1] + '..."'

    predictions_line = "  |  ".join(pred_summaries) if pred_summaries else "no detections"

    draw.text((6, 4), expression_line, fill="white", font=font)
    draw.text((6, 26), predictions_line, fill="white", font=font)
    return canvas


def draw_comparison(
    image: PILImage.Image,
    *,
    expression: str,
    gt_box: BoxXYXY,
    baseline_box: BoxXYXY | None,
    reranked_box: BoxXYXY | None,
    baseline_iou: float,
    reranked_iou: float,
    constraints_summary: str,
) -> PILImage.Image:
    """Show GT, the baseline (confidence-only) selection, and the reranked selection.

    Baseline is drawn in red, the reranked pick in cyan, GT in green -- if
    they picked the same box the two outlines overlap, which is itself
    informative (reranking had no visible effect for that sample).
    """
    base = image.convert("RGB")
    canvas = PILImage.new("RGB", (base.width, base.height + _HEADER_HEIGHT), "black")
    canvas.paste(base, (0, _HEADER_HEIGHT))
    draw = ImageDraw.Draw(canvas)
    font = _font()

    def offset_box(box: BoxXYXY) -> BoxXYXY:
        x1, y1, x2, y2 = box
        return (x1, y1 + _HEADER_HEIGHT, x2, y2 + _HEADER_HEIGHT)

    draw.rectangle(offset_box(gt_box), outline=_GT_COLOR, width=3)
    draw.text((gt_box[0] + 2, gt_box[1] + _HEADER_HEIGHT + 2), "GT", fill=_GT_COLOR, font=font)

    if baseline_box is not None:
        draw.rectangle(offset_box(baseline_box), outline="red", width=2)
        draw.text((baseline_box[0] + 2, baseline_box[1] + _HEADER_HEIGHT + 2), "baseline", fill="red", font=font)

    if reranked_box is not None:
        draw.rectangle(offset_box(reranked_box), outline="cyan", width=2)
        draw.text(
            (reranked_box[0] + 2, reranked_box[1] + _HEADER_HEIGHT + 16),
            "reranked",
            fill="cyan",
            font=font,
        )

    expression_line = f'"{expression}"  [{constraints_summary}]'
    max_chars = max(1, canvas.width // 7)
    if len(expression_line) > max_chars:
        expression_line = expression_line[: max_chars - 1] + "...]"

    delta = reranked_iou - baseline_iou
    summary_line = f"baseline IoU={baseline_iou:.2f}  |  reranked IoU={reranked_iou:.2f}  |  delta={delta:+.2f}"

    draw.text((6, 4), expression_line, fill="white", font=font)
    draw.text((6, 26), summary_line, fill="white", font=font)
    return canvas


def save_comparison_visualization(
    image: PILImage.Image,
    *,
    expression: str,
    gt_box: BoxXYXY,
    baseline_box: BoxXYXY | None,
    reranked_box: BoxXYXY | None,
    baseline_iou: float,
    reranked_iou: float,
    constraints_summary: str,
    out_path: str | Path,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    annotated = draw_comparison(
        image,
        expression=expression,
        gt_box=gt_box,
        baseline_box=baseline_box,
        reranked_box=reranked_box,
        baseline_iou=baseline_iou,
        reranked_iou=reranked_iou,
        constraints_summary=constraints_summary,
    )
    annotated.save(out_path)
    return out_path


def save_grounding_visualization(
    image: PILImage.Image,
    *,
    expression: str,
    gt_box: BoxXYXY,
    predictions: list[GroundingPrediction],
    out_path: str | Path,
    max_predictions: int = 3,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    annotated = draw_grounding(
        image,
        expression=expression,
        gt_box=gt_box,
        predictions=predictions,
        max_predictions=max_predictions,
    )
    annotated.save(out_path)
    return out_path
