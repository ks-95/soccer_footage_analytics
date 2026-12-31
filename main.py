from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from tracker import FrameResult, MatchTracker, PlayerState


def draw_player_ellipse(frame: np.ndarray, player: PlayerState) -> None:
    x1, _, x2, _ = player.bbox
    width = max(12, x2 - x1)
    cx, cy = player.foot
    axes = (int(width * 0.65), max(6, int(width * 0.22)))

    cv2.ellipse(
        frame,
        center=(cx, cy),
        axes=axes,
        angle=0,
        startAngle=-45,
        endAngle=235,
        color=player.color_bgr,
        thickness=2,
        lineType=cv2.LINE_AA,
    )

    label = str(player.track_id)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.42
    (tw, th), _ = cv2.getTextSize(label, font, scale, 1)
    rx1 = cx - tw // 2 - 4
    ry1 = cy + axes[1] - 2
    rx2 = cx + tw // 2 + 4
    ry2 = ry1 + th + 6

    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), player.color_bgr, -1)
    cv2.putText(
        frame,
        label,
        (rx1 + 4, ry2 - 3),
        font,
        scale,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def draw_ball_marker(frame: np.ndarray, center: tuple[int, int]) -> None:
    cx, cy = center
    points = np.array(
        [
            [cx, cy - 8],
            [cx - 8, cy - 22],
            [cx + 8, cy - 22],
        ],
        dtype=np.int32,
    )
    cv2.drawContours(frame, [points], 0, (0, 255, 0), -1)
    cv2.drawContours(frame, [points], 0, (20, 20, 20), 2)


def draw_hud(
    frame: np.ndarray,
    possession_pct: tuple[float, float],
    team_colors: dict[str, tuple[int, int, int]],
) -> None:
    pct_a, pct_b = possession_pct
    x, y, w, h = 16, 16, 250, 74
    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    color_a = team_colors.get("Team A", (255, 140, 0))
    color_b = team_colors.get("Team B", (60, 60, 240))
    font = cv2.FONT_HERSHEY_SIMPLEX

    cv2.putText(frame, "BALL POSSESSION", (x + 12, y + 20), font, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (x + 12, y + 30), (x + 24, y + 42), color_a, -1)
    cv2.putText(frame, f"Team A  {pct_a:4.1f}%", (x + 30, y + 41), font, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (x + 132, y + 30), (x + 144, y + 42), color_b, -1)
    cv2.putText(frame, f"Team B  {pct_b:4.1f}%", (x + 150, y + 41), font, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    bar_x, bar_y, bar_w, bar_h = x + 12, y + 52, w - 24, 10
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
    if pct_a + pct_b > 0:
        split = int(bar_w * (pct_a / (pct_a + pct_b)))
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + split, bar_y + bar_h), color_a, -1)
        cv2.rectangle(frame, (bar_x + split, bar_y), (bar_x + bar_w, bar_y + bar_h), color_b, -1)


def annotate_frame(
    frame: np.ndarray,
    result: FrameResult,
    team_colors: dict[str, tuple[int, int, int]],
) -> np.ndarray:
    annotated = frame.copy()
    for player in result.players:
        draw_player_ellipse(annotated, player)
    if result.ball_center is not None:
        draw_ball_marker(annotated, result.ball_center)
    draw_hud(annotated, result.possession_pct, team_colors)
    return annotated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tactical Football Match Analyzer MVP")
    parser.add_argument("--source", type=str, required=True, help="Path to input match video.")
    parser.add_argument("--output", type=str, default="output.mp4", help="Path to annotated output video.")
    parser.add_argument("--csv", type=str, default="stats.csv", help="Path to exported frame stats CSV.")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="YOLO weights file.")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=65.0,
        help="Max player-to-ball distance (px) to count as possession.",
    )
    return parser.parse_args()


def run_pipeline(args: argparse.Namespace) -> None:
    source_path = Path(args.source)
    if not source_path.exists():
        raise FileNotFoundError(f"Input video not found: {source_path}")

    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {source_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    tracker = MatchTracker(
        model_path=args.model,
        conf=args.conf,
        possession_threshold_px=args.threshold,
    )

    frame_idx = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            result = tracker.process_frame(frame, frame_idx)
            annotated = annotate_frame(frame, result, tracker.get_team_colors())
            writer.write(annotated)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    tracker.export_csv(str(csv_path))


if __name__ == "__main__":
    run_pipeline(parse_args())
