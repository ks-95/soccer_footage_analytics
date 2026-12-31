from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from ultralytics import YOLO

PERSON_CLASS_ID = 0
BALL_CLASS_ID = 32
TEAM_LABELS = {0: "Team A", 1: "Team B"}
DEFAULT_TEAM_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "Team A": (255, 140, 0),
    "Team B": (60, 60, 240),
    "Unknown": (200, 200, 200),
}
CSV_COLUMNS = ["frame", "track_id", "team", "x", "y", "ball_distance_px"]


@dataclass
class PlayerState:
    track_id: int
    bbox: tuple[int, int, int, int]
    foot: tuple[int, int]
    team: str
    color_bgr: tuple[int, int, int]
    ball_distance_px: float | None


@dataclass
class FrameResult:
    frame_idx: int
    players: list[PlayerState]
    ball_center: tuple[int, int] | None
    possession_team: str | None
    possession_pct: tuple[float, float]


class MatchTracker:
    """Tracks players and ball with YOLO + ByteTrack and assigns teams via HSV K-Means."""

    def __init__(
        self,
        model_path: str = "yolo11n.pt",
        conf: float = 0.25,
        possession_threshold_px: float = 65.0,
        min_samples_for_fit: int = 12,
        tracker_cfg: str = "bytetrack.yaml",
    ) -> None:
        self.model = YOLO(model_path)
        self.conf = conf
        self.possession_threshold_px = possession_threshold_px
        self.min_samples_for_fit = min_samples_for_fit
        self.tracker_cfg = tracker_cfg

        self._kmeans: KMeans | None = None
        self._color_buffer: list[np.ndarray] = []
        self._team_colors_bgr: dict[str, tuple[int, int, int]] = dict(DEFAULT_TEAM_COLORS_BGR)
        self._track_votes: dict[int, Counter[int]] = defaultdict(Counter)
        self._track_colors: dict[int, list[np.ndarray]] = defaultdict(list)

        self.possession_counts: dict[str, int] = {"Team A": 0, "Team B": 0}
        self.records: list[dict[str, Any]] = []

    @staticmethod
    def _extract_torso_hsv(frame: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray | None:
        """Returns median non-pitch HSV color from the center-torso crop."""
        h_img, w_img = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)

        bw, bh = x2 - x1, y2 - y1
        if bw < 6 or bh < 10:
            return None

        tx1 = x1 + int(bw * 0.25)
        tx2 = x1 + int(bw * 0.75)
        ty1 = y1 + int(bh * 0.20)
        ty2 = y1 + int(bh * 0.55)
        crop = frame[ty1:ty2, tx1:tx2]
        if crop.size == 0:
            return None

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        lower_green = np.array([35, 40, 40], dtype=np.uint8)
        upper_green = np.array([85, 255, 255], dtype=np.uint8)
        non_pitch_mask = cv2.bitwise_not(cv2.inRange(hsv, lower_green, upper_green))

        pixels = hsv[non_pitch_mask > 0]
        if pixels.shape[0] < 10:
            pixels = hsv.reshape(-1, 3)

        return np.median(pixels, axis=0).astype(np.float32)

    @staticmethod
    def _hsv_to_bgr(hsv_color: np.ndarray) -> tuple[int, int, int]:
        hsv_pixel = np.clip(hsv_color, 0, 255).astype(np.uint8).reshape(1, 1, 3)
        bgr_pixel = cv2.cvtColor(hsv_pixel, cv2.COLOR_HSV2BGR)[0, 0]
        return int(bgr_pixel[0]), int(bgr_pixel[1]), int(bgr_pixel[2])

    def _fit_team_model(self) -> None:
        samples = np.vstack(self._color_buffer)
        self._kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
        self._kmeans.fit(samples)

        for cluster_id, label in TEAM_LABELS.items():
            self._team_colors_bgr[label] = self._hsv_to_bgr(self._kmeans.cluster_centers_[cluster_id])

        for track_id, colors in self._track_colors.items():
            preds = self._kmeans.predict(np.vstack(colors))
            for pred in preds:
                self._track_votes[track_id][int(pred)] += 1
        self._track_colors.clear()
        self._color_buffer.clear()

    def _assign_team(self, track_id: int, hsv_color: np.ndarray | None) -> tuple[str, tuple[int, int, int]]:
        if self._kmeans is None:
            if hsv_color is not None:
                self._color_buffer.append(hsv_color)
                self._track_colors[track_id].append(hsv_color)
                if len(self._color_buffer) >= self.min_samples_for_fit:
                    self._fit_team_model()
            if self._kmeans is None:
                return "Unknown", self._team_colors_bgr["Unknown"]

        if hsv_color is not None:
            cluster_id = int(self._kmeans.predict(hsv_color.reshape(1, -1))[0])
            self._track_votes[track_id][cluster_id] += 1

        votes = self._track_votes.get(track_id)
        if not votes:
            return "Unknown", self._team_colors_bgr["Unknown"]

        best_cluster = votes.most_common(1)[0][0]
        label = TEAM_LABELS[best_cluster]
        return label, self._team_colors_bgr[label]

    def get_possession_percentages(self) -> tuple[float, float]:
        total = self.possession_counts["Team A"] + self.possession_counts["Team B"]
        if total == 0:
            return 0.0, 0.0
        team_a = round(100.0 * self.possession_counts["Team A"] / total, 1)
        team_b = round(100.0 - team_a, 1)
        return team_a, team_b

    def process_frame(self, frame: np.ndarray, frame_idx: int) -> FrameResult:
        results = self.model.track(
            frame,
            persist=True,
            tracker=self.tracker_cfg,
            classes=[PERSON_CLASS_ID, BALL_CLASS_ID],
            conf=self.conf,
            verbose=False,
        )

        players_raw: list[tuple[int, tuple[int, int, int, int]]] = []
        ball_center: tuple[int, int] | None = None
        best_ball_conf = -1.0

        boxes = results[0].boxes if results and results[0].boxes is not None else None
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)
            confs = boxes.conf.cpu().numpy()
            track_ids = (
                boxes.id.cpu().numpy().astype(int) if boxes.id is not None else np.full(len(cls_ids), -1)
            )

            for box, cls_id, conf, tid in zip(xyxy, cls_ids, confs, track_ids):
                x1, y1, x2, y2 = (int(v) for v in box)
                if cls_id == PERSON_CLASS_ID and tid != -1:
                    players_raw.append((int(tid), (x1, y1, x2, y2)))
                elif cls_id == BALL_CLASS_ID and float(conf) > best_ball_conf:
                    best_ball_conf = float(conf)
                    ball_center = ((x1 + x2) // 2, (y1 + y2) // 2)

        players: list[PlayerState] = []
        closest_team: str | None = None
        closest_dist = float("inf")

        for tid, bbox in players_raw:
            x1, _, x2, y2 = bbox
            foot = ((x1 + x2) // 2, y2)
            hsv_color = self._extract_torso_hsv(frame, bbox)
            team, color_bgr = self._assign_team(tid, hsv_color)

            dist: float | None = None
            if ball_center is not None:
                dist = float(np.hypot(foot[0] - ball_center[0], foot[1] - ball_center[1]))
                if dist < closest_dist and team in ("Team A", "Team B"):
                    closest_dist = dist
                    closest_team = team

            players.append(
                PlayerState(
                    track_id=tid,
                    bbox=bbox,
                    foot=foot,
                    team=team,
                    color_bgr=color_bgr,
                    ball_distance_px=round(dist, 2) if dist is not None else None,
                )
            )
            self.records.append(
                {
                    "frame": frame_idx,
                    "track_id": tid,
                    "team": team,
                    "x": foot[0],
                    "y": foot[1],
                    "ball_distance_px": round(dist, 2) if dist is not None else np.nan,
                }
            )

        possession_team: str | None = None
        if closest_team is not None and closest_dist <= self.possession_threshold_px:
            self.possession_counts[closest_team] += 1
            possession_team = closest_team

        return FrameResult(
            frame_idx=frame_idx,
            players=players,
            ball_center=ball_center,
            possession_team=possession_team,
            possession_pct=self.get_possession_percentages(),
        )

    def get_team_colors(self) -> dict[str, tuple[int, int, int]]:
        return dict(self._team_colors_bgr)

    def export_csv(self, output_csv: str) -> None:
        df = pd.DataFrame(self.records, columns=CSV_COLUMNS)
        df.to_csv(output_csv, index=False)
