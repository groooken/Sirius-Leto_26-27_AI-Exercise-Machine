import json
import math
import time
import base64
from pathlib import Path
from typing import Dict, Any, Optional, List
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

BASE_DIR = Path(__file__).resolve().parent
RULES_PATH = BASE_DIR.parent / "config" / "exercise_rules.json"
MODEL_PATH = BASE_DIR / "pose_landmarker_lite.task"

def load_rules() -> Dict[str, Any]:
    with open(RULES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

RULES = load_rules()

def calculate_angle(a: List[float], b: List[float], c: List[float]) -> float:
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])
    cosine = (ba[0] * bc[0] + ba[1] * bc[1]) / (
        math.hypot(*ba) * math.hypot(*bc) + 1e-6
    )
    cosine = max(-1.0, min(1.0, cosine))
    return round(math.degrees(math.acos(cosine)), 1)

def angle_to_vertical(p1: List[float], p2: List[float]) -> float:
    dx = abs(p2[0] - p1[0])
    dy = abs(p2[1] - p1[1]) + 1e-6
    return round(math.degrees(math.atan2(dx, dy)), 1)

def angle_to_horizontal(p1: List[float], p2: List[float]) -> float:
    dx = abs(p2[0] - p1[0]) + 1e-6
    dy = abs(p2[1] - p1[1])
    return round(math.degrees(math.atan2(dy, dx)), 1)

class WorkoutSessionProcessor:
    """Обработчик одной тренировочной сессии (поддерживает реальный MediaPipe и fallback-режим)."""

    def __init__(self, exercise_key: str = "squat"):
        mapping = {"squats": "squat", "pushups": "pushup"}
        self.exercise_key = mapping.get(exercise_key, exercise_key)
        self.ex_rules = RULES["exercises"].get(self.exercise_key, RULES["exercises"]["squat"])

        # Проверяем, скачан ли валидный файл модели (> 1 МБ)
        self.use_mock = True
        self.landmarker = None
        if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 1_000_000:
            try:
                base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
                options = vision.PoseLandmarkerOptions(
                    base_options=base_options,
                    running_mode=vision.RunningMode.IMAGE,
                    min_pose_detection_confidence=0.5,
                    min_tracking_confidence=0.5
                )
                self.landmarker = vision.PoseLandmarker.create_from_options(options)
                self.use_mock = False
            except Exception as e:
                print(f"Не удалось загрузить модель, включен демо-режим: {e}")

        self.reps = 0
        self.mistakes_count = 0
        self.state = "up"
        self.min_metric_in_rep = 180.0
        self.rep_in_progress = False
        self.current_rep_errors: List[str] = []
        self.all_mistakes: List[str] = []

        self.plank_seconds = 0.0
        self.last_plank_tick: Optional[float] = None
        self.last_hint = "Готов к работе! Встань в кадр."
        self.frame_counter = 0

    def _get_best_side_landmarks(self, landmarks) -> Optional[Dict[str, List[float]]]:
        lm_map = RULES["landmarks"]
        min_vis = RULES["general"]["min_visibility"]

        left_vis = sum(landmarks[lm_map[k]["left"]].visibility for k in lm_map)
        right_vis = sum(landmarks[lm_map[k]["right"]].visibility for k in lm_map)
        side = "left" if left_vis >= right_vis else "right"

        points = {}
        for name, indices in lm_map.items():
            lm = landmarks[indices[side]]
            if lm.visibility < min_vis and name in ("shoulder", "hip", "knee", "ankle"):
                return None
            points[name] = [lm.x, lm.y]
        return points

    def _process_mock(self) -> Dict[str, Any]:
        """Плавная симуляция тренировки для сквозного теста с фронтендом."""
        self.frame_counter += 1
        # Каждые 30 кадров имитируем одно повторение
        if self.exercise_key == "plank":
            self.plank_seconds += 0.1
            feedback = "Идеальная планка, держи! (демо-режим)"
        else:
            if self.frame_counter % 30 == 0:
                self.reps += 1
                feedback = RULES["general"]["messages"]["good_rep"]
            else:
                feedback = self.last_hint

        self.last_hint = feedback
        # 33 точки-заглушки по центру экрана для отрисовки скелета
        mock_landmarks = [{"x": 0.5, "y": round(0.2 + (i % 10) * 0.06, 2), "visibility": 0.99} for i in range(33)]
        return {
            "exercise": self.exercise_key,
            "visible": True,
            "mode": "mock",
            "reps": self.reps,
            "plank_seconds": round(self.plank_seconds, 1),
            "mistakes_count": self.mistakes_count,
            "feedback": feedback,
            "is_error": False,
            "angles": {"knee": 90.0, "elbow": 170.0, "body_line": 175.0},
            "landmarks": mock_landmarks
        }

    def process_base64_frame(self, base64_data: str) -> Dict[str, Any]:
        if "," in base64_data:
            base64_data = base64_data.split(",", 1)[1]

        try:
            img_bytes = base64.b64decode(base64_data)
            np_arr = np.frombuffer(img_bytes, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        except Exception:
            frame = None

        if self.use_mock or self.landmarker is None:
            return self._process_mock()

        if frame is None:
            return {"error": "Не удалось декодировать кадр"}

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.landmarker.detect(mp_image)

        if not res.pose_landmarks:
            self.last_plank_tick = None
            return {
                "exercise": self.exercise_key,
                "visible": False,
                "reps": self.reps,
                "plank_seconds": round(self.plank_seconds, 1),
                "mistakes_count": self.mistakes_count,
                "feedback": RULES["general"]["messages"]["not_visible"],
                "is_error": True,
                "landmarks": []
            }

        lm_list = res.pose_landmarks[0]
        serialized_landmarks = [
            {"x": round(lm.x, 4), "y": round(lm.y, 4), "visibility": round(lm.visibility, 2)}
            for lm in lm_list
        ]

        pts = self._get_best_side_landmarks(lm_list)
        if pts is None:
            self.last_plank_tick = None
            return {
                "exercise": self.exercise_key,
                "visible": False,
                "reps": self.reps,
                "plank_seconds": round(self.plank_seconds, 1),
                "mistakes_count": self.mistakes_count,
                "feedback": RULES["general"]["messages"]["not_visible"],
                "is_error": True,
                "landmarks": serialized_landmarks
            }

        knee_angle = calculate_angle(pts["hip"], pts["knee"], pts["ankle"])
        elbow_angle = calculate_angle(pts["shoulder"], pts["elbow"], pts["wrist"])
        body_line = calculate_angle(pts["shoulder"], pts["hip"], pts["ankle"])
        torso_vert = angle_to_vertical(pts["hip"], pts["shoulder"])
        torso_horiz = angle_to_horizontal(pts["hip"], pts["shoulder"])
        arm_vert = angle_to_vertical(pts["elbow"], pts["shoulder"])

        mid_y = (pts["shoulder"][1] + pts["ankle"][1]) / 2
        hip_pos = "below" if pts["hip"][1] > mid_y else "above"

        feedback = self.last_hint
        is_error = False

        if self.exercise_key == "squat":
            if knee_angle < 140:
                self.rep_in_progress = True
                self.min_metric_in_rep = min(self.min_metric_in_rep, knee_angle)

            if knee_angle < 100:
                self.state = "down"
                if torso_vert > 45:
                    msg = "Держи грудь выше, не заваливайся вперёд"
                    feedback, is_error = msg, True
                    if msg not in self.current_rep_errors:
                        self.current_rep_errors.append(msg)

            elif knee_angle > 160 and self.rep_in_progress:
                if self.state == "down":
                    self.reps += 1
                    if self.current_rep_errors:
                        self.mistakes_count += 1
                        self.all_mistakes.extend(self.current_rep_errors)
                        feedback, is_error = self.current_rep_errors[0], True
                    else:
                        feedback, is_error = RULES["general"]["messages"]["good_rep"], False
                elif self.min_metric_in_rep >= 100:
                    msg = "Присядь глубже — бедро до параллели с полом"
                    feedback, is_error = msg, True
                    self.mistakes_count += 1
                    self.all_mistakes.append(msg)

                self.state = "up"
                self.rep_in_progress = False
                self.min_metric_in_rep = 180.0
                self.current_rep_errors = []

        elif self.exercise_key == "pushup":
            if body_line < 160:
                msg = "Не прогибайся в пояснице, напряги пресс" if hip_pos == "below" else "Опусти таз — тело в одну линию"
                feedback, is_error = msg, True
                if msg not in self.current_rep_errors:
                    self.current_rep_errors.append(msg)

            if elbow_angle < 130:
                self.rep_in_progress = True
                self.min_metric_in_rep = min(self.min_metric_in_rep, elbow_angle)

            if elbow_angle < 90:
                self.state = "down"
            elif elbow_angle > 160 and self.rep_in_progress:
                if self.state == "down":
                    self.reps += 1
                    if self.current_rep_errors:
                        self.mistakes_count += 1
                        self.all_mistakes.extend(self.current_rep_errors)
                        feedback, is_error = self.current_rep_errors[0], True
                    else:
                        feedback, is_error = RULES["general"]["messages"]["good_rep"], False
                elif self.min_metric_in_rep >= 90:
                    msg = "Опускайся ниже — до 90° в локтях"
                    feedback, is_error = msg, True
                    self.mistakes_count += 1
                    self.all_mistakes.append(msg)

                self.state = "up"
                self.rep_in_progress = False
                self.min_metric_in_rep = 180.0
                self.current_rep_errors = []

        elif self.exercise_key == "plank":
            now = time.time()
            plank_error = None
            if torso_horiz > 45:
                plank_error = "Прими положение планки"
            elif body_line < 165:
                plank_error = "Не прогибайся, подтяни живот" if hip_pos == "below" else "Опусти таз — тело в одну линию"
            elif arm_vert > 20:
                plank_error = "Поставь локти ровно под плечи"

            if plank_error:
                is_error = True
                feedback = plank_error
                self.last_plank_tick = None
                if not self.all_mistakes or self.all_mistakes[-1] != plank_error:
                    self.mistakes_count += 1
                    self.all_mistakes.append(plank_error)
            else:
                is_error = False
                feedback = "Идеальная планка, держи!"
                if self.last_plank_tick is not None:
                    self.plank_seconds += (now - self.last_plank_tick)
                self.last_plank_tick = now

        self.last_hint = feedback
        return {
            "exercise": self.exercise_key,
            "visible": True,
            "mode": "mediapipe",
            "reps": self.reps,
            "plank_seconds": round(self.plank_seconds, 1),
            "mistakes_count": self.mistakes_count,
            "feedback": feedback,
            "is_error": is_error,
            "angles": {"knee": knee_angle, "elbow": elbow_angle, "body_line": body_line},
            "landmarks": serialized_landmarks
        }

    def close(self):
        if self.landmarker:
            self.landmarker.close()
