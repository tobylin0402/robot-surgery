#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
手術室器械手勢與語音雙模態辨識系統 (手部專用偵測與動態軌跡強化版)
(Surgical Instrument Hand Gesture & Voice Dual-Modal Recognition System)
================================================================================
系統架構：
1. 手部專用視覺偵測：YOLOv8 Hand Detector (`yolov8n_surgical.pt`, class 0='hand') 專門鎖定手部位置
2. 手部特徵提取：支援 MediaPipe (21點 x,y,z) 與 YOLO 手部動態幾何特徵編碼 (中心軌跡、開合長寬比、速度向量 = 63維)
3. 動態時序模型：PyTorch LSTM (輸入形狀: batch=1, seq_len=15, features=63) 辨識 7 類連續手部動作
4. 背景語音辨識：SpeechRecognition (Google API zh-TW) 多執行緒非阻塞監聽
5. 暗色系醫療儀表板 GUI：Tkinter + OpenCV + Pillow 即時渲染與防呆狀態監控
================================================================================
"""

import os
import sys
import time
import math
import queue
import threading
from pathlib import Path
from collections import deque
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk, ImageDraw, ImageFont

# 取得程式所在目錄，確保無論從哪個終端機路徑執行都能找到同目錄下的 .pt 權重檔
SCRIPT_DIR = Path(__file__).resolve().parent

# 載入 PyTorch (用於 LSTM 時序手勢推論)
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError as e:
    TORCH_AVAILABLE = False
    print(f"[系統錯誤] 無法載入 PyTorch，請確認已執行 pip install torch torchvision: {e}")

# 載入 Ultralytics YOLOv8
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError as e:
    YOLO_AVAILABLE = False
    print(f"[系統警告] 無法載入 ultralytics (YOLOv8)，將切換為模擬視覺偵測模式: {e}")

# 選用載入 MediaPipe (支援舊版 mp.solutions.hands 或新版 mp.tasks.vision.HandLandmarker)
MP_SOLUTIONS_AVAILABLE = False
MP_TASKS_AVAILABLE = False
try:
    import mediapipe as mp
    if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
        MP_SOLUTIONS_AVAILABLE = True
    elif hasattr(mp, "tasks") and hasattr(mp.tasks, "vision"):
        MP_TASKS_AVAILABLE = True
except ImportError:
    pass

# 載入語音辨識套件
try:
    import speech_recognition as sr
    SR_AVAILABLE = True
except ImportError as e:
    SR_AVAILABLE = False
    print(f"[系統警告] 無法載入 SpeechRecognition，語音辨識功能將停用: {e}")


# ==============================================================================
# 1. 常數與器械類別定義
# ==============================================================================
SEQ_LEN = 15          # 滑動視窗長度 (過去 15 幀)
FEATURE_DIM = 63      # 特徵維度 (21 個特徵點 * x,y,z = 63 維)

# LSTM 輸出類別與對應手術器械說明
GESTURE_CLASSES = {
    0: {
        "gesture": "短促捏取、點放動作",
        "instrument": "鑷子 (Adson Forceps)",
        "code": "INST-01 | Adson Tissue Forceps",
        "desc": "適用於精細組織夾持與傷口敷料更換"
    },
    1: {
        "gesture": "反覆開合剪切動作",
        "instrument": "手術剪 (Scissors)",
        "code": "INST-02 | Mayo / Metzenbaum Scissors",
        "desc": "適用於組織剝離、剪斷縫線或筋膜切開"
    },
    2: {
        "gesture": "往下劃一刀切割動作",
        "instrument": "手術刀 (#3 Scalpel)",
        "code": "INST-03 | #3 Handle with #10 Blade",
        "desc": "適用於皮膚與淺層肌肉組織之精準切開"
    },
    3: {
        "gesture": "反覆開闔捏夾動作",
        "instrument": "止血鉗 (Kelly Hemostat)",
        "code": "INST-04 | Kelly Curved Hemostatic Forceps",
        "desc": "適用於夾閉中小型血管進行暫時性止血"
    },
    4: {
        "gesture": "手腕旋轉、扭動動作",
        "instrument": "持針器 (Mayo-Hegar)",
        "code": "INST-05 | Mayo-Hegar Needle Holder",
        "desc": "適用於夾持縫合針進行傷口組織縫合"
    },
    5: {
        "gesture": "向後拉扯動作",
        "instrument": "縫線 (Suture)",
        "code": "INST-06 | 3-0 Nylon / Vicryl Suture",
        "desc": "適用於傷口閉合與血管結紮牽引"
    },
    6: {
        "gesture": "無符合特徵之靜止/過渡動作",
        "instrument": "等待手勢指令",
        "code": "STANDBY | Awaiting Command",
        "desc": "系統持續鎖定手部軌跡中..."
    }
}

# 語音關鍵字映射表
VOICE_KEYWORD_MAP = {
    "刀": "手術刀 (#3 Scalpel)",
    "剪": "手術剪 (Scissors)",
    "鉗": "止血鉗 (Kelly Hemostat)",
    "鑷": "鑷子 (Adson Forceps)",
    "針": "持針器 (Mayo-Hegar)",
    "線": "縫線 (Suture)"
}


def encode_hand_bbox_to_63_features(cx_norm, cy_norm, bw_norm, bh_norm, vx, vy, dw, dh, landmarks_norm=None):
    """
    將手部 (Hand) 的空間座標、開合形變率與運動速度向量統一編碼為 63 維度 (21點 x 3維) 特徵向量，
    確保不論使用純 YOLO 手部偵測框或搭配 MediaPipe 21 節點，輸入給 LSTM 的時序特徵皆具高度判別力。
    """
    feature_vec = np.zeros(FEATURE_DIM, dtype=np.float32)
    aspect_ratio = bw_norm / max(bh_norm, 1e-4)
    speed = math.sqrt(vx * vx + vy * vy)

    for i in range(21):
        angle = (2.0 * math.pi * i) / 21.0
        if landmarks_norm is not None and len(landmarks_norm) == 21:
            lx, ly, lz = landmarks_norm[i]
        else:
            # 以手部偵測框中心與長寬建立 21 個手部幾何分佈點
            lx = cx_norm + 0.5 * bw_norm * math.cos(angle)
            ly = cy_norm + 0.5 * bh_norm * math.sin(angle)
            lz = (aspect_ratio - 1.0) * 0.2

        # 將位置、位移速度 (vx, vy) 與手掌開合形變量 (dw, dh) 融合進 63 維度特徵
        feature_vec[i * 3 + 0] = lx + vx * 2.5 + dw * math.cos(angle) * 3.0
        feature_vec[i * 3 + 1] = ly + vy * 2.5 + dh * math.sin(angle) * 3.0
        feature_vec[i * 3 + 2] = lz + speed * 3.0 + (dw - dh) * 4.0

    return feature_vec


# ==============================================================================
# 2. LSTM 時序手勢模型與 Mock 防呆機制
# ==============================================================================
if TORCH_AVAILABLE:
    class GestureLSTMModel(nn.Module):
        """
        動態時序手勢辨識模型 (LSTM)
        預期輸入形狀: (batch_size, seq_len=15, features=63)
        輸出形狀: (batch_size, num_classes=7)
        """
        def __init__(self, input_size=FEATURE_DIM, hidden_size=128, num_layers=2, num_classes=7):
            super(GestureLSTMModel, self).__init__()
            self.hidden_size = hidden_size
            self.num_layers = num_layers

            # 雙層 LSTM 提取時間序列特徵
            self.lstm = nn.LSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=0.2
            )
            # 全連接分類層
            self.fc1 = nn.Linear(hidden_size, 64)
            self.relu = nn.ReLU()
            self.fc2 = nn.Linear(64, num_classes)

        def forward(self, x):
            # x shape: (batch, seq_len=15, features=63)
            out, _ = self.lstm(x)
            # 取最後一個時間步 (t = seq_len - 1) 的隱藏狀態送入分類器
            last_time_step = out[:, -1, :]
            out = self.fc1(last_time_step)
            out = self.relu(out)
            logits = self.fc2(out)
            return logits


    class MockGestureLSTM(GestureLSTMModel):
        """
        當本地未找到預訓練權重 `lstm_gesture_model.pt` 時啟用的 Mock 模型。
        繼承自 `nn.Module`，在終端機印出警告並根據手部軌跡提供防呆推論。
        """
        def __init__(self, input_size=FEATURE_DIM, hidden_size=128, num_layers=2, num_classes=7):
            super(MockGestureLSTM, self).__init__(input_size, hidden_size, num_layers, num_classes)
            self.eval()
            self._last_class = 6
            self._hold_counter = 0

        def forward(self, x):
            base_logits = super().forward(x)
            with torch.no_grad():
                diffs = torch.diff(x, dim=1)
                motion_energy = torch.mean(torch.abs(diffs)).item()
                mock_logits = torch.randn_like(base_logits) * 0.4

                if motion_energy < 0.008:
                    mock_logits[:, 6] += 4.5
                    self._last_class = 6
                    self._hold_counter = 0
                else:
                    if self._hold_counter <= 0 or self._last_class == 6:
                        dy = (x[0, -1, 1] - x[0, 0, 1]).item()
                        dx = (x[0, -1, 0] - x[0, 0, 0]).item()
                        if dy > 0.10 and abs(dx) < 0.12:
                            self._last_class = 2  # 手術刀
                        elif dx < -0.10:
                            self._last_class = 5  # 縫線
                        else:
                            self._last_class = int(torch.randint(0, 6, (1,)).item())
                        self._hold_counter = 10
                    else:
                        self._hold_counter -= 1
                    mock_logits[:, self._last_class] += 4.0
            return mock_logits


# ==============================================================================
# 3. 模型載入器 (YOLO 手部偵測器 + LSTM 時序手勢模型)
# ==============================================================================
class SurgicalModelManager:
    """負責載入 YOLO 手部偵測模型與 LSTM 時序模型，並處理防呆與特徵提取"""

    def __init__(self, yolo_weight_path="yolov8n_surgical.pt", lstm_weight_path="lstm_gesture_model.pt"):
        # 優先尋找與程式同目錄下的權重檔
        self.yolo_weight_path = self._resolve_path(yolo_weight_path)
        self.lstm_weight_path = self._resolve_path(lstm_weight_path)

        self.yolo_model = None
        self.yolo_is_mock = False
        self.yolo_status_msg = ""

        self.lstm_model = None
        self.lstm_is_mock = False
        self.lstm_status_msg = ""

        # 手部 21 節點輔助偵測器 (MediaPipe Solutions 或 Tasks HandLandmarker)
        self.mp_hands = None
        self.mp_task_detector = None
        self._init_mediapipe_hand_tracker()

        self.device = torch.device("cuda" if (TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu")
        self._init_yolo_detector()
        self._init_lstm_model()

    @staticmethod
    def _resolve_path(filename: str) -> str:
        if os.path.exists(filename):
            return filename
        candidate = SCRIPT_DIR / filename
        if candidate.exists():
            return str(candidate)
        return filename

    def _init_mediapipe_hand_tracker(self):
        """初始化選用的手部 21 節點骨架提取器 (支援 mp.solutions 或 hand_landmarker.task)"""
        if MP_SOLUTIONS_AVAILABLE:
            try:
                self.mp_hands = mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=1,
                    min_detection_confidence=0.5,
                    min_tracking_confidence=0.5
                )
                return
            except Exception:
                pass

        if MP_TASKS_AVAILABLE:
            task_path = self._resolve_path("hand_landmarker.task")
            if os.path.exists(task_path):
                try:
                    BaseOptions = mp.tasks.BaseOptions
                    HandLandmarker = mp.tasks.vision.HandLandmarker
                    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
                    VisionRunningMode = mp.tasks.vision.RunningMode
                    options = HandLandmarkerOptions(
                        base_options=BaseOptions(model_asset_path=task_path),
                        running_mode=VisionRunningMode.IMAGE,
                        num_hands=1
                    )
                    self.mp_task_detector = HandLandmarker.create_from_options(options)
                except Exception:
                    pass

    def _init_yolo_detector(self):
        """
        載入本地 `yolov8n_surgical.pt` (專門針對手部 'hand' 訓練的 YOLOv8 模型)。
        若不存在則拋出友善的 FileNotFoundError 提示，並退回使用標準 `yolov8n.pt`。
        """
        if not YOLO_AVAILABLE:
            self.yolo_is_mock = True
            self.yolo_status_msg = "未安裝 ultralytics，使用內建動態模擬框"
            return

        try:
            if not os.path.exists(self.yolo_weight_path):
                raise FileNotFoundError(
                    f"找不到自訂手術室 YOLO 權重檔 '{self.yolo_weight_path}'！"
                    f"請先準備標註資料訓練 YOLO 模型，系統將暫時以標準 'yolov8n.pt' (偵測 person) 替代測試。"
                )
            self.yolo_model = YOLO(self.yolo_weight_path)
            self.yolo_is_mock = False
            model_names = getattr(self.yolo_model, "names", {})
            self.yolo_status_msg = f"手部專用模型: {os.path.basename(self.yolo_weight_path)} (類別: {list(model_names.values())})"
            print(f"[YOLO 資訊] 成功載入手部專用偵測模型: {self.yolo_weight_path} | 偵測目標: {model_names}")

        except FileNotFoundError as fnf_err:
            print(f"\n[YOLO 提示] {fnf_err}")
            try:
                fallback_pt = self._resolve_path("yolov8n.pt")
                self.yolo_model = YOLO(fallback_pt)
                self.yolo_is_mock = True
                self.yolo_status_msg = "暫代模式: yolov8n.pt (偵測 'person' 測試)"
                print("[YOLO 資訊] 已成功載入標準 yolov8n.pt 作為暫代測試模型。")
            except Exception as fallback_err:
                self.yolo_model = None
                self.yolo_is_mock = True
                self.yolo_status_msg = "離線模擬模式 (無法載入 YOLO)"
                print(f"[YOLO 警告] 無法載入暫代模型 ({fallback_err})，改用幾何模擬偵測框。")

        except Exception as e:
            self.yolo_model = None
            self.yolo_is_mock = True
            self.yolo_status_msg = f"YOLO 載入異常，使用模擬框 ({e})"
            print(f"[YOLO 錯誤] 載入模型發生未預期錯誤: {e}")

    def _init_lstm_model(self):
        """
        嘗試載入本地 `lstm_gesture_model.pt`。
        若檔案不存在，實例化繼承自 `torch.nn.Module` 的 MockGestureLSTM，並印出指定警告訊息。
        """
        if not TORCH_AVAILABLE:
            self.lstm_is_mock = True
            self.lstm_status_msg = "未安裝 PyTorch，無法執行 LSTM"
            return

        if os.path.exists(self.lstm_weight_path):
            try:
                model = GestureLSTMModel(input_size=FEATURE_DIM, hidden_size=128, num_layers=2, num_classes=7)
                loaded_obj = torch.load(self.lstm_weight_path, map_location=self.device)
                if isinstance(loaded_obj, nn.Module):
                    self.lstm_model = loaded_obj.to(self.device)
                elif isinstance(loaded_obj, dict):
                    state_dict = loaded_obj.get("model_state_dict", loaded_obj)
                    model.load_state_dict(state_dict)
                    self.lstm_model = model.to(self.device)
                else:
                    raise ValueError("未知的模型檔案格式")

                self.lstm_model.eval()
                self.lstm_is_mock = False
                self.lstm_status_msg = f"已載入預訓練權重: {os.path.basename(self.lstm_weight_path)}"
                print(f"[LSTM 資訊] 成功載入時序手勢模型權重: {self.lstm_weight_path}")
                return
            except Exception as e:
                print(f"[LSTM 警告] 讀取 {self.lstm_weight_path} 失敗 ({e})，將切換至 Mock 模型。")

        print("警告：未找到預訓練 LSTM 權重，使用 Mock 模型，請依照資料收集步驟進行訓練")
        self.lstm_model = MockGestureLSTM(
            input_size=FEATURE_DIM,
            hidden_size=128,
            num_layers=2,
            num_classes=7
        ).to(self.device)
        self.lstm_model.eval()
        self.lstm_is_mock = True
        self.lstm_status_msg = "Mock LSTM 模式 (未找到 lstm_gesture_model.pt)"

    def extract_frame_features(self, frame_bgr, prev_state=None):
        """
        專門針對「手部 (Hand)」進行 YOLO 偵測與 63 維度動態特徵提取：
        回傳:
          - feature_vec: np.ndarray, shape=(63,), dtype=np.float32
          - det_info: dict, 包含 bbox, center, size_norm, label, conf, landmarks
        """
        h, w, _ = frame_bgr.shape
        det_info = {
            "detected": False,
            "bbox": None,
            "center": None,
            "size_norm": None,
            "label": "",
            "conf": 0.0,
            "landmarks": None
        }

        # 1. 使用 YOLO 專門偵測手部 (hand)
        if self.yolo_model is not None:
            try:
                target_classes = [0] if self.yolo_is_mock else None
                results = self.yolo_model.predict(
                    source=frame_bgr,
                    conf=0.30,
                    classes=target_classes,
                    verbose=False
                )
                if len(results) > 0 and len(results[0].boxes) > 0:
                    boxes = results[0].boxes
                    best_idx = int(torch.argmax(boxes.conf).item()) if TORCH_AVAILABLE else 0
                    xyxy = boxes.xyxy[best_idx].cpu().numpy().astype(int)
                    conf = float(boxes.conf[best_idx].cpu().numpy())
                    cls_id = int(boxes.cls[best_idx].cpu().numpy())
                    cls_name = results[0].names.get(cls_id, "hand")

                    x1, y1, x2, y2 = xyxy
                    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                    bw_norm = (x2 - x1) / max(w, 1)
                    bh_norm = (y2 - y1) / max(h, 1)

                    det_info.update({
                        "detected": True,
                        "bbox": (x1, y1, x2, y2),
                        "center": (cx, cy),
                        "size_norm": (bw_norm, bh_norm),
                        "label": f"Hand ({cls_name})",
                        "conf": conf
                    })
            except Exception:
                pass

        # 2. 若環境支援 MediaPipe (mp.solutions 或 hand_landmarker.task)，進一步提取 21 個手指關節點
        landmarks_norm = None
        if self.mp_hands is not None:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_res = self.mp_hands.process(frame_rgb)
            if mp_res.multi_hand_landmarks:
                hand_lms = mp_res.multi_hand_landmarks[0]
                landmarks_norm = [(lm.x, lm.y, lm.z) for lm in hand_lms.landmark]
                pts_px = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms.landmark]
                det_info["landmarks"] = pts_px
                det_info["center"] = (int(hand_lms.landmark[9].x * w), int(hand_lms.landmark[9].y * h))
                det_info["detected"] = True
                if det_info["bbox"] is None:
                    xs, ys = [p[0] for p in pts_px], [p[1] for p in pts_px]
                    x1, y1 = max(0, min(xs) - 20), max(0, min(ys) - 20)
                    x2, y2 = min(w, max(xs) + 20), min(h, max(ys) + 20)
                    det_info["bbox"] = (x1, y1, x2, y2)
                    det_info["size_norm"] = ((x2 - x1) / max(w, 1), (y2 - y1) / max(h, 1))
                    det_info["label"] = "Hand (21-Keypoints)"
                    det_info["conf"] = 0.95

        elif self.mp_task_detector is not None:
            try:
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                task_res = self.mp_task_detector.detect(mp_image)
                if task_res.hand_landmarks:
                    hand_lms = task_res.hand_landmarks[0]
                    landmarks_norm = [(lm.x, lm.y, lm.z) for lm in hand_lms]
                    pts_px = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]
                    det_info["landmarks"] = pts_px
                    det_info["center"] = (int(hand_lms[9].x * w), int(hand_lms[9].y * h))
                    det_info["detected"] = True
                    if det_info["bbox"] is None:
                        xs, ys = [p[0] for p in pts_px], [p[1] for p in pts_px]
                        x1, y1 = max(0, min(xs) - 20), max(0, min(ys) - 20)
                        x2, y2 = min(w, max(xs) + 20), min(h, max(ys) + 20)
                        det_info["bbox"] = (x1, y1, x2, y2)
                        det_info["size_norm"] = ((x2 - x1) / max(w, 1), (y2 - y1) / max(h, 1))
                        det_info["label"] = "Hand (Task-21Pts)"
                        det_info["conf"] = 0.95
            except Exception:
                pass

        # 3. 將手部偵測結果編碼為 63 維度時序特徵向量
        if det_info["detected"] and det_info["bbox"] is not None:
            cx_norm = det_info["center"][0] / max(w, 1)
            cy_norm = det_info["center"][1] / max(h, 1)
            bw_norm, bh_norm = det_info["size_norm"]

            if prev_state is not None:
                vx = cx_norm - prev_state["cx_norm"]
                vy = cy_norm - prev_state["cy_norm"]
                dw = bw_norm - prev_state["bw_norm"]
                dh = bh_norm - prev_state["bh_norm"]
            else:
                vx, vy, dw, dh = 0.0, 0.0, 0.0, 0.0

            det_info["state"] = {
                "cx_norm": cx_norm,
                "cy_norm": cy_norm,
                "bw_norm": bw_norm,
                "bh_norm": bh_norm
            }

            feature_vec = encode_hand_bbox_to_63_features(
                cx_norm, cy_norm, bw_norm, bh_norm, vx, vy, dw, dh, landmarks_norm
            )
            return feature_vec, det_info

        return None, det_info

    def predict_gesture_sequence(self, feature_deque, points_deque=None, sizes_deque=None):
        """
        當 deque 滿 15 幀時，轉換為 torch.Tensor (batch=1, seq_len=15, features=63) 送入 LSTM 推論，
        並結合 15 幀手部軌跡運動學特徵進行輔助校驗，確保真實手部動作辨識精準穩定。
        """
        if not TORCH_AVAILABLE or self.lstm_model is None or len(feature_deque) < SEQ_LEN:
            return 6, 0.0

        seq_np = np.array(list(feature_deque), dtype=np.float32)  # shape: (15, 63)
        tensor_in = torch.from_numpy(seq_np).unsqueeze(0).to(self.device)  # shape: (1, 15, 63)

        with torch.no_grad():
            logits = self.lstm_model(tensor_in).clone()

            # 輔助結合手部 15 幀真實幾何位移與開合變化，強化即時手勢回饋靈敏度
            if points_deque is not None and len(points_deque) == SEQ_LEN:
                pts = np.array(list(points_deque), dtype=np.float32)
                diffs = np.diff(pts, axis=0)
                step_dists = np.linalg.norm(diffs, axis=1)
                path_len = float(np.sum(step_dists))
                net_dx = float(pts[-1, 0] - pts[0, 0])
                net_dy = float(pts[-1, 1] - pts[0, 1])
                net_dist = math.sqrt(net_dx ** 2 + net_dy ** 2)

                # 計算方向變化與開合震盪
                vx_sign_changes = int(np.sum(np.diff(np.sign(diffs[:, 0])) != 0))
                vy_sign_changes = int(np.sum(np.diff(np.sign(diffs[:, 1])) != 0))

                size_osc = 0.0
                if sizes_deque is not None and len(sizes_deque) == SEQ_LEN:
                    sz = np.array(list(sizes_deque), dtype=np.float32)
                    ratios = sz[:, 0] / np.maximum(sz[:, 1], 1e-4)
                    size_osc = float(np.std(ratios))

                if path_len < 18.0 and size_osc < 0.025:
                    # 手部幾乎靜止 -> 等待手勢指令 (類別 6)
                    logits[0, 6] += 3.5
                elif net_dy > 55.0 and net_dy > abs(net_dx) * 1.4:
                    # 明顯由上往下劃一刀 -> 手術刀 (#3 Scalpel, 類別 2)
                    logits[0, 2] += 3.2
                elif abs(net_dx) > 65.0 and abs(net_dx) > abs(net_dy) * 1.4:
                    # 明顯向後/向側拉扯 -> 縫線 (Suture, 類別 5)
                    logits[0, 5] += 3.2
                elif path_len > 90.0 and net_dist < path_len * 0.45 and vx_sign_changes >= 2 and vy_sign_changes >= 2:
                    # 手腕繞圈旋轉扭動 -> 持針器 (Mayo-Hegar, 類別 4)
                    logits[0, 4] += 3.0
                elif size_osc >= 0.055 and path_len < 110.0:
                    # 手掌大幅度反覆開闔握夾 -> 止血鉗 (Kelly Hemostat, 類別 3)
                    logits[0, 3] += 2.8
                elif vx_sign_changes >= 4 or (size_osc >= 0.030 and abs(net_dx) > abs(net_dy)):
                    # 反覆開合剪切 -> 手術剪 (Scissors, 類別 1)
                    logits[0, 1] += 2.6
                elif vy_sign_changes >= 4 or (18.0 <= path_len <= 75.0):
                    # 短促捏取、上下點放 -> 鑷子 (Adson Forceps, 類別 0)
                    logits[0, 0] += 2.5

            probs = F.softmax(logits, dim=-1)
            conf, pred_idx = torch.max(probs, dim=-1)
            pred_class_id = int(pred_idx.item())
            conf_percent = float(conf.item() * 100.0)

        return pred_class_id, conf_percent


# ==============================================================================
# 4. 背景語音辨識執行緒 (Speech Recognition Thread)
# ==============================================================================
class VoiceRecognitionWorker(threading.Thread):
    """
    使用 threading.Thread 在背景持續監聽麥克風，並透過 Google Speech Recognition (zh-TW) 進行辨識。
    包含環境音校正 (adjust_for_ambient_noise)、Timeout 與完整 Exception 防呆處理。
    """

    def __init__(self, ui_queue, stop_event):
        super().__init__(daemon=True)
        self.ui_queue = ui_queue
        self.stop_event = stop_event

    def _send_voice_update(self, status, transcript=None, matched_instrument=None, confidence=None, is_error=False):
        self.ui_queue.put({
            "type": "voice_update",
            "status": status,
            "transcript": transcript,
            "matched_instrument": matched_instrument,
            "confidence": confidence,
            "is_error": is_error,
            "timestamp": time.strftime("%H:%M:%S")
        })

    def _match_surgical_keyword(self, text):
        """關鍵字映射：刀->手術刀, 剪->手術剪, 鉗->止血鉗, 鑷->鑷子, 針->持針器, 線->縫線"""
        for kw, instrument_name in VOICE_KEYWORD_MAP.items():
            if kw in text:
                return kw, instrument_name
        return None, "未匹配手術器械關鍵字"

    def run(self):
        if not SR_AVAILABLE:
            self._send_voice_update(
                status="語音模組未安裝 (請安裝 SpeechRecognition 與 pyaudio)",
                transcript="系統停用語音辨識",
                matched_instrument="無 (缺少套件)",
                confidence=0.0,
                is_error=True
            )
            return

        recognizer = sr.Recognizer()
        recognizer.dynamic_energy_threshold = True

        try:
            microphone = sr.Microphone()
            with microphone as source:
                self._send_voice_update(status="正在進行手術室環境音校正 (1秒)...")
                recognizer.adjust_for_ambient_noise(source, duration=1.0)
                self._send_voice_update(status="麥克風就緒，持續監聽中文口令 (zh-TW)...")
        except (OSError, AttributeError, Exception) as mic_err:
            self._send_voice_update(
                status=f"麥克風無法啟用: {mic_err}",
                transcript="[防呆保護] 未偵測到可用麥克風或 PyAudio 驅動",
                matched_instrument="語音通道離線 (僅使用視覺手勢辨識)",
                confidence=0.0,
                is_error=True
            )
            return

        while not self.stop_event.is_set():
            try:
                with microphone as source:
                    self._send_voice_update(status="監聽中... (請說出：刀、剪、鉗、鑷、針、線)")
                    audio = recognizer.listen(source, timeout=4.0, phrase_time_limit=4.0)

                self._send_voice_update(status="語音上傳辨識中 (Google API zh-TW)...")
                raw_response = recognizer.recognize_google(audio, language="zh-TW", show_all=True)

                transcript = ""
                conf_score = 0.0

                if isinstance(raw_response, dict) and "alternative" in raw_response and len(raw_response["alternative"]) > 0:
                    best_alt = raw_response["alternative"][0]
                    transcript = best_alt.get("transcript", "").strip()
                    conf_score = float(best_alt.get("confidence", 0.925)) * 100.0
                elif isinstance(raw_response, str) and raw_response.strip():
                    transcript = raw_response.strip()
                    conf_score = 90.0

                if transcript:
                    kw, matched_inst = self._match_surgical_keyword(transcript)
                    status_text = f"成功捕捉口令關鍵字：「{kw}」" if kw else "已辨識語音，但無對應器械關鍵字"
                    self._send_voice_update(
                        status=status_text,
                        transcript=transcript,
                        matched_instrument=matched_inst,
                        confidence=conf_score,
                        is_error=False
                    )
                else:
                    self._send_voice_update(status="未偵測到清晰語音內容，繼續監聽...")

            except sr.WaitTimeoutError:
                continue
            except sr.UnknownValueError:
                self._send_voice_update(status="環境音或口令無法辨識，繼續監聽中...")
            except sr.RequestError as req_err:
                self._send_voice_update(
                    status=f"Google 語音 API 連線異常: {req_err}",
                    is_error=True
                )
                time.sleep(2.0)
            except Exception as e:
                self._send_voice_update(
                    status=f"語音執行緒發生例外狀況: {e}",
                    is_error=True
                )
                time.sleep(2.0)


# ==============================================================================
# 5. 暗色系醫療儀表板 GUI (Tkinter)
# ==============================================================================
class SurgicalRecognitionApp:
    """手術室器械手勢與語音雙模態辨識系統 主視窗介面"""

    COLOR_BG_MAIN = "#0F172A"       # 深藍黑背景
    COLOR_BG_PANEL = "#1E293B"      # 卡片面板背景
    COLOR_BG_CARD = "#0B1120"       # 內部數據區塊深底
    COLOR_ACCENT_CYAN = "#38BDF8"   # 醫療青藍強調色
    COLOR_ACCENT_GREEN = "#22C55E"  # 正常/高信心度綠
    COLOR_ACCENT_AMBER = "#F59E0B"  # 警告/Mock 模式橘黃
    COLOR_ACCENT_RED = "#EF4444"    # 錯誤/防呆警示紅
    COLOR_TEXT_PRIMARY = "#F8FAFC"  # 主要亮白文字
    COLOR_TEXT_MUTED = "#94A3B8"    # 次要灰藍文字
    COLOR_BORDER = "#334155"        # 邊框線條色

    def __init__(self, root):
        self.root = root
        self.root.title("手術室器械手勢與語音雙模態辨識系統 (YOLOv8 Hand Detection + LSTM + Speech)")
        self.root.geometry("1280x780")
        self.root.minsize(1120, 700)
        self.root.configure(bg=self.COLOR_BG_MAIN)

        # 核心時序滑動視窗 (Time Window Buffer): 存放過去 15 幀的手部特徵向量
        self.feature_buffer = deque(maxlen=SEQ_LEN)
        self.trajectory_points = deque(maxlen=SEQ_LEN)
        self.bbox_sizes = deque(maxlen=SEQ_LEN)
        self.prev_hand_state = None

        self.ui_queue = queue.Queue()
        self.stop_event = threading.Event()

        self.sim_step = 0
        self.demo_trajectory_var = tk.BooleanVar(value=False)

        # 1. 載入 YOLO 手部專用模型與 LSTM 時序模型
        self.model_manager = SurgicalModelManager(
            yolo_weight_path="yolov8n_surgical.pt",
            lstm_weight_path="lstm_gesture_model.pt"
        )

        # 2. 建立暗色系 GUI 元件
        self._build_dark_gui()

        # 3. 初始化 OpenCV 攝影機
        self.cap = None
        self.camera_available = False
        self.camera_error_msg = ""
        self._init_camera()

        # 4. 啟動背景語音辨識執行緒
        self.voice_worker = VoiceRecognitionWorker(self.ui_queue, self.stop_event)
        self.voice_worker.start()

        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.update_loop()

    def _init_camera(self):
        """嘗試開啟預設攝影機 (index 0)，若失敗則在 GUI 顯示防呆畫面"""
        try:
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY)
            if cap is not None and cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                ret, test_frame = cap.read()
                if ret and test_frame is not None:
                    self.cap = cap
                    self.camera_available = True
                    self.lbl_cam_status.config(
                        text="● 攝影機狀態：連線正常 — 請將「手部 (Hand)」伸入畫面進行動態手勢辨識",
                        fg=self.COLOR_ACCENT_GREEN
                    )
                    return
                cap.release()

            self.camera_available = False
            self.camera_error_msg = "無法讀取攝影機訊號 (設備未連接或被其他程式佔用)"
        except Exception as e:
            self.camera_available = False
            self.camera_error_msg = f"攝影機初始化異常: {e}"

        self.demo_trajectory_var.set(True)
        self.lbl_cam_status.config(
            text=f"▲ 攝影機防呆保護：{self.camera_error_msg} (已自動啟用模擬手勢軌跡)",
            fg=self.COLOR_ACCENT_AMBER
        )

    def _build_dark_gui(self):
        """建構雙欄式暗色系 Tkinter 醫療監控介面"""
        header_frame = tk.Frame(self.root, bg=self.COLOR_BG_PANEL, height=64, highlightthickness=1, highlightbackground=self.COLOR_BORDER)
        header_frame.pack(side=tk.TOP, fill=tk.X, padx=14, pady=(12, 6))
        header_frame.pack_propagate(False)

        title_lbl = tk.Label(
            header_frame,
            text="✚ 手術室器械手勢與語音雙模態辨識系統",
            font=("Microsoft JhengHei UI", 17, "bold"),
            fg=self.COLOR_TEXT_PRIMARY,
            bg=self.COLOR_BG_PANEL
        )
        title_lbl.pack(side=tk.LEFT, padx=18)

        subtitle_lbl = tk.Label(
            header_frame,
            text="YOLOv8 Hand Detection  ×  PyTorch LSTM (15-Frame Buffer)  ×  Google Speech API (zh-TW)",
            font=("Consolas", 10),
            fg=self.COLOR_ACCENT_CYAN,
            bg=self.COLOR_BG_PANEL
        )
        subtitle_lbl.pack(side=tk.RIGHT, padx=18)

        main_container = tk.Frame(self.root, bg=self.COLOR_BG_MAIN)
        main_container.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=14, pady=6)

        # 左側：即時影像與手部軌跡疊加區
        left_panel = tk.Frame(
            main_container,
            bg=self.COLOR_BG_PANEL,
            highlightthickness=1,
            highlightbackground=self.COLOR_BORDER
        )
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        cam_header = tk.Frame(left_panel, bg=self.COLOR_BG_PANEL)
        cam_header.pack(side=tk.TOP, fill=tk.X, padx=14, pady=(10, 4))

        tk.Label(
            cam_header,
            text="即時手部偵測 (Hand Only) 與 15 幀連續手勢軌跡視窗",
            font=("Microsoft JhengHei UI", 12, "bold"),
            fg=self.COLOR_ACCENT_CYAN,
            bg=self.COLOR_BG_PANEL
        ).pack(side=tk.LEFT)

        sim_chk = tk.Checkbutton(
            cam_header,
            text="啟用模擬手部軌跡 (Demo Mode)",
            variable=self.demo_trajectory_var,
            font=("Microsoft JhengHei UI", 9),
            fg=self.COLOR_TEXT_PRIMARY,
            bg=self.COLOR_BG_PANEL,
            selectcolor=self.COLOR_BG_CARD,
            activebackground=self.COLOR_BG_PANEL,
            activeforeground=self.COLOR_ACCENT_CYAN
        )
        sim_chk.pack(side=tk.RIGHT)

        self.lbl_cam_status = tk.Label(
            left_panel,
            text="● 攝影機狀態：正在初始化...",
            font=("Microsoft JhengHei UI", 9),
            fg=self.COLOR_TEXT_MUTED,
            bg=self.COLOR_BG_PANEL,
            anchor="w"
        )
        self.lbl_cam_status.pack(side=tk.TOP, fill=tk.X, padx=14, pady=(0, 6))

        self.video_label = tk.Label(left_panel, bg=self.COLOR_BG_CARD, bd=0)
        self.video_label.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=14, pady=(0, 10))

        buffer_footer = tk.Frame(left_panel, bg=self.COLOR_BG_CARD, highlightthickness=1, highlightbackground=self.COLOR_BORDER)
        buffer_footer.pack(side=tk.BOTTOM, fill=tk.X, padx=14, pady=(0, 12))

        self.lbl_buffer_count = tk.Label(
            buffer_footer,
            text=f"時序滑動視窗 (Deque Buffer): 0 / {SEQ_LEN} 幀",
            font=("Consolas", 10, "bold"),
            fg=self.COLOR_ACCENT_CYAN,
            bg=self.COLOR_BG_CARD
        )
        self.lbl_buffer_count.pack(side=tk.LEFT, padx=10, pady=6)

        self.lbl_model_badges = tk.Label(
            buffer_footer,
            text=f"YOLO: {self.model_manager.yolo_status_msg}  |  LSTM: {self.model_manager.lstm_status_msg}",
            font=("Microsoft JhengHei UI", 8),
            fg=self.COLOR_ACCENT_AMBER if (self.model_manager.yolo_is_mock or self.model_manager.lstm_is_mock) else self.COLOR_ACCENT_GREEN,
            bg=self.COLOR_BG_CARD
        )
        self.lbl_model_badges.pack(side=tk.RIGHT, padx=10, pady=6)

        # 右側：狀態監控面板
        right_panel = tk.Frame(main_container, bg=self.COLOR_BG_MAIN, width=460)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y, padx=(8, 0))
        right_panel.pack_propagate(False)

        # --- 區塊 A：即時影像比對區 ---
        vision_card = tk.Frame(
            right_panel,
            bg=self.COLOR_BG_PANEL,
            highlightthickness=1,
            highlightbackground=self.COLOR_BORDER
        )
        vision_card.pack(side=tk.TOP, fill=tk.X, pady=(0, 10))

        tk.Label(
            vision_card,
            text="◈ 即時影像比對區 (手部 YOLO + LSTM 時序推論)",
            font=("Microsoft JhengHei UI", 12, "bold"),
            fg=self.COLOR_ACCENT_CYAN,
            bg=self.COLOR_BG_PANEL,
            anchor="w"
        ).pack(side=tk.TOP, fill=tk.X, padx=14, pady=(12, 8))

        self._create_metric_row(
            vision_card,
            title="目前動態手勢預測 (Dynamic Gesture):",
            attr_name="lbl_gesture_motion",
            default_text="請將手伸入鏡頭，收集 15 幀手部軌跡...",
            value_color=self.COLOR_TEXT_PRIMARY,
            font_size=12
        )

        self._create_metric_row(
            vision_card,
            title="資料庫比對結果 (Matched Instrument):",
            attr_name="lbl_gesture_instrument",
            default_text="等待手勢指令",
            value_color=self.COLOR_ACCENT_GREEN,
            font_size=15,
            bold=True
        )

        self.lbl_instrument_desc = tk.Label(
            vision_card,
            text="STANDBY | 系統持續鎖定手部軌跡中...",
            font=("Microsoft JhengHei UI", 9),
            fg=self.COLOR_TEXT_MUTED,
            bg=self.COLOR_BG_PANEL,
            anchor="w"
        )
        self.lbl_instrument_desc.pack(side=tk.TOP, fill=tk.X, padx=16, pady=(0, 8))

        conf_frame = tk.Frame(vision_card, bg=self.COLOR_BG_CARD)
        conf_frame.pack(side=tk.TOP, fill=tk.X, padx=14, pady=(0, 12))

        tk.Label(
            conf_frame,
            text="模型信心度 (LSTM Confidence):",
            font=("Microsoft JhengHei UI", 9),
            fg=self.COLOR_TEXT_MUTED,
            bg=self.COLOR_BG_CARD
        ).pack(side=tk.LEFT, padx=10, pady=8)

        self.lbl_gesture_conf = tk.Label(
            conf_frame,
            text="0.0 %",
            font=("Consolas", 14, "bold"),
            fg=self.COLOR_ACCENT_CYAN,
            bg=self.COLOR_BG_CARD
        )
        self.lbl_gesture_conf.pack(side=tk.RIGHT, padx=12, pady=8)

        # --- 區塊 B：語音指令區 ---
        voice_card = tk.Frame(
            right_panel,
            bg=self.COLOR_BG_PANEL,
            highlightthickness=1,
            highlightbackground=self.COLOR_BORDER
        )
        voice_card.pack(side=tk.TOP, fill=tk.X, pady=(0, 10))

        tk.Label(
            voice_card,
            text="◈ 語音指令區 (背景執行緒監聽 zh-TW)",
            font=("Microsoft JhengHei UI", 12, "bold"),
            fg=self.COLOR_ACCENT_CYAN,
            bg=self.COLOR_BG_PANEL,
            anchor="w"
        ).pack(side=tk.TOP, fill=tk.X, padx=14, pady=(12, 6))

        self.lbl_voice_status = tk.Label(
            voice_card,
            text="● 正在初始化麥克風與環境音校正...",
            font=("Microsoft JhengHei UI", 9),
            fg=self.COLOR_ACCENT_AMBER,
            bg=self.COLOR_BG_PANEL,
            anchor="w",
            wraplength=420,
            justify=tk.LEFT
        )
        self.lbl_voice_status.pack(side=tk.TOP, fill=tk.X, padx=14, pady=(0, 8))

        self._create_metric_row(
            voice_card,
            title="辨識到的口令 (Recognized Command):",
            attr_name="lbl_voice_transcript",
            default_text="尚未收到語音口令",
            value_color=self.COLOR_TEXT_PRIMARY,
            font_size=12
        )

        self._create_metric_row(
            voice_card,
            title="語音映射器械 (Voice Keyword Match):",
            attr_name="lbl_voice_instrument",
            default_text="等待口令 (刀 / 剪 / 鉗 / 鑷 / 針 / 線)",
            value_color=self.COLOR_ACCENT_GREEN,
            font_size=14,
            bold=True
        )

        vconf_frame = tk.Frame(voice_card, bg=self.COLOR_BG_CARD)
        vconf_frame.pack(side=tk.TOP, fill=tk.X, padx=14, pady=(0, 12))

        tk.Label(
            vconf_frame,
            text="語音信心度 (Speech Confidence):",
            font=("Microsoft JhengHei UI", 9),
            fg=self.COLOR_TEXT_MUTED,
            bg=self.COLOR_BG_CARD
        ).pack(side=tk.LEFT, padx=10, pady=8)

        self.lbl_voice_conf = tk.Label(
            vconf_frame,
            text="-- %",
            font=("Consolas", 14, "bold"),
            fg=self.COLOR_ACCENT_CYAN,
            bg=self.COLOR_BG_CARD
        )
        self.lbl_voice_conf.pack(side=tk.RIGHT, padx=12, pady=8)

        # --- 區塊 C：手部動態手勢與語音操作指南 ---
        ref_card = tk.Frame(
            right_panel,
            bg=self.COLOR_BG_PANEL,
            highlightthickness=1,
            highlightbackground=self.COLOR_BORDER
        )
        ref_card.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        tk.Label(
            ref_card,
            text="◈ 手部動態手勢與語音口令對照表",
            font=("Microsoft JhengHei UI", 10, "bold"),
            fg=self.COLOR_TEXT_MUTED,
            bg=self.COLOR_BG_PANEL,
            anchor="w"
        ).pack(side=tk.TOP, fill=tk.X, padx=14, pady=(10, 4))

        ref_text = (
            "1. 鑷子 (Adson Forceps)   ｜ 手勢: 短促上下捏取點放 ｜ 口令:「鑷」\n"
            "2. 手術剪 (Scissors)      ｜ 手勢: 左右反覆開合剪切 ｜ 口令:「剪」\n"
            "3. 手術刀 (#3 Scalpel)    ｜ 手勢: 由上往下劃一刀   ｜ 口令:「刀」\n"
            "4. 止血鉗 (Kelly Hemostat)｜ 手勢: 手掌大幅開闔握夾 ｜ 口令:「鉗」\n"
            "5. 持針器 (Mayo-Hegar)    ｜ 手勢: 手腕畫圓旋轉扭動 ｜ 口令:「針」\n"
            "6. 縫線 (Suture)          ｜ 手勢: 水平向側/向後拉扯｜ 口令:「線」"
        )
        tk.Label(
            ref_card,
            text=ref_text,
            font=("Microsoft JhengHei UI", 9),
            fg=self.COLOR_TEXT_PRIMARY,
            bg=self.COLOR_BG_CARD,
            justify=tk.LEFT,
            anchor="nw",
            padx=10,
            pady=8
        ).pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=14, pady=(0, 12))

    def _create_metric_row(self, parent, title, attr_name, default_text, value_color, font_size=12, bold=False):
        box = tk.Frame(parent, bg=self.COLOR_BG_CARD)
        box.pack(side=tk.TOP, fill=tk.X, padx=14, pady=(0, 8))

        tk.Label(
            box,
            text=title,
            font=("Microsoft JhengHei UI", 9),
            fg=self.COLOR_TEXT_MUTED,
            bg=self.COLOR_BG_CARD,
            anchor="w"
        ).pack(side=tk.TOP, fill=tk.X, padx=10, pady=(6, 2))

        font_style = ("Microsoft JhengHei UI", font_size, "bold") if bold else ("Microsoft JhengHei UI", font_size)
        val_lbl = tk.Label(
            box,
            text=default_text,
            font=font_style,
            fg=value_color,
            bg=self.COLOR_BG_CARD,
            anchor="w"
        )
        val_lbl.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(0, 8))
        setattr(self, attr_name, val_lbl)

    def _generate_fallback_or_demo_frame(self):
        h, w = 480, 640
        frame = np.full((h, w, 3), (30, 23, 15), dtype=np.uint8)
        for x in range(0, w, 40):
            cv2.line(frame, (x, 0), (x, h), (45, 35, 25), 1)
        for y in range(0, h, 40):
            cv2.line(frame, (0, y), (w, y), (45, 35, 25), 1)
        return frame

    def _inject_simulated_hand_motion(self, frame_bgr):
        """模擬手部移動特徵與座標 (當勾選 Demo Mode 時使用)"""
        h, w, _ = frame_bgr.shape
        self.sim_step += 1
        t = self.sim_step * 0.15

        mode = (self.sim_step // 75) % 6
        bw, bh = 110, 130
        if mode == 0:
            # 模擬手術刀：由上往下劃一刀
            cx = int(w * 0.5)
            cy = int(h * 0.20 + ((self.sim_step % 30) / 30.0) * (h * 0.55))
        elif mode == 1:
            # 模擬縫線：水平向後拉扯
            cx = int(w * 0.78 - ((self.sim_step % 30) / 30.0) * (w * 0.55))
            cy = int(h * 0.5)
        elif mode == 2:
            # 模擬持針器：手腕畫圓旋轉
            cx = int(w * 0.5 + 100 * math.cos(t * 1.8))
            cy = int(h * 0.5 + 90 * math.sin(t * 1.8))
        elif mode == 3:
            # 模擬止血鉗：手掌大幅開闔
            cx, cy = int(w * 0.5), int(h * 0.5)
            bw = int(110 + 45 * math.sin(t * 3.0))
            bh = int(130 - 35 * math.sin(t * 3.0))
        elif mode == 4:
            # 模擬手術剪：左右反覆剪切
            cx = int(w * 0.5 + 45 * math.sin(t * 3.5))
            cy = int(h * 0.5)
        else:
            # 模擬鑷子：短促上下點放
            cx = int(w * 0.5)
            cy = int(h * 0.5 + 28 * math.sin(t * 4.0))

        x1, y1 = max(0, cx - bw // 2), max(0, cy - bh // 2)
        x2, y2 = min(w, cx + bw // 2), min(h, cy + bh // 2)
        cx_norm, cy_norm = cx / float(w), cy / float(h)
        bw_norm, bh_norm = (x2 - x1) / float(w), (y2 - y1) / float(h)

        if self.prev_hand_state is not None:
            vx = cx_norm - self.prev_hand_state["cx_norm"]
            vy = cy_norm - self.prev_hand_state["cy_norm"]
            dw = bw_norm - self.prev_hand_state["bw_norm"]
            dh = bh_norm - self.prev_hand_state["bh_norm"]
        else:
            vx, vy, dw, dh = 0.0, 0.0, 0.0, 0.0

        state = {"cx_norm": cx_norm, "cy_norm": cy_norm, "bw_norm": bw_norm, "bh_norm": bh_norm}
        feature_vec = encode_hand_bbox_to_63_features(cx_norm, cy_norm, bw_norm, bh_norm, vx, vy, dw, dh)

        det_info = {
            "detected": True,
            "bbox": (x1, y1, x2, y2),
            "center": (cx, cy),
            "size_norm": (bw_norm, bh_norm),
            "state": state,
            "label": "Simulated Hand (Demo)",
            "conf": 0.96,
            "landmarks": None
        }
        return feature_vec, det_info

    def _draw_overlays(self, frame_bgr, det_info, current_instrument):
        """在畫面上疊加手部 YOLO 偵測框、21 節點骨架與 15 幀連續手勢軌跡線"""
        h, w, _ = frame_bgr.shape

        # 1. 繪製過去 15 幀的連續手部軌跡線
        pts = list(self.trajectory_points)
        if len(pts) >= 2:
            for i in range(1, len(pts)):
                if pts[i - 1] is None or pts[i] is None:
                    continue
                thickness = max(2, int((i / float(SEQ_LEN)) * 6))
                color = (248, 189, 56) if i < len(pts) - 3 else (94, 197, 34)
                cv2.line(frame_bgr, pts[i - 1], pts[i], color, thickness, cv2.LINE_AA)

            last_pt = pts[-1]
            cv2.circle(frame_bgr, last_pt, 6, (0, 255, 255), -1, cv2.LINE_AA)

        # 2. 繪製手部 21 節點 (若有啟用 MediaPipe)
        if det_info.get("landmarks"):
            for pt in det_info["landmarks"]:
                cv2.circle(frame_bgr, pt, 3, (56, 189, 248), -1, cv2.LINE_AA)

        # 3. 繪製手部專用 YOLO 偵測框
        if det_info.get("detected") and det_info.get("bbox") is not None:
            x1, y1, x2, y2 = det_info["bbox"]
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (34, 197, 94), 2)
            tag = f"{det_info['label']} {det_info['conf'] * 100:.0f}%"
            cv2.rectangle(frame_bgr, (x1, max(0, y1 - 24)), (min(w, x1 + 210), y1), (34, 197, 94), -1)
            cv2.putText(
                frame_bgr,
                tag,
                (x1 + 6, max(16, y1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (15, 23, 42),
                2,
                cv2.LINE_AA
            )

        # 4. 使用 Pillow 繪製左上角中文 HUD
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(frame_rgb)
        draw = ImageDraw.Draw(pil_img)

        try:
            font_hud = ImageFont.truetype("msjhbd.ttc", 16)
            font_small = ImageFont.truetype("msjh.ttc", 13)
        except IOError:
            font_hud = ImageFont.load_default()
            font_small = ImageFont.load_default()

        hud_box = (12, 12, 365, 68)
        draw.rectangle(hud_box, fill=(15, 23, 42), outline=(56, 189, 248), width=1)
        draw.text((22, 18), f"手勢辨識器械: {current_instrument}", font=font_hud, fill=(34, 197, 94))
        hand_status = "已鎖定手部 (Hand Tracked)" if det_info.get("detected") else "請將手伸入鏡頭範圍..."
        draw.text(
            (22, 42),
            f"{hand_status} | 視窗: {len(self.feature_buffer)}/{SEQ_LEN} 幀",
            font=font_small,
            fill=(148, 163, 184)
        )

        if not self.camera_available:
            warn_box = (12, h - 54, w - 12, h - 12)
            draw.rectangle(warn_box, fill=(45, 20, 20), outline=(239, 68, 68), width=1)
            draw.text(
                (22, h - 42),
                f"[攝影機防呆模式] {self.camera_error_msg} — 目前顯示模擬手部動態軌跡",
                font=font_small,
                fill=(252, 165, 165)
            )

        return pil_img

    def _process_voice_queue(self):
        while not self.ui_queue.empty():
            try:
                msg = self.ui_queue.get_nowait()
                if msg.get("type") == "voice_update":
                    status = msg.get("status", "")
                    is_err = msg.get("is_error", False)
                    self.lbl_voice_status.config(
                        text=f"● [{msg.get('timestamp', '')}] {status}",
                        fg=self.COLOR_ACCENT_RED if is_err else self.COLOR_ACCENT_AMBER
                    )
                    if msg.get("transcript") is not None:
                        self.lbl_voice_transcript.config(text=f"「{msg['transcript']}」")
                    if msg.get("matched_instrument") is not None:
                        inst = msg["matched_instrument"]
                        is_valid_match = any(inst == v for v in VOICE_KEYWORD_MAP.values())
                        self.lbl_voice_instrument.config(
                            text=inst,
                            fg=self.COLOR_ACCENT_GREEN if is_valid_match else self.COLOR_TEXT_MUTED
                        )
                    if msg.get("confidence") is not None:
                        conf_val = msg["confidence"]
                        self.lbl_voice_conf.config(
                            text=f"{conf_val:.1f} %" if conf_val > 0 else "-- %"
                        )
            except queue.Empty:
                break

    def update_loop(self):
        if self.stop_event.is_set():
            return

        self._process_voice_queue()

        frame_bgr = None
        if self.camera_available and self.cap is not None:
            ret, raw_frame = self.cap.read()
            if ret and raw_frame is not None:
                frame_bgr = cv2.flip(raw_frame, 1)
            else:
                self.camera_available = False
                self.camera_error_msg = "攝影機訊號中斷"
                self.demo_trajectory_var.set(True)

        if frame_bgr is None:
            frame_bgr = self._generate_fallback_or_demo_frame()

        # 擷取手部 (Hand) 偵測框與 63 維動態特徵
        if self.demo_trajectory_var.get() or not self.camera_available:
            feature_vec, det_info = self._inject_simulated_hand_motion(frame_bgr)
        else:
            feature_vec, det_info = self.model_manager.extract_frame_features(frame_bgr, self.prev_hand_state)

        if feature_vec is not None and det_info.get("detected"):
            self.feature_buffer.append(feature_vec)
            self.trajectory_points.append(det_info.get("center"))
            self.bbox_sizes.append(det_info.get("size_norm", (0.2, 0.2)))
            self.prev_hand_state = det_info.get("state")
        else:
            # 若畫面中未偵測到手部，逐步清空舊軌跡並重置狀態
            if len(self.trajectory_points) > 0:
                self.trajectory_points.popleft()
            if len(self.feature_buffer) > 0:
                self.feature_buffer.popleft()
            if len(self.bbox_sizes) > 0:
                self.bbox_sizes.popleft()
            self.prev_hand_state = None

        self.lbl_buffer_count.config(
            text=f"時序滑動視窗 (Deque Buffer): {len(self.feature_buffer)} / {SEQ_LEN} 幀"
        )

        # 當收集滿 15 幀手部特徵時，送入 LSTM 進行動態手勢推論
        current_inst_name = getattr(self, "_last_inst_name", "等待手勢指令")
        if len(self.feature_buffer) == SEQ_LEN:
            pred_cls, conf_pct = self.model_manager.predict_gesture_sequence(
                self.feature_buffer,
                self.trajectory_points,
                self.bbox_sizes
            )
            cls_info = GESTURE_CLASSES.get(pred_cls, GESTURE_CLASSES[6])
            current_inst_name = cls_info["instrument"]
            self._last_inst_name = current_inst_name

            self.lbl_gesture_motion.config(text=cls_info["gesture"])
            self.lbl_gesture_instrument.config(
                text=cls_info["instrument"],
                fg=self.COLOR_ACCENT_CYAN if pred_cls == 6 else self.COLOR_ACCENT_GREEN
            )
            self.lbl_instrument_desc.config(text=f"{cls_info['code']} ｜ {cls_info['desc']}")
            self.lbl_gesture_conf.config(text=f"{conf_pct:.1f} %")

        pil_img = self._draw_overlays(frame_bgr, det_info, current_inst_name)

        lbl_w = self.video_label.winfo_width()
        lbl_h = self.video_label.winfo_height()
        if lbl_w > 100 and lbl_h > 100:
            pil_img = pil_img.resize((lbl_w, lbl_h), Image.Resampling.BILINEAR)

        self.tk_img = ImageTk.PhotoImage(image=pil_img)
        self.video_label.config(image=self.tk_img)

        self.root.after(33, self.update_loop)

    def on_closing(self):
        self.stop_event.set()
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()
        self.root.destroy()


def main():
    print("=" * 72)
    print("啟動【手術室器械手勢與語音雙模態辨識系統 (Hand-Centric Edition)】...")
    print("=" * 72)
    root = tk.Tk()
    app = SurgicalRecognitionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
