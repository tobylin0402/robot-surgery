import math
import os
import threading
import time
import urllib.request
import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, ImageDraw, ImageFont, ImageTk
import speech_recognition as sr


class GestureClassifier:
    """基於 MediaPipe 21 個 3D 手部關鍵點的幾何規則手勢分類器（相容新舊版 MediaPipe）"""

    ZONES = ("propure", "盤", "中立")

    @staticmethod
    def _dist_2d(p1, p2) -> float:
        return math.hypot(p1.x - p2.x, p1.y - p2.y)

    @staticmethod
    def _dist_3d(p1, p2) -> float:
        return math.sqrt((p1.x - p2.x) ** 2 + (p1.y - p2.y) ** 2 + (p1.z - p2.z) ** 2)

    @staticmethod
    def _angle_deg(a, b, c) -> float:
        """計算以 b 為頂點的夾角 ∠ABC (度數 0~180)"""
        ba = (a.x - b.x, a.y - b.y, a.z - b.z)
        bc = (c.x - b.x, c.y - b.y, c.z - b.z)
        dot = ba[0] * bc[0] + ba[1] * bc[1] + ba[2] * bc[2]
        mag_ba = math.sqrt(sum(v * v for v in ba))
        mag_bc = math.sqrt(sum(v * v for v in bc))
        if mag_ba * mag_bc < 1e-6:
            return 0.0
        cos_val = max(-1.0, min(1.0, dot / (mag_ba * mag_bc)))
        return math.degrees(math.acos(cos_val))

    @classmethod
    def get_zone(cls, hand_landmarks) -> tuple[str, float, float]:
        """
        根據手掌中心 (手腕 0 與中指根部 9 的中心點) 判斷手位於哪一格：
        左 (0 ~ 1/3): propure
        中 (1/3 ~ 2/3): 盤
        右 (2/3 ~ 1): 中立
        回傳: (區域名稱, 中心點 x, 中心點 y)
        """
        lm = hand_landmarks.landmark if hasattr(hand_landmarks, "landmark") else hand_landmarks
        cx = (lm[0].x + lm[9].x) * 0.5
        cy = (lm[0].y + lm[9].y) * 0.5
        if cx < 1.0 / 3.0:
            return cls.ZONES[0], cx, cy
        elif cx < 2.0 / 3.0:
            return cls.ZONES[1], cx, cy
        else:
            return cls.ZONES[2], cx, cy

    @classmethod
    def classify(cls, hand_landmarks) -> tuple[str, int]:
        """
        輸入: MediaPipe NormalizedLandmarkList (舊版) 或 list[NormalizedLandmark] (新版 Tasks API)
        輸出: (預測器械名稱, 信心度 0~100)
        """
        lm = hand_landmarks.landmark if hasattr(hand_landmarks, "landmark") else hand_landmarks
        wrist = lm[0]

        # 手掌基準尺度：手腕(0) 到 中指掌指關節(9) 的距離，用於正規化不同遠近的手部距離
        palm_scale = max(cls._dist_2d(wrist, lm[9]), 1e-4)

        # 各指尖與關節正規化距離
        thumb_index_dist = cls._dist_2d(lm[4], lm[8]) / palm_scale
        index_middle_dist = cls._dist_2d(lm[8], lm[12]) / palm_scale

        # 計算四指 PIP 關節彎曲角度 (越大代表越伸直，180度為完全筆直)
        index_angle = cls._angle_deg(lm[5], lm[6], lm[8])
        middle_angle = cls._angle_deg(lm[9], lm[10], lm[12])
        ring_angle = cls._angle_deg(lm[13], lm[14], lm[16])
        pinky_angle = cls._angle_deg(lm[17], lm[18], lm[20])

        # 指尖到手腕的正規化距離（輔助判斷伸展/收起/半彎）
        d_index_w = cls._dist_2d(lm[8], wrist) / palm_scale
        d_middle_w = cls._dist_2d(lm[12], wrist) / palm_scale
        d_ring_w = cls._dist_2d(lm[16], wrist) / palm_scale
        d_pinky_w = cls._dist_2d(lm[20], wrist) / palm_scale
        d_thumb_index_pip = cls._dist_2d(lm[4], lm[6]) / palm_scale

        # 判斷手指伸展狀態
        index_extended = index_angle > 155 and d_index_w > 1.45
        middle_extended = middle_angle > 155 and d_middle_w > 1.45
        ring_folded = ring_angle < 135 or d_ring_w < 1.35
        pinky_folded = pinky_angle < 135 or d_pinky_w < 1.35
        pinky_extended = pinky_angle > 148 and d_pinky_w > 1.38

        # ---------------------------------------------------------------------
        # 規則 2：手術剪 (Scissors / Metzenbaum / Mayo)
        # 食指與中指伸直且呈 V 字型開合，無名指與小指收起
        # ---------------------------------------------------------------------
        if index_extended and middle_extended and ring_folded and pinky_folded:
            if index_middle_dist > 0.28:
                spread_score = min(1.0, (index_middle_dist - 0.25) / 0.45)
                conf = int(82 + spread_score * 16)
                return "手術剪 (Scissors)", min(98, max(75, conf))

        # ---------------------------------------------------------------------
        # 規則 1 & 規則 5：拇指與食指捏合 / 扣合 (區分「鑷子」與「持針器」)
        # ---------------------------------------------------------------------
        if thumb_index_dist < 0.42:
            # 規則 5：持針器 (Mayo-Hegar)
            # 拇指與食指扣合，且小指微開/伸展或手腕旋轉姿態
            wrist_rotated = abs(lm[5].z - lm[17].z) > 0.045
            if pinky_extended and (ring_folded or wrist_rotated):
                pinch_closeness = max(0.0, 1.0 - (thumb_index_dist / 0.42))
                conf = int(80 + pinch_closeness * 16)
                return "持針器 (Mayo-Hegar)", min(96, max(75, conf))

            # 規則 1：鑷子 (Adson Forceps)
            # 拇指指尖 (4) 與食指指尖 (8) 捏合，其餘手指未完全伸展
            others_not_fully_extended = not (middle_extended and not ring_folded and pinky_extended)
            if others_not_fully_extended:
                pinch_closeness = max(0.0, 1.0 - (thumb_index_dist / 0.42))
                conf = int(84 + pinch_closeness * 15)
                return "鑷子 (Adson Forceps)", min(99, max(78, conf))

        # ---------------------------------------------------------------------
        # 規則 3：手術刀 (#3 Scalpel)
        # 食指單獨伸直模擬下切握筆，其餘手指半握，掌心朝下（或食指朝前下斜指）
        # ---------------------------------------------------------------------
        middle_folded_or_semi = middle_angle < 145 or d_middle_w < d_index_w * 0.82
        if index_extended and middle_folded_or_semi and ring_folded and pinky_folded:
            palm_down_factor = 1.0 if (lm[8].y > lm[5].y - 0.08 or lm[5].z < lm[0].z) else 0.7
            straightness = min(1.0, (index_angle - 150) / 28.0)
            conf = int((78 + straightness * 18) * palm_down_factor)
            return "手術刀 (#3 Scalpel)", min(97, max(72, conf))

        # ---------------------------------------------------------------------
        # 規則 4：止血鉗 (Kelly Hemostat)
        # 五指呈半屈抓握弧形（非緊握死拳，拇指微收扣合）
        # ---------------------------------------------------------------------
        semi_curled_count = sum([
            80 <= index_angle <= 152,
            80 <= middle_angle <= 152,
            75 <= ring_angle <= 150,
            75 <= pinky_angle <= 150,
        ])
        not_tight_fist = (d_index_w > 0.92 and d_middle_w > 0.92)
        thumb_tucked = d_thumb_index_pip < 0.65

        if semi_curled_count >= 3 and not_tight_fist and thumb_tucked:
            conf = int(76 + (semi_curled_count / 4.0) * 18)
            return "止血鉗 (Kelly Hemostat)", min(95, max(75, conf))

        # ---------------------------------------------------------------------
        # 規則 6：未符合特定器械特徵時
        # ---------------------------------------------------------------------
        return "等待手勢指令", 15


class MediaPipeHandTracker:
    """
    相容封裝層（支援雙手同時偵測 max_num_hands=2）：
    - 自動支援新版 MediaPipe (1.x / >=0.10.30) 的 `mp.tasks.python.vision.HandLandmarker`
    - 同時向下相容舊版 MediaPipe (<=0.10.21) 的 `mp.solutions.hands`
    """

    MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    )
    MODEL_FILENAME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

    def __init__(self, max_hands: int = 2):
        self.max_hands = max_hands
        self.use_legacy = hasattr(mp, "solutions") and hasattr(mp.solutions, "hands")
        self.detector = None

        if self.use_legacy:
            self.mp_hands = mp.solutions.hands
            self.mp_drawing = mp.solutions.drawing_utils
            self.detector = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=self.max_hands,
                model_complexity=1,
                min_detection_confidence=0.60,
                min_tracking_confidence=0.55,
            )
            self.landmark_spec = self.mp_drawing.DrawingSpec(color=(0, 255, 120), thickness=2, circle_radius=4)
            self.connection_spec = self.mp_drawing.DrawingSpec(color=(0, 220, 60), thickness=2, circle_radius=2)
        else:
            from mediapipe.tasks.python import BaseOptions, vision

            self.vision = vision
            self.mp_drawing = vision.drawing_utils
            self.hand_connections = vision.HandLandmarksConnections.HAND_CONNECTIONS
            self.landmark_spec = self.mp_drawing.DrawingSpec(color=(0, 255, 120), thickness=2, circle_radius=4)
            self.connection_spec = self.mp_drawing.DrawingSpec(color=(0, 220, 60), thickness=2, circle_radius=2)

            self._ensure_task_model()
            with open(self.MODEL_FILENAME, "rb") as f:
                model_bytes = f.read()

            options = vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=model_bytes),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=self.max_hands,
                min_hand_detection_confidence=0.60,
                min_hand_presence_confidence=0.55,
                min_tracking_confidence=0.55,
            )
            self.detector = vision.HandLandmarker.create_from_options(options)
            self._last_ts_ms = 0

    def _ensure_task_model(self):
        """若使用新版 MediaPipe Tasks API 且本地尚無 hand_landmarker.task，自動下載官方模型"""
        if not os.path.exists(self.MODEL_FILENAME) or os.path.getsize(self.MODEL_FILENAME) < 1024:
            print(f"[系統資訊] 偵測到新版 MediaPipe ({mp.__version__})，正在下載官方手部模型 hand_landmarker.task ...")
            urllib.request.urlretrieve(self.MODEL_URL, self.MODEL_FILENAME)
            print(f"[系統資訊] 模型已儲存至: {self.MODEL_FILENAME}")

    @staticmethod
    def _translate_handedness(raw_label: str, is_legacy: bool) -> str:
        """
        將 MediaPipe 的 Left/Right 轉為鏡像畫面中使用者對應的左/右手名稱
        注意：新版 Tasks API 預設輸入為未翻轉相機視角，因此在水平翻轉後的影像上：
        畫面左側的手會被 Tasks API 標為 Right，對照鏡像使用者本身其實是「左手」
        """
        label = (raw_label or "").strip().lower()
        if is_legacy:
            if label == "left":
                return "左手"
            elif label == "right":
                return "右手"
        else:
            if label == "right":
                return "左手"
            elif label == "left":
                return "右手"
        return "手部"

    def process_and_draw(self, rgb_frame) -> list[dict]:
        """
        偵測最多兩隻手的關鍵點，並在 rgb_frame 上繪製綠色骨架
        回傳 list[dict]，依手部在畫面的 X 座標由左到右排序，每個元素包含:
          - 'landmarks': 21 個關鍵點
          - 'hand_label': '左手' / '右手'
          - 'zone': 'propure' / '盤' / '中立'
          - 'instrument': 辨識器械名稱
          - 'confidence': 信心度 (0~100)
          - 'cx': 手掌中心 x (0~1)
          - 'cy': 手掌中心 y (0~1)
        """
        detected_hands = []

        if self.use_legacy:
            rgb_frame.flags.writeable = False
            results = self.detector.process(rgb_frame)
            rgb_frame.flags.writeable = True
            if results.multi_hand_landmarks:
                handedness_list = results.multi_handedness or []
                for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    self.mp_drawing.draw_landmarks(
                        rgb_frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.landmark_spec,
                        self.connection_spec,
                    )
                    raw_label = ""
                    if idx < len(handedness_list) and handedness_list[idx].classification:
                        raw_label = handedness_list[idx].classification[0].label
                    hand_label = self._translate_handedness(raw_label, is_legacy=True)
                    zone, cx, cy = GestureClassifier.get_zone(hand_landmarks)
                    instrument, conf = GestureClassifier.classify(hand_landmarks)
                    detected_hands.append({
                        "landmarks": hand_landmarks,
                        "hand_label": hand_label,
                        "zone": zone,
                        "instrument": instrument,
                        "confidence": conf,
                        "cx": cx,
                        "cy": cy,
                    })
        else:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            ts_ms = int(time.monotonic() * 1000)
            if ts_ms <= self._last_ts_ms:
                ts_ms = self._last_ts_ms + 1
            self._last_ts_ms = ts_ms

            results = self.detector.detect_for_video(mp_image, ts_ms)
            if results.hand_landmarks:
                handedness_list = results.handedness or []
                for idx, hand_landmarks in enumerate(results.hand_landmarks):
                    self.mp_drawing.draw_landmarks(
                        rgb_frame,
                        hand_landmarks,
                        self.hand_connections,
                        self.landmark_spec,
                        self.connection_spec,
                    )
                    raw_label = ""
                    if idx < len(handedness_list) and len(handedness_list[idx]) > 0:
                        raw_label = handedness_list[idx][0].category_name or handedness_list[idx][0].display_name
                    hand_label = self._translate_handedness(raw_label, is_legacy=False)
                    zone, cx, cy = GestureClassifier.get_zone(hand_landmarks)
                    instrument, conf = GestureClassifier.classify(hand_landmarks)
                    detected_hands.append({
                        "landmarks": hand_landmarks,
                        "hand_label": hand_label,
                        "zone": zone,
                        "instrument": instrument,
                        "confidence": conf,
                        "cx": cx,
                        "cy": cy,
                    })

        # 依畫面左至右排序，讓雙手顯示順序穩定不跳動
        detected_hands.sort(key=lambda item: item["cx"])
        return detected_hands

    def close(self):
        if self.detector is not None:
            self.detector.close()


class SurgicalRecognitionApp:
    """手術室器械手勢與語音雙模態辨識系統 GUI 主程式"""

    VOICE_KEYWORD_MAP = [
        ("刀", "手術刀 (#3 Scalpel)"),
        ("剪", "手術剪 (Scissors)"),
        ("鉗", "止血鉗 (Kelly Hemostat)"),
        ("鑷", "鑷子 (Adson Forceps)"),
        ("針", "持針器 (Mayo-Hegar)"),
        ("線", "縫線 (Suture)"),
    ]

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("手術室器械手勢與語音雙模態辨識系統 (三區分格 & 雙手手勢辨識)")
        self.root.geometry("1180x740")
        self.root.minsize(1020, 650)
        self.root.configure(bg="#1E242B")

        # 系統運行旗標
        self.is_running = True

        # 載入繪圖用中文字型 (供畫面三格標題與手部標籤繪製)
        self.pil_font_zone = self._load_pil_font(22)
        self.pil_font_tag = self._load_pil_font(16)

        # 視覺狀態變數（手部數量 + 兩隻手各自狀態）
        self.hand_count_var = tk.StringVar(value="0 隻手")

        self.hand1_title_var = tk.StringVar(value="手部 #1 (未偵測)")
        self.hand1_zone_var = tk.StringVar(value="區域：--")
        self.hand1_instrument_var = tk.StringVar(value="等待手勢指令")
        self.hand1_conf_var = tk.StringVar(value="0%")
        self.hand1_conf_val = tk.DoubleVar(value=0.0)

        self.hand2_title_var = tk.StringVar(value="手部 #2 (未偵測)")
        self.hand2_zone_var = tk.StringVar(value="區域：--")
        self.hand2_instrument_var = tk.StringVar(value="等待手勢指令")
        self.hand2_conf_var = tk.StringVar(value="0%")
        self.hand2_conf_val = tk.DoubleVar(value=0.0)

        # 語音狀態變數
        self.voice_instrument_var = tk.StringVar(value="等待語音口令...")
        self.voice_raw_text_var = tk.StringVar(value="尚無語音輸入")
        self.voice_conf_var = tk.StringVar(value="0%")
        self.voice_conf_val = tk.DoubleVar(value=0.0)
        self.mic_status_var = tk.StringVar(value="初始化麥克風中...")

        # 建立 UI 介面
        self._setup_styles()
        self._build_gui()

        # 初始化 MediaPipe 手部追蹤器（支援雙手 max_hands=2）
        self.hand_tracker = None
        try:
            self.hand_tracker = MediaPipeHandTracker(max_hands=2)
        except Exception as e:
            messagebox.showerror("MediaPipe 初始化失敗", f"手部辨識模型載入失敗：\n{e}")

        # 初始化攝影機
        self.cap = None
        self._init_camera()

        # 啟動背景語音辨識執行緒
        self.voice_thread = threading.Thread(target=self._voice_recognition_worker, daemon=True)
        self.voice_thread.start()

        # 綁定視窗關閉事件
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        # 啟動攝影機畫面更新迴圈
        self._update_video_loop()

    @staticmethod
    def _load_pil_font(size: int):
        for font_name in ("msjhbd.ttc", "msjh.ttc", "mingliu.ttc", "arial.ttf"):
            try:
                return ImageFont.truetype(font_name, size)
            except Exception:
                continue
        return ImageFont.load_default()

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Gesture.Horizontal.TProgressbar",
            troughcolor="#2A323D",
            background="#00E676",
            bordercolor="#2A323D",
            lightcolor="#00E676",
            darkcolor="#00E676",
        )
        style.configure(
            "Voice.Horizontal.TProgressbar",
            troughcolor="#2A323D",
            background="#29B6F6",
            bordercolor="#2A323D",
            lightcolor="#29B6F6",
            darkcolor="#29B6F6",
        )

    def _build_gui(self):
        # 頂部標題列
        header = tk.Frame(self.root, bg="#14191F", height=54)
        header.pack(fill=tk.X, side=tk.TOP)
        tk.Label(
            header,
            text="🏥 手術室器械手勢與語音雙模態辨識系統",
            font=("Microsoft JhengHei UI", 16, "bold"),
            fg="#ECEFF4",
            bg="#14191F",
            padx=20,
            pady=12,
        ).pack(side=tk.LEFT)

        tk.Label(
            header,
            textvariable=self.mic_status_var,
            font=("Microsoft JhengHei UI", 10),
            fg="#88C0D0",
            bg="#14191F",
            padx=20,
        ).pack(side=tk.RIGHT)

        # 主內容區 (左右分割)
        main_frame = tk.Frame(self.root, bg="#1E242B", padx=14, pady=12)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 左側：攝影機預覽區塊（三格劃分：propure | 盤 | 中立）
        left_card = tk.LabelFrame(
            main_frame,
            text=" 即時手部骨架與三區監控 (左：propure ｜ 中：盤 ｜ 右：中立) ",
            font=("Microsoft JhengHei UI", 11, "bold"),
            fg="#A3BE8C",
            bg="#252C35",
            bd=2,
            relief=tk.GROOVE,
            padx=8,
            pady=8,
        )
        left_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))

        self.video_label = tk.Label(
            left_card,
            bg="#12161A",
            text="正在啟動攝影機...",
            fg="#D8DEE9",
            font=("Microsoft JhengHei UI", 13),
        )
        self.video_label.pack(fill=tk.BOTH, expand=True)

        # 右側：資訊監控面板
        right_panel = tk.Frame(main_frame, bg="#1E242B", width=410)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y)
        right_panel.pack_propagate(False)

        # --- 右上：視覺手勢辨識區塊（含手數與雙手各自辨識） ---
        gesture_card = tk.LabelFrame(
            right_panel,
            text=" ✋ 視覺手勢辨識區塊 (雙手 & 三格區域監控) ",
            font=("Microsoft JhengHei UI", 11, "bold"),
            fg="#00E676",
            bg="#252C35",
            bd=2,
            relief=tk.GROOVE,
            padx=14,
            pady=10,
        )
        gesture_card.pack(fill=tk.X, pady=(0, 10))

        # 畫面手部數量列
        count_row = tk.Frame(gesture_card, bg="#1B2128", padx=10, pady=6)
        count_row.pack(fill=tk.X, pady=(0, 10))
        tk.Label(
            count_row,
            text="目前畫面偵測手數：",
            font=("Microsoft JhengHei UI", 10, "bold"),
            fg="#ECEFF4",
            bg="#1B2128",
        ).pack(side=tk.LEFT)
        self.hand_count_lbl = tk.Label(
            count_row,
            textvariable=self.hand_count_var,
            font=("Microsoft JhengHei UI", 13, "bold"),
            fg="#FFD54F",
            bg="#1B2128",
        )
        self.hand_count_lbl.pack(side=tk.RIGHT)

        # 手部 #1 子卡片
        self.hand1_lbl = self._create_hand_subcard(
            parent=gesture_card,
            title_var=self.hand1_title_var,
            zone_var=self.hand1_zone_var,
            instrument_var=self.hand1_instrument_var,
            conf_str_var=self.hand1_conf_var,
            conf_val_var=self.hand1_conf_val,
        )

        # 手部 #2 子卡片
        self.hand2_lbl = self._create_hand_subcard(
            parent=gesture_card,
            title_var=self.hand2_title_var,
            zone_var=self.hand2_zone_var,
            instrument_var=self.hand2_instrument_var,
            conf_str_var=self.hand2_conf_var,
            conf_val_var=self.hand2_conf_val,
        )

        # --- 右中：語音指令辨識區塊 ---
        voice_card = tk.LabelFrame(
            right_panel,
            text=" 🎙️ 語音指令辨識區塊 (Speech Modality) ",
            font=("Microsoft JhengHei UI", 11, "bold"),
            fg="#29B6F6",
            bg="#252C35",
            bd=2,
            relief=tk.GROOVE,
            padx=14,
            pady=10,
        )
        voice_card.pack(fill=tk.X, pady=(0, 10))

        tk.Label(
            voice_card,
            text="聽到語音指令（對應器械）：",
            font=("Microsoft JhengHei UI", 10),
            fg="#B0BEC5",
            bg="#252C35",
        ).pack(anchor="w")

        self.voice_result_lbl = tk.Label(
            voice_card,
            textvariable=self.voice_instrument_var,
            font=("Microsoft JhengHei UI", 15, "bold"),
            fg="#29B6F6",
            bg="#1B2128",
            pady=8,
            padx=10,
        )
        self.voice_result_lbl.pack(fill=tk.X, pady=(4, 6))

        tk.Label(
            voice_card,
            textvariable=self.voice_raw_text_var,
            font=("Microsoft JhengHei UI", 9),
            fg="#90A4AE",
            bg="#252C35",
            wraplength=350,
            justify=tk.LEFT,
        ).pack(anchor="w", pady=(0, 6))

        conf_row2 = tk.Frame(voice_card, bg="#252C35")
        conf_row2.pack(fill=tk.X)
        tk.Label(
            conf_row2,
            text="語音信心度：",
            font=("Microsoft JhengHei UI", 10),
            fg="#B0BEC5",
            bg="#252C35",
        ).pack(side=tk.LEFT)
        tk.Label(
            conf_row2,
            textvariable=self.voice_conf_var,
            font=("Consolas", 12, "bold"),
            fg="#29B6F6",
            bg="#252C35",
        ).pack(side=tk.RIGHT)

        self.voice_bar = ttk.Progressbar(
            voice_card,
            style="Voice.Horizontal.TProgressbar",
            orient=tk.HORIZONTAL,
            mode="determinate",
            maximum=100,
            variable=self.voice_conf_val,
        )
        self.voice_bar.pack(fill=tk.X, pady=(4, 2))

        # --- 右下：手勢與語音速查提示卡 ---
        guide_card = tk.LabelFrame(
            right_panel,
            text=" 📋 支援器械手勢與口令速查 ",
            font=("Microsoft JhengHei UI", 10, "bold"),
            fg="#EBCB8B",
            bg="#252C35",
            bd=2,
            relief=tk.GROOVE,
            padx=12,
            pady=8,
        )
        guide_card.pack(fill=tk.BOTH, expand=True)

        guide_text = (
            "• 鑷子 (Adson)：拇指與食指捏合，餘指微收\n"
            "• 手術剪 (Scissors)：食指+中指呈 V 字開合\n"
            "• 手術刀 (#3 Scalpel)：食指單獨伸直下斜握筆\n"
            "• 止血鉗 (Kelly)：五指呈半屈抓握弧形\n"
            "• 持針器 (Mayo-Hegar)：拇食指扣合 + 小指微張\n"
            "• 語音關鍵字：「刀、剪、鉗、鑷、針、線」"
        )
        tk.Label(
            guide_card,
            text=guide_text,
            font=("Microsoft JhengHei UI", 9),
            fg="#D8DEE9",
            bg="#252C35",
            justify=tk.LEFT,
            anchor="nw",
        ).pack(fill=tk.BOTH, expand=True)

    def _create_hand_subcard(
        self,
        parent,
        title_var: tk.StringVar,
        zone_var: tk.StringVar,
        instrument_var: tk.StringVar,
        conf_str_var: tk.StringVar,
        conf_val_var: tk.DoubleVar,
    ) -> tk.Label:
        """建立單隻手的資訊顯示子區塊"""
        box = tk.Frame(parent, bg="#1E252D", bd=1, relief=tk.SOLID, padx=10, pady=8)
        box.pack(fill=tk.X, pady=(0, 8))

        top_row = tk.Frame(box, bg="#1E252D")
        top_row.pack(fill=tk.X)
        tk.Label(
            top_row,
            textvariable=title_var,
            font=("Microsoft JhengHei UI", 10, "bold"),
            fg="#88C0D0",
            bg="#1E252D",
        ).pack(side=tk.LEFT)
        tk.Label(
            top_row,
            textvariable=zone_var,
            font=("Microsoft JhengHei UI", 10, "bold"),
            fg="#EBCB8B",
            bg="#1E252D",
        ).pack(side=tk.RIGHT)

        inst_lbl = tk.Label(
            box,
            textvariable=instrument_var,
            font=("Microsoft JhengHei UI", 14, "bold"),
            fg="#90A4AE",
            bg="#151A20",
            pady=6,
            padx=8,
        )
        inst_lbl.pack(fill=tk.X, pady=(5, 6))

        conf_row = tk.Frame(box, bg="#1E252D")
        conf_row.pack(fill=tk.X)
        tk.Label(
            conf_row,
            text="手勢信心度：",
            font=("Microsoft JhengHei UI", 9),
            fg="#B0BEC5",
            bg="#1E252D",
        ).pack(side=tk.LEFT)
        tk.Label(
            conf_row,
            textvariable=conf_str_var,
            font=("Consolas", 11, "bold"),
            fg="#00E676",
            bg="#1E252D",
        ).pack(side=tk.RIGHT)

        bar = ttk.Progressbar(
            box,
            style="Gesture.Horizontal.TProgressbar",
            orient=tk.HORIZONTAL,
            mode="determinate",
            maximum=100,
            variable=conf_val_var,
        )
        bar.pack(fill=tk.X, pady=(4, 0))
        return inst_lbl

    def _init_camera(self):
        """初始化攝影機並處理無攝影機權限或硬體缺失的防呆"""
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap or not self.cap.isOpened():
                self.cap = None
                self.video_label.config(
                    text="⚠️ 無法開啟攝影機\n請確認攝影機是否連接或已授予權限。\n（語音辨識功能仍可正常運作）",
                    fg="#FF8A80",
                )
        except Exception as e:
            self.cap = None
            self.video_label.config(text=f"⚠️ 攝影機初始化失敗:\n{e}", fg="#FF8A80")

    def _draw_three_zones_and_hands(self, rgb_frame: np.ndarray, detected_hands: list[dict]) -> Image.Image:
        """
        在影像上繪製左到右三格分區（propure、盤、中立）、手數統計與每隻手的即時標籤
        回傳繪製完成的 PIL.Image
        """
        h, w, _ = rgb_frame.shape
        x1 = w // 3
        x2 = (w * 2) // 3

        # 取得目前有哪些分區內有手部進入
        active_zones = {hand["zone"] for hand in detected_hands}

        # 繪製兩條垂直分隔線 (青綠色高亮線條)
        cv2.line(rgb_frame, (x1, 0), (x1, h), (180, 220, 255), 2, cv2.LINE_AA)
        cv2.line(rgb_frame, (x2, 0), (x2, h), (180, 220, 255), 2, cv2.LINE_AA)

        # 轉為 PIL Image 進行高品質中英文字體與半透明資訊列繪製
        pil_img = Image.fromarray(rgb_frame)
        draw = ImageDraw.Draw(pil_img, "RGBA")

        zone_Configs = [
            ("prepare", 0, x1),
            ("盤", x1, x2),
            ("中立", x2, w),
        ]

        header_h = 44
        for zone_name, zx_start, zx_end in zone_Configs:
            is_active = zone_name in active_zones
            bg_color = (0, 180, 95, 165) if is_active else (20, 28, 38, 165)
            border_color = (0, 255, 140, 240) if is_active else (120, 150, 180, 180)
            draw.rectangle([zx_start + 2, 2, zx_end - 2, header_h], fill=bg_color, outline=border_color, width=2)

            # 置中繪製區域名稱
            bbox = draw.textbbox((0, 0), zone_name, font=self.pil_font_zone)
            tw = bbox[2] - bbox[0]
            th = bbox[3] - bbox[1]
            tx = zx_start + ((zx_end - zx_start) - tw) // 2
            ty = (header_h - th) // 2 - 2
            draw.text((tx, ty), zone_name, font=self.pil_font_zone, fill=(255, 255, 255, 255))

        # 在每隻手的手掌中心附近繪製標籤框
        for idx, hand in enumerate(detected_hands):
            px = int(hand["cx"] * w)
            py = int(hand["cy"] * h)
            tag_text = f"#{idx + 1} {hand['hand_label']}[{hand['zone']}] {hand['instrument']} ({hand['confidence']}%)"
            tb = draw.textbbox((0, 0), tag_text, font=self.pil_font_tag)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            bx1 = max(6, min(w - tw - 18, px - tw // 2))
            by1 = max(header_h + 8, min(h - th - 18, py + 24))
            draw.rectangle(
                [bx1 - 6, by1 - 4, bx1 + tw + 6, by1 + th + 6],
                fill=(15, 23, 30, 200),
                outline=(0, 230, 118, 230),
                width=1,
            )
            draw.text((bx1, by1), tag_text, font=self.pil_font_tag, fill=(0, 255, 140, 255))

        # 左下角繪製目前畫面總手數標籤
        count_str = f"偵測手數：{len(detected_hands)} 隻手"
        cb = draw.textbbox((0, 0), count_str, font=self.pil_font_tag)
        cw, ch = cb[2] - cb[0], cb[3] - cb[1]
        draw.rectangle([10, h - ch - 20, 26 + cw, h - 8], fill=(20, 28, 38, 210), outline=(255, 213, 79, 220), width=1)
        draw.text((18, h - ch - 16), count_str, font=self.pil_font_tag, fill=(255, 213, 79, 255))

        return pil_img

    def _update_gesture_ui(self, detected_hands: list[dict]):
        """更新右側面板：手數統計 + 兩隻手各自的區域、器械與信心度"""
        num_hands = len(detected_hands)
        self.hand_count_var.set(f"{num_hands} 隻手")
        self.hand_count_lbl.config(fg="#00E676" if num_hands > 0 else "#90A4AE")

        # 更新手部 #1
        if num_hands >= 1:
            h1 = detected_hands[0]
            self.hand1_title_var.set(f"手部 #1 ({h1['hand_label']})")
            self.hand1_zone_var.set(f"區域：【{h1['zone']}】")
            self.hand1_instrument_var.set(h1["instrument"])
            self.hand1_conf_var.set(f"{h1['confidence']}%")
            self.hand1_conf_val.set(float(h1["confidence"]))
            self.hand1_lbl.config(fg="#90A4AE" if h1["instrument"] == "等待手勢指令" else "#00E676")
        else:
            self.hand1_title_var.set("手部 #1 (未偵測)")
            self.hand1_zone_var.set("區域：--")
            self.hand1_instrument_var.set("等待手勢指令")
            self.hand1_conf_var.set("0%")
            self.hand1_conf_val.set(0.0)
            self.hand1_lbl.config(fg="#90A4AE")

        # 更新手部 #2
        if num_hands >= 2:
            h2 = detected_hands[1]
            self.hand2_title_var.set(f"手部 #2 ({h2['hand_label']})")
            self.hand2_zone_var.set(f"區域：【{h2['zone']}】")
            self.hand2_instrument_var.set(h2["instrument"])
            self.hand2_conf_var.set(f"{h2['confidence']}%")
            self.hand2_conf_val.set(float(h2["confidence"]))
            self.hand2_lbl.config(fg="#90A4AE" if h2["instrument"] == "等待手勢指令" else "#00E676")
        else:
            self.hand2_title_var.set("手部 #2 (未偵測)")
            self.hand2_zone_var.set("區域：--")
            self.hand2_instrument_var.set("等待手勢指令")
            self.hand2_conf_var.set("0%")
            self.hand2_conf_val.set(0.0)
            self.hand2_lbl.config(fg="#90A4AE")

    def _update_voice_ui(self, instrument: str, raw_text: str, confidence: int, status_msg: str = None):
        """從主執行緒安全更新語音辨識面板"""
        if not self.is_running:
            return
        if instrument is not None:
            self.voice_instrument_var.set(instrument)
        if raw_text is not None:
            self.voice_raw_text_var.set(raw_text)
        if confidence is not None:
            self.voice_conf_var.set(f"{confidence}%")
            self.voice_conf_val.set(float(confidence))
        if status_msg is not None:
            self.mic_status_var.set(status_msg)

    def _update_video_loop(self):
        """透過 root.after() 循環擷取影像、繪製綠色骨架與三格分區並更新雙手推論"""
        if not self.is_running:
            return

        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret and frame is not None:
                # 1. 水平鏡像翻轉
                frame = cv2.flip(frame, 1)

                # 2. 轉換為 RGB 供 MediaPipe 推論與繪圖
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                # 3. 偵測雙手與繪製綠色骨架
                detected_hands = (
                    self.hand_tracker.process_and_draw(rgb_frame)
                    if self.hand_tracker is not None
                    else []
                )

                # 4. 更新右側視覺手勢面板
                self._update_gesture_ui(detected_hands)

                # 5. 繪製三格分區（propure、盤、中立）與手部標籤
                pil_annotated = self._draw_three_zones_and_hands(rgb_frame, detected_hands)

                # 6. 依視窗比例調整影像大小並顯示於 Tkinter Label
                lbl_w = max(self.video_label.winfo_width(), 480)
                lbl_h = max(self.video_label.winfo_height(), 360)
                w, h = pil_annotated.size
                scale = min(lbl_w / w, lbl_h / h)
                new_w, new_h = max(1, int(w * scale)), max(1, int(h * scale))
                pil_resized = pil_annotated.resize((new_w, new_h), Image.Resampling.BILINEAR)

                img_tk = ImageTk.PhotoImage(image=pil_resized)
                self.video_label.imgtk = img_tk  # 保留參照避免被 GC 回收
                self.video_label.config(image=img_tk, text="")
            else:
                self._update_gesture_ui([])

        # 約 33 FPS 更新頻率 (30ms)
        self.root.after(30, self._update_video_loop)

    def _parse_voice_command(self, text: str, api_conf: float | None) -> tuple[str, int]:
        """根據關鍵字映射規則轉換語音文字與信心度"""
        for keyword, instrument_name in self.VOICE_KEYWORD_MAP:
            if keyword in text:
                if api_conf is not None and api_conf > 0:
                    conf = max(90, min(99, int(round(api_conf * 100))))
                else:
                    conf = 95
                return instrument_name, conf

        fallback_conf = int(round(api_conf * 100)) if (api_conf and api_conf > 0) else 45
        return f"未匹配器械 ({text})", min(65, max(30, fallback_conf))

    def _voice_recognition_worker(self):
        """背景獨立執行緒：持續監聽麥克風並呼叫 Google Speech API (zh-TW)"""
        recognizer = sr.Recognizer()
        recognizer.dynamic_energy_threshold = True
        recognizer.pause_threshold = 0.6

        try:
            mic = sr.Microphone()
        except Exception as e:
            self.root.after(
                0,
                self._update_voice_ui,
                "⚠️ 無可用麥克風",
                f"麥克風初始化失敗：{e}",
                0,
                "🔴 麥克風未連接或無權限",
            )
            return

        # 環境噪音校正
        try:
            with mic as source:
                self.root.after(0, self._update_voice_ui, None, None, None, "🟡 正在校正環境背景音量...")
                recognizer.adjust_for_ambient_noise(source, duration=1.0)
        except Exception as e:
            self.root.after(
                0,
                self._update_voice_ui,
                "⚠️ 麥克風開啟失敗",
                f"請檢查系統麥克風權限：{e}",
                0,
                "🔴 麥克風無法存取",
            )
            return

        while self.is_running:
            try:
                with mic as source:
                    self.root.after(0, self._update_voice_ui, None, None, None, "🟢 麥克風監聽中 (請說出器械名稱)...")
                    audio = recognizer.listen(source, timeout=3.0, phrase_time_limit=4.0)

                if not self.is_running:
                    break

                self.root.after(0, self._update_voice_ui, None, None, None, "🔵 語音辨識分析中...")

                response = recognizer.recognize_google(audio, language="zh-TW", show_all=True)

                if isinstance(response, dict) and "alternative" in response and len(response["alternative"]) > 0:
                    best = response["alternative"][0]
                    transcript = best.get("transcript", "").strip()
                    api_conf = best.get("confidence", None)

                    if transcript:
                        instrument, conf = self._parse_voice_command(transcript, api_conf)
                        self.root.after(
                            0,
                            self._update_voice_ui,
                            instrument,
                            f"辨識原文：「{transcript}」",
                            conf,
                            "🟢 麥克風監聽中...",
                        )
                    else:
                        self.root.after(0, self._update_voice_ui, None, "未偵測到有效語音內容", 0, "🟢 麥克風監聽中...")
                else:
                    raise sr.UnknownValueError()

            except sr.WaitTimeoutError:
                continue
            except sr.UnknownValueError:
                self.root.after(
                    0,
                    self._update_voice_ui,
                    None,
                    "偵測到環境聲響（無法辨識為清晰口令）",
                    15,
                    "🟢 麥克風監聽中...",
                )
            except sr.RequestError as e:
                self.root.after(
                    0,
                    self._update_voice_ui,
                    "網路連線異常",
                    f"Google Speech API 無法連線: {e}",
                    0,
                    "🟠 語音 API 網路連線異常",
                )
                time.sleep(2.0)
            except Exception as e:
                if self.is_running:
                    self.root.after(
                        0,
                        self._update_voice_ui,
                        None,
                        f"語音處理發生例外: {e}",
                        0,
                        "🟠 語音模組重試中...",
                    )
                time.sleep(1.0)

    def on_closing(self):
        """安全關閉視窗、停止背景執行緒並釋放攝影機與 MediaPipe 資源"""
        self.is_running = False
        try:
            if self.cap is not None and self.cap.isOpened():
                self.cap.release()
        except Exception:
            pass
        try:
            if hasattr(self, "hand_tracker") and self.hand_tracker is not None:
                self.hand_tracker.close()
        except Exception:
            pass
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = SurgicalRecognitionApp(root)
    root.mainloop()
