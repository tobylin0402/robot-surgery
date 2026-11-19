import base64
import math
import os
import queue
import subprocess
import sys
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


# =============================================================================
# 全域設定
# =============================================================================
# 三區寬度比例 (prepare : 盤 : 中立) = 1 : 2 : 1
ZONE_NAMES = ("prepare", "盤", "中立")
ZONE_RATIOS = (1, 2, 1)

# 手心方向判定：
#   True  → 「手心面向鏡頭」視為手心朝上（鏡頭架在桌面上方往下拍的俯視配置）
#   False → 「手背面向鏡頭」視為手心朝上（若實測結果剛好相反，改成 False）
PALM_UP_WHEN_FACING_CAMERA = True

# 若畫面上顯示的左右手剛好相反，改成 True（會同時修正手1/手2 與手心方向判斷）
SWAP_HANDEDNESS = False

# 手掌法向量強度門檻（手掌側立、接近垂直於鏡頭時無法判斷方向，顯示「判斷中」）
PALM_NORMAL_THRESHOLD = 0.12

# ---- 循環處理設定 ----
CYCLE_SEC = 5.0             # 每一輪循環秒數
MIN_GESTURE_FRAMES = 10     # 一輪內至少累積幾幀明確手勢才算「確認」
GESTURE_MAJORITY = 0.6      # 勝出手勢需佔有效幀數的比例
MIC_MUTE_AFTER_SPEAK = 0.6  # 播報結束後麥克風再靜音幾秒（避免收到自己的回音）

# 語音播報設定
TTS_RATE = 170              # pyttsx3 語速

ACTION_GIVE = "給予"
ACTION_PLACE = "放置"
ACTION_NONE = "判斷中"

HAND_RIGHT = "右手"
HAND_LEFT = "左手"


def _zone_bounds() -> list[tuple[str, float, float]]:
    """依 ZONE_RATIOS 計算各區在 0~1 正規化座標中的左右邊界"""
    total = float(sum(ZONE_RATIOS))
    bounds, acc = [], 0.0
    for name, r in zip(ZONE_NAMES, ZONE_RATIOS):
        start = acc / total
        acc += r
        bounds.append((name, start, acc / total))
    return bounds


ZONE_BOUNDS = _zone_bounds()  # [("prepare", 0, 0.25), ("盤", 0.25, 0.75), ("中立", 0.75, 1.0)]


def _landmark_list(hand_landmarks):
    """相容新舊版 MediaPipe 的關鍵點格式"""
    return hand_landmarks.landmark if hasattr(hand_landmarks, "landmark") else hand_landmarks


# =============================================================================
# 手心方向分類
# =============================================================================
class PalmOrientationClassifier:
    """
    以手腕(0)、食指根部(5)、小指根部(17) 構成的手掌平面判斷手心朝上或朝下。
    向量 v1 = 5 - 0、v2 = 17 - 0 的 2D 外積正負號，在手心/手背面向鏡頭時相反，
    且左右手相反，因此需搭配左右手標籤。手掌在畫面中旋轉不影響正負號。
    """

    @staticmethod
    def classify(hand_landmarks, hand_label: str) -> tuple[str, int]:
        """輸出: (動作 '給予' / '放置' / '判斷中', 信心度 0~100)"""
        lm = _landmark_list(hand_landmarks)
        wrist, index_mcp, pinky_mcp = lm[0], lm[5], lm[17]

        v1 = (index_mcp.x - wrist.x, index_mcp.y - wrist.y)
        v2 = (pinky_mcp.x - wrist.x, pinky_mcp.y - wrist.y)
        cross = v1[0] * v2[1] - v1[1] * v2[0]
        norm = math.hypot(*v1) * math.hypot(*v2)
        if norm < 1e-8:
            return ACTION_NONE, 0

        # 正規化後為兩向量夾角的 sin 值：手掌正對鏡頭約 0.4~0.6，側立時趨近 0
        s = cross / norm
        if abs(s) < PALM_NORMAL_THRESHOLD:
            return ACTION_NONE, int(abs(s) / PALM_NORMAL_THRESHOLD * 40)

        # 鏡像畫面中：右手手心面向鏡頭 → s > 0；左手相反
        is_left = hand_label == HAND_LEFT
        palm_facing_camera = (s < 0) if is_left else (s > 0)
        palm_up = palm_facing_camera if PALM_UP_WHEN_FACING_CAMERA else not palm_facing_camera

        strength = min(1.0, (abs(s) - PALM_NORMAL_THRESHOLD) / 0.35)
        conf = int(65 + strength * 34)
        return (ACTION_GIVE if palm_up else ACTION_PLACE), min(99, conf)


class GestureClassifier:
    """
    手部區域判斷 + 器械手勢分類器。
    ※ 器械手勢分類 classify() 目前「暫時停用」，主程式改用 PalmOrientationClassifier。
      恢復時在 MediaPipeHandTracker._build_hand_info() 改回呼叫 classify() 即可。
    """

    @staticmethod
    def _dist_2d(p1, p2) -> float:
        return math.hypot(p1.x - p2.x, p1.y - p2.y)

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

    @staticmethod
    def get_zone(hand_landmarks) -> tuple[str, float, float]:
        """
        根據手掌中心 (手腕 0 與中指根部 9 的中點) 判斷手位於哪一區（比例 1:2:1）
        回傳: (區域名稱, 中心點 x, 中心點 y)
        """
        lm = _landmark_list(hand_landmarks)
        cx = (lm[0].x + lm[9].x) * 0.5
        cy = (lm[0].y + lm[9].y) * 0.5
        for name, start, end in ZONE_BOUNDS:
            if cx < end:
                return name, cx, cy
        return ZONE_BOUNDS[-1][0], cx, cy

    @classmethod
    def classify(cls, hand_landmarks) -> tuple[str, int]:
        """【暫時停用】器械手勢分類：輸出 (器械名稱, 信心度 0~100)"""
        lm = _landmark_list(hand_landmarks)
        wrist = lm[0]
        palm_scale = max(cls._dist_2d(wrist, lm[9]), 1e-4)

        thumb_index_dist = cls._dist_2d(lm[4], lm[8]) / palm_scale
        index_middle_dist = cls._dist_2d(lm[8], lm[12]) / palm_scale

        index_angle = cls._angle_deg(lm[5], lm[6], lm[8])
        middle_angle = cls._angle_deg(lm[9], lm[10], lm[12])
        ring_angle = cls._angle_deg(lm[13], lm[14], lm[16])
        pinky_angle = cls._angle_deg(lm[17], lm[18], lm[20])

        d_index_w = cls._dist_2d(lm[8], wrist) / palm_scale
        d_middle_w = cls._dist_2d(lm[12], wrist) / palm_scale
        d_ring_w = cls._dist_2d(lm[16], wrist) / palm_scale
        d_pinky_w = cls._dist_2d(lm[20], wrist) / palm_scale
        d_thumb_index_pip = cls._dist_2d(lm[4], lm[6]) / palm_scale

        index_extended = index_angle > 155 and d_index_w > 1.45
        middle_extended = middle_angle > 155 and d_middle_w > 1.45
        ring_folded = ring_angle < 135 or d_ring_w < 1.35
        pinky_folded = pinky_angle < 135 or d_pinky_w < 1.35
        pinky_extended = pinky_angle > 148 and d_pinky_w > 1.38

        if index_extended and middle_extended and ring_folded and pinky_folded:
            if index_middle_dist > 0.28:
                spread_score = min(1.0, (index_middle_dist - 0.25) / 0.45)
                conf = int(82 + spread_score * 16)
                return "手術剪 (Scissors)", min(98, max(75, conf))

        if thumb_index_dist < 0.42:
            wrist_rotated = abs(lm[5].z - lm[17].z) > 0.045
            if pinky_extended and (ring_folded or wrist_rotated):
                pinch_closeness = max(0.0, 1.0 - (thumb_index_dist / 0.42))
                conf = int(80 + pinch_closeness * 16)
                return "持針器 (Mayo-Hegar)", min(96, max(75, conf))
            others_not_fully_extended = not (middle_extended and not ring_folded and pinky_extended)
            if others_not_fully_extended:
                pinch_closeness = max(0.0, 1.0 - (thumb_index_dist / 0.42))
                conf = int(84 + pinch_closeness * 15)
                return "鑷子 (Adson Forceps)", min(99, max(78, conf))

        middle_folded_or_semi = middle_angle < 145 or d_middle_w < d_index_w * 0.82
        if index_extended and middle_folded_or_semi and ring_folded and pinky_folded:
            palm_down_factor = 1.0 if (lm[8].y > lm[5].y - 0.08 or lm[5].z < lm[0].z) else 0.7
            straightness = min(1.0, (index_angle - 150) / 28.0)
            conf = int((78 + straightness * 18) * palm_down_factor)
            return "手術刀 (#3 Scalpel)", min(97, max(72, conf))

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

        return "等待手勢指令", 15


# =============================================================================
# MediaPipe 手部追蹤（右手=手1、左手=手2）
# =============================================================================
class MediaPipeHandTracker:
    """
    相容封裝層（支援雙手同時偵測 max_num_hands=2）：
    - 新版 MediaPipe (1.x / >=0.10.30)：mp.tasks.python.vision.HandLandmarker
    - 舊版 MediaPipe (<=0.10.21)：mp.solutions.hands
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
            self.hand_connections = self.mp_hands.HAND_CONNECTIONS
            self.detector = self.mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=self.max_hands,
                model_complexity=1,
                min_detection_confidence=0.60,
                min_tracking_confidence=0.55,
            )
        else:
            from mediapipe.tasks.python import BaseOptions, vision

            self.vision = vision
            self.mp_drawing = vision.drawing_utils
            self.hand_connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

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

        self.landmark_spec = self.mp_drawing.DrawingSpec(color=(0, 255, 120), thickness=2, circle_radius=4)
        self.connection_spec = self.mp_drawing.DrawingSpec(color=(0, 220, 60), thickness=2, circle_radius=2)

    def _ensure_task_model(self):
        """若使用新版 Tasks API 且本地尚無 hand_landmarker.task，自動下載官方模型"""
        if not os.path.exists(self.MODEL_FILENAME) or os.path.getsize(self.MODEL_FILENAME) < 1024:
            print(f"[系統資訊] 偵測到新版 MediaPipe ({mp.__version__})，正在下載官方手部模型 hand_landmarker.task ...")
            urllib.request.urlretrieve(self.MODEL_URL, self.MODEL_FILENAME)
            print(f"[系統資訊] 模型已儲存至: {self.MODEL_FILENAME}")

    @staticmethod
    def _translate_handedness(raw_label: str, is_legacy: bool) -> str:
        """將 MediaPipe 的 Left/Right 轉為鏡像畫面中使用者實際的左/右手（沿用原本對應方式）"""
        label = (raw_label or "").strip().lower()
        result = "手部"
        if is_legacy:
            if label == "left":
                result = HAND_LEFT
            elif label == "right":
                result = HAND_RIGHT
        else:
            if label == "right":
                result = HAND_LEFT
            elif label == "left":
                result = HAND_RIGHT
        if SWAP_HANDEDNESS and result in (HAND_LEFT, HAND_RIGHT):
            result = HAND_RIGHT if result == HAND_LEFT else HAND_LEFT
        return result

    @staticmethod
    def _resolve_handedness(entries: list[dict]):
        """
        修正左右手標籤衝突：
        - 兩隻手被標成同一邊或未知時，依畫面位置判斷（鏡像畫面：右手在畫面右側）
        - 只有一隻手且未知時，依中心點落在畫面左/右半邊判斷
        """
        if len(entries) == 2:
            labels = {e["hand_label"] for e in entries}
            if labels != {HAND_LEFT, HAND_RIGHT}:
                entries.sort(key=lambda e: e["cx"])
                left_lbl, right_lbl = (HAND_RIGHT, HAND_LEFT) if SWAP_HANDEDNESS else (HAND_LEFT, HAND_RIGHT)
                entries[0]["hand_label"] = left_lbl
                entries[1]["hand_label"] = right_lbl
        elif len(entries) == 1 and entries[0]["hand_label"] not in (HAND_LEFT, HAND_RIGHT):
            on_right = entries[0]["cx"] >= 0.5
            if SWAP_HANDEDNESS:
                on_right = not on_right
            entries[0]["hand_label"] = HAND_RIGHT if on_right else HAND_LEFT

    @staticmethod
    def _build_hand_info(hand_landmarks, hand_label: str) -> dict:
        """整理單隻手的區域與手心方向結果"""
        zone, cx, cy = GestureClassifier.get_zone(hand_landmarks)
        action, conf = PalmOrientationClassifier.classify(hand_landmarks, hand_label)
        # 器械手勢暫時停用；恢復時改用：
        # action, conf = GestureClassifier.classify(hand_landmarks)
        return {
            "landmarks": hand_landmarks,
            "hand_label": hand_label,
            "slot": 1 if hand_label == HAND_RIGHT else 2,
            "zone": zone,
            "action": action,
            "confidence": conf,
            "cx": cx,
            "cy": cy,
        }

    def process_and_draw(self, rgb_frame) -> dict:
        """
        偵測最多兩隻手並在 rgb_frame 上繪製綠色骨架
        回傳 dict：{'右手': info 或 None, '左手': info 或 None}
        info 包含 landmarks / hand_label / slot / zone / action / confidence / cx / cy
        """
        pairs = []  # (hand_landmarks, raw_label)

        if self.use_legacy:
            rgb_frame.flags.writeable = False
            results = self.detector.process(rgb_frame)
            rgb_frame.flags.writeable = True
            if results.multi_hand_landmarks:
                handedness_list = results.multi_handedness or []
                for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    raw_label = ""
                    if idx < len(handedness_list) and handedness_list[idx].classification:
                        raw_label = handedness_list[idx].classification[0].label
                    pairs.append((hand_landmarks, raw_label))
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
                    raw_label = ""
                    if idx < len(handedness_list) and len(handedness_list[idx]) > 0:
                        raw_label = handedness_list[idx][0].category_name or handedness_list[idx][0].display_name
                    pairs.append((hand_landmarks, raw_label))

        entries = []
        for hand_landmarks, raw_label in pairs:
            self.mp_drawing.draw_landmarks(
                rgb_frame, hand_landmarks, self.hand_connections,
                self.landmark_spec, self.connection_spec,
            )
            lm = _landmark_list(hand_landmarks)
            entries.append({
                "landmarks": hand_landmarks,
                "hand_label": self._translate_handedness(raw_label, is_legacy=self.use_legacy),
                "cx": (lm[0].x + lm[9].x) * 0.5,
            })

        self._resolve_handedness(entries)

        hands = {HAND_RIGHT: None, HAND_LEFT: None}
        for e in entries:
            info = self._build_hand_info(e["landmarks"], e["hand_label"])
            hands[e["hand_label"]] = info
        return hands

    def close(self):
        if self.detector is not None:
            self.detector.close()


# =============================================================================
# 語音播報 (TTS)：優先 pyttsx3，失敗時改用 Windows 內建 System.Speech (PowerShell)
# =============================================================================
class Speaker:
    """背景執行緒依序播報文字，播完後呼叫 on_done（由主程式排回主執行緒）"""

    def __init__(self, on_done):
        self.on_done = on_done
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def say(self, text: str):
        self._queue.put(text)

    def stop(self):
        self._queue.put(None)

    def _worker(self):
        # pyttsx3 (SAPI5) 在子執行緒中需先初始化 COM
        try:
            import pythoncom
            pythoncom.CoInitialize()
        except Exception:
            try:
                import comtypes
                comtypes.CoInitialize()
            except Exception:
                pass

        while True:
            text = self._queue.get()
            if text is None:
                break
            ok = self._speak_pyttsx3(text) or self._speak_powershell(text)
            if not ok:
                print(f"[語音播報失敗] {text}（請安裝 pyttsx3：pip install pyttsx3）")
            try:
                self.on_done(text, ok)
            except Exception:
                pass

    @staticmethod
    def _speak_pyttsx3(text: str) -> bool:
        try:
            import pyttsx3
        except ImportError:
            return False
        try:
            engine = pyttsx3.init()
            # 嘗試選用中文語音 (Hanhan / Yating / Zhiwei / Huihui 等)
            for v in engine.getProperty("voices"):
                tag = f"{v.id} {v.name} {getattr(v, 'languages', '')}".lower()
                if any(k in tag for k in ("zh-tw", "zh_tw", "zh-cn", "chinese", "hanhan", "yating", "zhiwei", "huihui")):
                    engine.setProperty("voice", v.id)
                    break
            engine.setProperty("rate", TTS_RATE)
            engine.say(text)
            engine.runAndWait()
            engine.stop()
            return True
        except Exception as e:
            print(f"[pyttsx3 播報失敗] {e}")
            return False

    @staticmethod
    def _speak_powershell(text: str) -> bool:
        if not sys.platform.startswith("win"):
            return False
        b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
        ps = (
            "Add-Type -AssemblyName System.Speech;"
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
            "try { $s.SelectVoiceByHints('NotSet','NotSet',0,[System.Globalization.CultureInfo]'zh-TW') } catch {};"
            f"$t = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{b64}'));"
            "$s.Speak($t)"
        )
        try:
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps],
                check=True, timeout=20,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return True
        except Exception as e:
            print(f"[PowerShell 播報失敗] {e}")
            return False


# =============================================================================
# GUI 主程式
# =============================================================================
class SurgicalRecognitionApp:
    """手術室器械「給予／放置」手勢與語音雙模態辨識系統（5 秒循環 + 語音播報）"""

    # (關鍵字, 顯示名稱, 播報名稱)
    VOICE_KEYWORD_MAP = [
        ("刀", "手術刀 (#3 Scalpel)", "手術刀"),
        ("剪", "手術剪 (Scissors)", "手術剪"),
        ("鉗", "止血鉗 (Kelly Hemostat)", "止血鉗"),
        ("鑷", "鑷子 (Adson Forceps)", "鑷子"),
        ("針", "持針器 (Mayo-Hegar)", "持針器"),
        ("線", "縫線 (Suture)", "縫線"),
    ]

    ACTION_COLORS = {
        ACTION_GIVE: "#00E676",   # 綠：給予
        ACTION_PLACE: "#FFB74D",  # 橘：放置
        ACTION_NONE: "#90A4AE",
    }
    ACTION_RGBA = {
        ACTION_GIVE: (0, 230, 118, 255),
        ACTION_PLACE: (255, 183, 77, 255),
        ACTION_NONE: (176, 190, 197, 255),
    }

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("手術室器械手勢與語音雙模態辨識系統 (1:2:1 三區 & 給予／放置 & 5 秒循環)")
        self.root.geometry("1220x780")
        self.root.minsize(1060, 700)
        self.root.configure(bg="#1E242B")

        self.is_running = True

        # ---- 循環狀態 ----
        self.cycle_index = 1
        self.cycle_start = time.monotonic()
        self.cycle_frame_votes = {ACTION_GIVE: 0, ACTION_PLACE: 0}
        self.cycle_instrument = None      # (顯示名稱, 播報名稱)
        # ---- 播報狀態（播報中暫停循環並讓麥克風靜音）----
        self.is_speaking = False
        self.speak_epoch = 0
        self.mic_mute_until = 0.0

        self.pil_font_zone = self._load_pil_font(22)
        self.pil_font_tag = self._load_pil_font(16)

        # 手部狀態變數（手1=右手、手2=左手）
        self.hand_count_var = tk.StringVar(value="0 隻手")
        self.hand_vars = {}
        for label in (HAND_RIGHT, HAND_LEFT):
            self.hand_vars[label] = {
                "title": tk.StringVar(),
                "zone": tk.StringVar(value="區域：--"),
                "action": tk.StringVar(value="等待手勢"),
                "conf": tk.StringVar(value="0%"),
                "conf_val": tk.DoubleVar(value=0.0),
            }

        # 循環／語音狀態變數
        self.cycle_title_var = tk.StringVar(value="第 1 輪")
        self.cycle_remain_var = tk.StringVar(value=f"剩餘 {CYCLE_SEC:.1f} 秒")
        self.cycle_progress_val = tk.DoubleVar(value=0.0)
        self.cycle_gesture_var = tk.StringVar(value="手勢：--")
        self.cycle_instrument_var = tk.StringVar(value="器材：--")
        self.result_var = tk.StringVar(value="等待手勢與語音...")
        self.voice_raw_text_var = tk.StringVar(value="尚無語音輸入")
        self.voice_conf_var = tk.StringVar(value="0%")
        self.voice_conf_val = tk.DoubleVar(value=0.0)
        self.mic_status_var = tk.StringVar(value="初始化麥克風中...")

        self._setup_styles()
        self._build_gui()

        self.hand_tracker = None
        try:
            self.hand_tracker = MediaPipeHandTracker(max_hands=2)
        except Exception as e:
            messagebox.showerror("MediaPipe 初始化失敗", f"手部辨識模型載入失敗：\n{e}")

        self.cap = None
        self._init_camera()

        # 語音播報器（播完由背景執行緒呼叫，再排回主執行緒）
        self.speaker = Speaker(on_done=lambda text, ok: self.root.after(0, self._on_speak_done, text, ok))

        self.voice_thread = threading.Thread(target=self._voice_recognition_worker, daemon=True)
        self.voice_thread.start()

        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        self._update_video_loop()

    # ------------------------------------------------------------------ UI 建立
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
        for name, color in (("Gesture", "#00E676"), ("Voice", "#29B6F6"), ("Cycle", "#FFD54F")):
            style.configure(
                f"{name}.Horizontal.TProgressbar",
                troughcolor="#2A323D", background=color,
                bordercolor="#2A323D", lightcolor=color, darkcolor=color,
            )

    def _build_gui(self):
        header = tk.Frame(self.root, bg="#14191F", height=54)
        header.pack(fill=tk.X, side=tk.TOP)
        tk.Label(
            header, text="🏥 手術室器械手勢與語音雙模態辨識系統",
            font=("Microsoft JhengHei UI", 16, "bold"), fg="#ECEFF4", bg="#14191F", padx=20, pady=12,
        ).pack(side=tk.LEFT)
        tk.Label(
            header, textvariable=self.mic_status_var,
            font=("Microsoft JhengHei UI", 10), fg="#88C0D0", bg="#14191F", padx=20,
        ).pack(side=tk.RIGHT)

        main_frame = tk.Frame(self.root, bg="#1E242B", padx=14, pady=10)
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 左側：攝影機預覽
        left_card = tk.LabelFrame(
            main_frame, text=" 即時手部骨架與三區監控 (prepare : 盤 : 中立 = 1 : 2 : 1) ",
            font=("Microsoft JhengHei UI", 11, "bold"), fg="#A3BE8C", bg="#252C35",
            bd=2, relief=tk.GROOVE, padx=8, pady=8,
        )
        left_card.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 12))
        self.video_label = tk.Label(
            left_card, bg="#12161A", text="正在啟動攝影機...",
            fg="#D8DEE9", font=("Microsoft JhengHei UI", 13),
        )
        self.video_label.pack(fill=tk.BOTH, expand=True)

        # 右側面板
        right_panel = tk.Frame(main_frame, bg="#1E242B", width=420)
        right_panel.pack(side=tk.RIGHT, fill=tk.Y)
        right_panel.pack_propagate(False)

        # --- 手心方向辨識（手1=右手、手2=左手）---
        gesture_card = tk.LabelFrame(
            right_panel, text=" ✋ 手心方向辨識 (朝上＝給予／朝下＝放置) ",
            font=("Microsoft JhengHei UI", 11, "bold"), fg="#00E676", bg="#252C35",
            bd=2, relief=tk.GROOVE, padx=12, pady=6,
        )
        gesture_card.pack(fill=tk.X, pady=(0, 8))

        count_row = tk.Frame(gesture_card, bg="#1B2128", padx=10, pady=4)
        count_row.pack(fill=tk.X, pady=(0, 6))
        tk.Label(
            count_row, text="偵測手數：", font=("Microsoft JhengHei UI", 10, "bold"),
            fg="#ECEFF4", bg="#1B2128",
        ).pack(side=tk.LEFT)
        self.hand_count_lbl = tk.Label(
            count_row, textvariable=self.hand_count_var,
            font=("Microsoft JhengHei UI", 12, "bold"), fg="#FFD54F", bg="#1B2128",
        )
        self.hand_count_lbl.pack(side=tk.LEFT)

        self.hand_action_lbls = {}
        for label in (HAND_RIGHT, HAND_LEFT):
            self.hand_action_lbls[label] = self._create_hand_subcard(gesture_card, self.hand_vars[label])
            self._set_hand_slot(label, None)

        # --- 本輪循環（手勢 + 語音 → 結合）---
        cycle_card = tk.LabelFrame(
            right_panel, text=f" 每 {CYCLE_SEC:g} 秒循環：手勢 + 語音器材 → 結合播報 ",
            font=("Microsoft JhengHei UI", 11, "bold"), fg="#FFD54F", bg="#252C35",
            bd=2, relief=tk.GROOVE, padx=12, pady=6,
        )
        cycle_card.pack(fill=tk.X, pady=(0, 8))

        row = tk.Frame(cycle_card, bg="#252C35")
        row.pack(fill=tk.X)
        tk.Label(row, textvariable=self.cycle_title_var, font=("Microsoft JhengHei UI", 10, "bold"),
                 fg="#ECEFF4", bg="#252C35").pack(side=tk.LEFT)
        tk.Label(row, textvariable=self.cycle_remain_var, font=("Consolas", 11, "bold"),
                 fg="#FFD54F", bg="#252C35").pack(side=tk.RIGHT)
        ttk.Progressbar(
            cycle_card, style="Cycle.Horizontal.TProgressbar", orient=tk.HORIZONTAL,
            mode="determinate", maximum=100, variable=self.cycle_progress_val,
        ).pack(fill=tk.X, pady=(3, 5))

        row2 = tk.Frame(cycle_card, bg="#1B2128", padx=8, pady=4)
        row2.pack(fill=tk.X)
        self.cycle_gesture_lbl = tk.Label(row2, textvariable=self.cycle_gesture_var,
                                          font=("Microsoft JhengHei UI", 10, "bold"), fg="#90A4AE", bg="#1B2128")
        self.cycle_gesture_lbl.pack(side=tk.LEFT)
        self.cycle_instrument_lbl = tk.Label(row2, textvariable=self.cycle_instrument_var,
                                             font=("Microsoft JhengHei UI", 10, "bold"), fg="#90A4AE", bg="#1B2128")
        self.cycle_instrument_lbl.pack(side=tk.RIGHT)

        self.result_lbl = tk.Label(
            cycle_card, textvariable=self.result_var, font=("Microsoft JhengHei UI", 15, "bold"),
            fg="#90A4AE", bg="#151A20", pady=6, padx=8,
        )
        self.result_lbl.pack(fill=tk.X, pady=(6, 4))

        tk.Label(
            cycle_card, textvariable=self.voice_raw_text_var, font=("Microsoft JhengHei UI", 9),
            fg="#90A4AE", bg="#252C35", wraplength=380, justify=tk.LEFT,
        ).pack(anchor="w")
        conf_row = tk.Frame(cycle_card, bg="#252C35")
        conf_row.pack(fill=tk.X)
        tk.Label(conf_row, text="語音信心度：", font=("Microsoft JhengHei UI", 9),
                 fg="#B0BEC5", bg="#252C35").pack(side=tk.LEFT)
        tk.Label(conf_row, textvariable=self.voice_conf_var, font=("Consolas", 11, "bold"),
                 fg="#29B6F6", bg="#252C35").pack(side=tk.RIGHT)
        ttk.Progressbar(
            cycle_card, style="Voice.Horizontal.TProgressbar", orient=tk.HORIZONTAL,
            mode="determinate", maximum=100, variable=self.voice_conf_val,
        ).pack(fill=tk.X, pady=(2, 2))

        # --- 紀錄 ---
        log_card = tk.LabelFrame(
            right_panel, text=" 📋 給予／放置紀錄（口令：刀、剪、鉗、鑷、針、線） ",
            font=("Microsoft JhengHei UI", 10, "bold"), fg="#EBCB8B", bg="#252C35",
            bd=2, relief=tk.GROOVE, padx=8, pady=6,
        )
        log_card.pack(fill=tk.BOTH, expand=True)
        self.log_text = tk.Text(
            log_card, height=5, bg="#1B2128", fg="#D8DEE9", bd=0,
            font=("Microsoft JhengHei UI", 9), wrap=tk.WORD, state=tk.DISABLED,
        )
        self.log_text.pack(fill=tk.BOTH, expand=True)
        self.log_text.tag_configure(ACTION_GIVE, foreground=self.ACTION_COLORS[ACTION_GIVE])
        self.log_text.tag_configure(ACTION_PLACE, foreground=self.ACTION_COLORS[ACTION_PLACE])
        self.log_text.tag_configure("warn", foreground="#FF8A80")

    def _create_hand_subcard(self, parent, v: dict) -> tk.Label:
        """建立單隻手的資訊顯示子區塊"""
        box = tk.Frame(parent, bg="#1E252D", bd=1, relief=tk.SOLID, padx=10, pady=5)
        box.pack(fill=tk.X, pady=(0, 5))

        top_row = tk.Frame(box, bg="#1E252D")
        top_row.pack(fill=tk.X)
        tk.Label(top_row, textvariable=v["title"], font=("Microsoft JhengHei UI", 10, "bold"),
                 fg="#88C0D0", bg="#1E252D").pack(side=tk.LEFT)
        tk.Label(top_row, textvariable=v["zone"], font=("Microsoft JhengHei UI", 10, "bold"),
                 fg="#EBCB8B", bg="#1E252D").pack(side=tk.RIGHT)

        action_lbl = tk.Label(
            box, textvariable=v["action"], font=("Microsoft JhengHei UI", 13, "bold"),
            fg="#90A4AE", bg="#151A20", pady=3, padx=8,
        )
        action_lbl.pack(fill=tk.X, pady=(3, 3))

        conf_row = tk.Frame(box, bg="#1E252D")
        conf_row.pack(fill=tk.X)
        tk.Label(conf_row, text="手心方向信心度：", font=("Microsoft JhengHei UI", 9),
                 fg="#B0BEC5", bg="#1E252D").pack(side=tk.LEFT)
        tk.Label(conf_row, textvariable=v["conf"], font=("Consolas", 10, "bold"),
                 fg="#00E676", bg="#1E252D").pack(side=tk.RIGHT)
        ttk.Progressbar(
            box, style="Gesture.Horizontal.TProgressbar", orient=tk.HORIZONTAL,
            mode="determinate", maximum=100, variable=v["conf_val"],
        ).pack(fill=tk.X, pady=(2, 0))
        return action_lbl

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

    # ------------------------------------------------------------------ 手部顯示
    @staticmethod
    def _action_text(action: str) -> str:
        if action == ACTION_GIVE:
            return "給予（手心朝上）"
        if action == ACTION_PLACE:
            return "放置（手心朝下）"
        return "判斷中（請把手掌放平）"

    @staticmethod
    def _slot_name(label: str) -> str:
        return f"手1：{HAND_RIGHT}" if label == HAND_RIGHT else f"手2：{HAND_LEFT}"

    def _set_hand_slot(self, label: str, hand: dict | None):
        """更新右側面板中 右手(手1) / 左手(手2) 的顯示"""
        v = self.hand_vars[label]
        lbl = self.hand_action_lbls[label]
        if hand is None:
            v["title"].set(f"{self._slot_name(label)} (未偵測)")
            v["zone"].set("區域：--")
            v["action"].set("等待手勢")
            v["conf"].set("0%")
            v["conf_val"].set(0.0)
            lbl.config(fg=self.ACTION_COLORS[ACTION_NONE])
            return
        v["title"].set(self._slot_name(label))
        v["zone"].set(f"區域：【{hand['zone']}】")
        v["action"].set(self._action_text(hand["action"]))
        v["conf"].set(f"{hand['confidence']}%")
        v["conf_val"].set(float(hand["confidence"]))
        lbl.config(fg=self.ACTION_COLORS.get(hand["action"], self.ACTION_COLORS[ACTION_NONE]))

    def _draw_three_zones_and_hands(self, rgb_frame: np.ndarray, hands: dict) -> Image.Image:
        """繪製 1:2:1 三區、手數統計與每隻手的標籤"""
        h, w, _ = rgb_frame.shape
        zone_px = [(name, int(start * w), int(end * w)) for name, start, end in ZONE_BOUNDS]
        present = [hd for hd in (hands[HAND_RIGHT], hands[HAND_LEFT]) if hd is not None]
        active_zones = {hd["zone"] for hd in present}

        for _, zx_start, _ in zone_px[1:]:
            cv2.line(rgb_frame, (zx_start, 0), (zx_start, h), (180, 220, 255), 2, cv2.LINE_AA)

        pil_img = Image.fromarray(rgb_frame)
        draw = ImageDraw.Draw(pil_img, "RGBA")

        header_h = 44
        for zone_name, zx_start, zx_end in zone_px:
            is_active = zone_name in active_zones
            bg_color = (0, 180, 95, 165) if is_active else (20, 28, 38, 165)
            border_color = (0, 255, 140, 240) if is_active else (120, 150, 180, 180)
            draw.rectangle([zx_start + 2, 2, zx_end - 2, header_h], fill=bg_color, outline=border_color, width=2)
            bbox = draw.textbbox((0, 0), zone_name, font=self.pil_font_zone)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            tx = zx_start + ((zx_end - zx_start) - tw) // 2
            ty = (header_h - th) // 2 - 2
            draw.text((tx, ty), zone_name, font=self.pil_font_zone, fill=(255, 255, 255, 255))

        for hand in present:
            px = int(hand["cx"] * w)
            py = int(hand["cy"] * h)
            tag_text = f"手{hand['slot']} {hand['hand_label']}[{hand['zone']}] {hand['action']} ({hand['confidence']}%)"
            color = self.ACTION_RGBA.get(hand["action"], self.ACTION_RGBA[ACTION_NONE])
            tb = draw.textbbox((0, 0), tag_text, font=self.pil_font_tag)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            bx1 = max(6, min(w - tw - 18, px - tw // 2))
            by1 = max(header_h + 8, min(h - th - 18, py + 24))
            draw.rectangle([bx1 - 6, by1 - 4, bx1 + tw + 6, by1 + th + 6],
                           fill=(15, 23, 30, 200), outline=color, width=2)
            draw.text((bx1, by1), tag_text, font=self.pil_font_tag, fill=color)

        count_str = f"偵測手數：{len(present)} 隻手"
        cb = draw.textbbox((0, 0), count_str, font=self.pil_font_tag)
        cw, ch = cb[2] - cb[0], cb[3] - cb[1]
        draw.rectangle([10, h - ch - 20, 26 + cw, h - 8], fill=(20, 28, 38, 210), outline=(255, 213, 79, 220), width=1)
        draw.text((18, h - ch - 16), count_str, font=self.pil_font_tag, fill=(255, 213, 79, 255))
        return pil_img

    def _update_gesture_ui(self, hands: dict):
        """更新雙手顯示，並把本幀手勢累積到本輪投票"""
        present = [hd for hd in (hands[HAND_RIGHT], hands[HAND_LEFT]) if hd is not None]
        self.hand_count_var.set(f"{len(present)} 隻手")
        self.hand_count_lbl.config(fg="#00E676" if present else "#90A4AE")
        self._set_hand_slot(HAND_RIGHT, hands[HAND_RIGHT])
        self._set_hand_slot(HAND_LEFT, hands[HAND_LEFT])

        if self.is_speaking:
            return
        # 每幀取信心度最高、方向明確的手投一票
        valid = [hd for hd in present if hd["action"] in (ACTION_GIVE, ACTION_PLACE)]
        if valid:
            best = max(valid, key=lambda hd: hd["confidence"])
            self.cycle_frame_votes[best["action"]] += 1

    # ------------------------------------------------------------------ 循環邏輯
    def _cycle_gesture_result(self) -> tuple[str | None, int]:
        """回傳 (本輪確認的手勢 或 None, 勝出手勢的幀數)"""
        give, place = self.cycle_frame_votes[ACTION_GIVE], self.cycle_frame_votes[ACTION_PLACE]
        total = give + place
        if total == 0:
            return None, 0
        winner, count = (ACTION_GIVE, give) if give >= place else (ACTION_PLACE, place)
        if count >= MIN_GESTURE_FRAMES and count / total >= GESTURE_MAJORITY:
            return winner, count
        return None, count

    def _reset_cycle(self, next_index: bool = True):
        if next_index:
            self.cycle_index += 1
        self.cycle_start = time.monotonic()
        self.cycle_frame_votes = {ACTION_GIVE: 0, ACTION_PLACE: 0}
        self.cycle_instrument = None
        self.cycle_title_var.set(f"第 {self.cycle_index} 輪")
        self.cycle_instrument_var.set("器材：--")
        self.cycle_instrument_lbl.config(fg="#90A4AE")

    def _tick_cycle(self):
        """每次畫面更新時推進循環：顯示倒數，時間到就結算"""
        if self.is_speaking:
            self.cycle_remain_var.set("🔊 播報中...")
            return

        elapsed = time.monotonic() - self.cycle_start
        self.cycle_remain_var.set(f"剩餘 {max(0.0, CYCLE_SEC - elapsed):.1f} 秒")
        self.cycle_progress_val.set(min(100.0, elapsed / CYCLE_SEC * 100.0))

        gesture, count = self._cycle_gesture_result()
        if gesture:
            self.cycle_gesture_var.set(f"手勢：{gesture} ✔ ({count} 幀)")
            self.cycle_gesture_lbl.config(fg=self.ACTION_COLORS[gesture])
        else:
            self.cycle_gesture_var.set(f"手勢：確認中 ({count}/{MIN_GESTURE_FRAMES} 幀)")
            self.cycle_gesture_lbl.config(fg="#90A4AE")

        if elapsed >= CYCLE_SEC:
            self._finish_cycle()

    def _finish_cycle(self):
        """一輪結束：手勢與器材都有 → 結合、顯示、記錄並播報"""
        gesture, _ = self._cycle_gesture_result()
        inst = self.cycle_instrument
        stamp = time.strftime("%H:%M:%S")
        n = self.cycle_index

        if gesture and inst:
            display_name, spoken_name = inst
            self.result_var.set(f"{gesture}：{display_name}")
            self.result_lbl.config(fg=self.ACTION_COLORS[gesture])
            self._append_log(f"{stamp}  第{n}輪【{gesture}】{display_name}", gesture)
            self._start_speaking(f"{gesture}{spoken_name}")
            return  # 播報結束後才開始下一輪（見 _on_speak_done）

        if gesture and not inst:
            self.result_var.set(f"第{n}輪：{gesture}，未收到器材語音")
            self.result_lbl.config(fg="#FF8A80")
        elif inst and not gesture:
            self.result_var.set(f"第{n}輪：{inst[1]}，未確認手勢")
            self.result_lbl.config(fg="#FF8A80")
            self._append_log(f"{stamp}  第{n}輪 ⚠ {inst[0]}：未確認給予／放置手勢", "warn")
        else:
            self.result_var.set("等待手勢與語音...")
            self.result_lbl.config(fg="#90A4AE")
        self._reset_cycle()

    def _start_speaking(self, text: str):
        """開始播報：暫停循環、讓麥克風丟棄這段期間的聲音"""
        self.is_speaking = True
        self.speak_epoch += 1
        self.mic_status_var.set(f"🔊 播報中：{text}")
        self.speaker.say(text)

    def _on_speak_done(self, text: str, ok: bool):
        """（主執行緒）播報結束 → 恢復麥克風並開始下一輪"""
        if not self.is_running:
            return
        self.is_speaking = False
        self.speak_epoch += 1
        self.mic_mute_until = time.monotonic() + MIC_MUTE_AFTER_SPEAK
        if not ok:
            self._append_log(f"⚠ 語音播報失敗（請 pip install pyttsx3）：{text}", "warn")
        self._reset_cycle()

    def _append_log(self, text: str, tag: str | None = None):
        """在紀錄區最上方插入一筆紀錄（最多保留 50 筆）"""
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert("1.0", text + "\n", tag or ())
        if int(self.log_text.index("end-1c").split(".")[0]) > 50:
            self.log_text.delete("51.0", tk.END)
        self.log_text.config(state=tk.DISABLED)

    # ------------------------------------------------------------------ 影像迴圈
    def _update_video_loop(self):
        """擷取影像、繪製骨架與三區、累積手勢投票，並推進 5 秒循環"""
        if not self.is_running:
            return

        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret and frame is not None:
                frame = cv2.flip(frame, 1)  # 水平鏡像
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                hands = (
                    self.hand_tracker.process_and_draw(rgb_frame)
                    if self.hand_tracker is not None
                    else {HAND_RIGHT: None, HAND_LEFT: None}
                )
                self._update_gesture_ui(hands)
                pil_annotated = self._draw_three_zones_and_hands(rgb_frame, hands)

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
                self._update_gesture_ui({HAND_RIGHT: None, HAND_LEFT: None})

        self._tick_cycle()
        self.root.after(30, self._update_video_loop)

    # ------------------------------------------------------------------ 語音辨識
    def _parse_voice_command(self, text: str, api_conf):
        """關鍵字對應器械：回傳 ((顯示名稱, 播報名稱) 或 None, 信心度)"""
        for keyword, display_name, spoken_name in self.VOICE_KEYWORD_MAP:
            if keyword in text:
                if api_conf is not None and api_conf > 0:
                    conf = max(90, min(99, int(round(api_conf * 100))))
                else:
                    conf = 95
                return (display_name, spoken_name), conf
        fallback_conf = int(round(api_conf * 100)) if (api_conf and api_conf > 0) else 45
        return None, min(65, max(30, fallback_conf))

    def _update_voice_ui(self, raw_text, confidence, status_msg=None):
        """從主執行緒安全更新語音資訊"""
        if not self.is_running:
            return
        if raw_text is not None:
            self.voice_raw_text_var.set(raw_text)
        if confidence is not None:
            self.voice_conf_var.set(f"{confidence}%")
            self.voice_conf_val.set(float(confidence))
        if status_msg is not None and not self.is_speaking:
            self.mic_status_var.set(status_msg)

    def _on_voice_command(self, transcript: str, api_conf, epoch: int):
        """（主執行緒）語音結果存入本輪；本輪結束時才與手勢結合"""
        if not self.is_running or self.is_speaking or epoch != self.speak_epoch:
            return  # 播報期間或播報前錄到的聲音一律丟棄
        inst, conf = self._parse_voice_command(transcript, api_conf)
        self._update_voice_ui(f"辨識原文：「{transcript}」", conf, "🟢 麥克風監聽中...")
        if inst is None:
            return
        self.cycle_instrument = inst  # 同一輪多次口令以最後一次為準
        self.cycle_instrument_var.set(f"器材：{inst[1]} ✔")
        self.cycle_instrument_lbl.config(fg="#29B6F6")

    def _voice_recognition_worker(self):
        """背景執行緒：持續監聽麥克風並呼叫 Google Speech API (zh-TW)"""
        recognizer = sr.Recognizer()
        recognizer.dynamic_energy_threshold = True
        recognizer.pause_threshold = 0.6

        try:
            mic = sr.Microphone()
        except Exception as e:
            self.root.after(0, self._update_voice_ui, f"麥克風初始化失敗：{e}", 0, "🔴 麥克風未連接或無權限")
            return

        try:
            with mic as source:
                self.root.after(0, self._update_voice_ui, None, None, "🟡 正在校正環境背景音量...")
                recognizer.adjust_for_ambient_noise(source, duration=1.0)
        except Exception as e:
            self.root.after(0, self._update_voice_ui, f"請檢查系統麥克風權限：{e}", 0, "🔴 麥克風無法存取")
            return

        while self.is_running:
            # 播報中或剛播完：不收音，避免把系統播報聲當成口令
            if self.is_speaking or time.monotonic() < self.mic_mute_until:
                time.sleep(0.1)
                continue
            epoch = self.speak_epoch
            try:
                with mic as source:
                    self.root.after(0, self._update_voice_ui, None, None,
                                    "🟢 麥克風監聽中 (手心朝上/朝下 + 說出器械名稱)...")
                    audio = recognizer.listen(source, timeout=3.0, phrase_time_limit=4.0)

                if not self.is_running:
                    break
                if self.is_speaking or epoch != self.speak_epoch:
                    continue

                self.root.after(0, self._update_voice_ui, None, None, "🔵 語音辨識分析中...")
                response = recognizer.recognize_google(audio, language="zh-TW", show_all=True)

                if isinstance(response, dict) and response.get("alternative"):
                    best = response["alternative"][0]
                    transcript = best.get("transcript", "").strip()
                    api_conf = best.get("confidence", None)
                    if transcript:
                        self.root.after(0, self._on_voice_command, transcript, api_conf, epoch)
                    else:
                        self.root.after(0, self._update_voice_ui, "未偵測到有效語音內容", 0, "🟢 麥克風監聽中...")
                else:
                    raise sr.UnknownValueError()

            except sr.WaitTimeoutError:
                continue
            except sr.UnknownValueError:
                self.root.after(0, self._update_voice_ui, "偵測到環境聲響（無法辨識為清晰口令）", 15,
                                "🟢 麥克風監聽中...")
            except sr.RequestError as e:
                self.root.after(0, self._update_voice_ui, f"Google Speech API 無法連線: {e}", 0,
                                "🟠 語音 API 網路連線異常")
                time.sleep(2.0)
            except Exception as e:
                if self.is_running:
                    self.root.after(0, self._update_voice_ui, f"語音處理發生例外: {e}", 0, "🟠 語音模組重試中...")
                time.sleep(1.0)

    def on_closing(self):
        """安全關閉視窗、停止背景執行緒並釋放攝影機與 MediaPipe 資源"""
        self.is_running = False
        try:
            self.speaker.stop()
        except Exception:
            pass
        try:
            if self.cap is not None and self.cap.isOpened():
                self.cap.release()
        except Exception:
            pass
        try:
            if self.hand_tracker is not None:
                self.hand_tracker.close()
        except Exception:
            pass
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = SurgicalRecognitionApp(root)
    root.mainloop()