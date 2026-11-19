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

# 手掌法向量強度門檻（手掌側立時無法判斷方向）
PALM_NORMAL_THRESHOLD = 0.12

# ---- 流程設定 ----
CONFIRM_FRAMES = 8          # 同一手勢連續約幾幀才「確認」（30ms/幀 → 約 0.25 秒）
HAND_LOST_SEC = 1.0         # 手離開畫面超過幾秒才判定為「停止動作」（避免偵測閃爍）
LISTEN_TIMEOUT_SEC = 10.0   # 確認手勢後，等待語音說出器具的最長秒數
MIC_MUTE_AFTER_SPEAK = 0.6  # 播報結束後麥克風再靜音幾秒（避免收到自己的回音）
TTS_RATE = 170              # pyttsx3 語速
# 播報語音關鍵字（Windows 內建語音，離線可用）
VOICE_KEYS_ZH = ("zh-tw", "zh_tw", "zh-cn", "chinese", "hanhan", "yating", "zhiwei", "huihui")
VOICE_KEYS_EN = ("en-us", "en_us", "en-gb", "english", "zira", "david", "mark")

# ---- 語音辨識引擎：faster-whisper（本機離線執行）----
#   安裝：pip install faster-whisper（第一次執行會自動下載模型，之後可離線）
#   模型大小：tiny / base / small / medium（越大越準越慢；筆電 CPU 建議 small）
WHISPER_MODEL = "small"         # 也可以填本機資料夾路徑，例如 r"C:\models\faster-whisper-small"
WHISPER_DEVICE = "cpu"          # 有 NVIDIA GPU 可改 "cuda"
WHISPER_COMPUTE = "int8"        # CPU 用 int8；GPU 可改 "float16"
WHISPER_BEAM_SIZE = 1           # 1 最快；5 較準但較慢
# 提示詞：引導 Whisper 輸出繁體中文並偏向辨識這些器具名稱
# 語音語言："auto" = 中英文自動判斷；"zh" = 只說中文；"en" = 只說英文
#   只用一種語言時，固定語言會比 auto 更準（短口令自動判斷語言偶爾會猜錯）
VOICE_LANGUAGE = "auto"
WHISPER_PROMPT = ("手術室口令：手術刀、手術剪、止血鉗、鑷子、持針器、縫線。"
                  "Surgical commands: scalpel, scissors, hemostat, forceps, needle holder, suture.")
# VAD（語音活動偵測）：口令常只有 1~3 個字，放寬最短語音長度並在前後多留一點聲音，避免短口令被濾掉
WHISPER_VAD_PARAMS = {"min_speech_duration_ms": 100, "speech_pad_ms": 300}

# 手勢名稱
G_GIVE = "給予"
G_RETRIEVE = "放下器械"
G_NONE = "判斷中"
ACTIONS = (G_GIVE, G_RETRIEVE)   # 會觸發機器人回應的兩種動作

# 機器人說的話
# 依使用者說話的語言回覆：說中文 → 中文回覆；說英文 → 英文回覆
#   ask      ：手心朝上時先詢問（此時還不知道使用者要說哪種語言 → 用「上一次說話的語言」）
#   give     ：辨識到器具後的回覆，{inst} 會換成器具名稱
#   retrieve ：放下動作時的回覆（同樣用上一次說話的語言）
ROBOT_TEXTS = {
    "zh": {"ask": "需要什麼？", "give": "給予{inst}", "retrieve": "準備拿走器械"},
    "en": {"ask": "What do you need?", "give": "Here is the {inst}.", "retrieve": "Ready to take the instrument."},
}
DEFAULT_REPLY_LANG = "zh"    # 程式啟動時、還沒聽過任何口令前使用的語言

# 流程狀態
S_IDLE = "IDLE"            # 等待手勢
S_ASKING = "ASKING"        # 手心朝上：機器人正在說「需要什麼？」
S_LISTENING = "LISTENING"  # 已確認手勢，正在聽器具名稱
S_SPEAKING = "SPEAKING"    # 機器人回覆中（給予器具／準備拿走器械）
S_PAUSED = "PAUSED"        # 手不在畫面 → 停止動作

HAND_RIGHT = "右手"
HAND_LEFT = "左手"

STOP_TEXT = "停止動作"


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


def _dist_2d(p1, p2) -> float:
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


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


# =============================================================================
# 手勢分類：手心朝上（給予）／握拳（放下器械）
# =============================================================================
class HandGestureClassifier:
    """
    1. 先看四指（食、中、無名、小指）彎曲狀態：
       - 至少 3 指彎曲 → 握拳（手中拿著器具）→「放下器械」
       - 至少 3 指伸直 → 張開手掌，再判斷手心方向
    2. 張開手掌時，以手腕(0)、食指根部(5)、小指根部(17) 的 2D 外積正負號
       判斷手心面向鏡頭或手背面向鏡頭（需搭配左右手），手心朝上 →「給予」
    """

    FINGERS = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))  # (MCP, PIP, TIP)

    @classmethod
    def classify(cls, hand_landmarks, hand_label: str) -> tuple[str, int]:
        """輸出: (手勢 '給予' / '放下器械' / '判斷中', 信心度 0~100)"""
        lm = _landmark_list(hand_landmarks)
        wrist = lm[0]
        palm_scale = max(_dist_2d(wrist, lm[9]), 1e-4)

        extended, curled, curl_scores = 0, 0, []
        for mcp, pip, tip in cls.FINGERS:
            ang = _angle_deg(lm[mcp], lm[pip], lm[tip])
            d_tip = _dist_2d(lm[tip], wrist) / palm_scale
            d_pip = _dist_2d(lm[pip], wrist) / palm_scale
            if ang > 150 and d_tip > d_pip * 1.15:
                extended += 1
            if ang < 120 or d_tip < d_pip * 1.05:
                curled += 1
            curl_scores.append(max(0.0, min(1.0, (160 - ang) / 100.0)))

        # 握拳（拿著器具）
        if curled >= 3:
            curl_ratio = sum(curl_scores) / len(curl_scores)
            return G_RETRIEVE, min(99, int(70 + curl_ratio * 29))

        # 張開手掌 → 判斷手心方向
        if extended >= 3:
            palm_up, conf = cls._palm_up(lm, hand_label)
            if palm_up is None:
                return G_NONE, conf
            # 手心朝下不對應任何動作，視為一般「等待手勢」
            return (G_GIVE, conf) if palm_up else (G_NONE, 20)

        return G_NONE, 20

    @staticmethod
    def _palm_up(lm, hand_label: str) -> tuple[bool | None, int]:
        wrist, index_mcp, pinky_mcp = lm[0], lm[5], lm[17]
        v1 = (index_mcp.x - wrist.x, index_mcp.y - wrist.y)
        v2 = (pinky_mcp.x - wrist.x, pinky_mcp.y - wrist.y)
        norm = math.hypot(*v1) * math.hypot(*v2)
        if norm < 1e-8:
            return None, 0
        s = (v1[0] * v2[1] - v1[1] * v2[0]) / norm
        if abs(s) < PALM_NORMAL_THRESHOLD:
            return None, int(abs(s) / PALM_NORMAL_THRESHOLD * 40)

        # 鏡像畫面中：右手手心面向鏡頭 → s > 0；左手相反
        is_left = hand_label == HAND_LEFT
        facing_camera = (s < 0) if is_left else (s > 0)
        palm_up = facing_camera if PALM_UP_WHEN_FACING_CAMERA else not facing_camera
        strength = min(1.0, (abs(s) - PALM_NORMAL_THRESHOLD) / 0.35)
        return palm_up, min(99, int(65 + strength * 34))


def get_zone(hand_landmarks) -> tuple[str, float, float]:
    """依手掌中心 (0 與 9 的中點) 判斷所在區域（1:2:1）→ (區域, cx, cy)"""
    lm = _landmark_list(hand_landmarks)
    cx = (lm[0].x + lm[9].x) * 0.5
    cy = (lm[0].y + lm[9].y) * 0.5
    for name, _, end in ZONE_BOUNDS:
        if cx < end:
            return name, cx, cy
    return ZONE_BOUNDS[-1][0], cx, cy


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
        """兩隻手被標成同一邊或未知時，改用畫面位置判斷（鏡像畫面：右手在畫面右側）"""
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

    def process_and_draw(self, rgb_frame) -> dict:
        """
        偵測最多兩隻手並在 rgb_frame 上繪製綠色骨架
        回傳 {'右手': info 或 None, '左手': info 或 None}
        info: landmarks / hand_label / slot / zone / gesture / confidence / cx / cy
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
            zone, cx, cy = get_zone(e["landmarks"])
            gesture, conf = HandGestureClassifier.classify(e["landmarks"], e["hand_label"])
            hands[e["hand_label"]] = {
                "landmarks": e["landmarks"],
                "hand_label": e["hand_label"],
                "slot": 1 if e["hand_label"] == HAND_RIGHT else 2,
                "zone": zone,
                "gesture": gesture,
                "confidence": conf,
                "cx": cx,
                "cy": cy,
            }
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

    def say(self, text: str, lang: str = "zh"):
        self._queue.put((text, lang))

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
            item = self._queue.get()
            if item is None:
                break
            text, lang = item
            ok = self._speak_pyttsx3(text, lang) or self._speak_powershell(text, lang)
            if not ok:
                print(f"[語音播報失敗] {text}（請安裝 pyttsx3：pip install pyttsx3）")
            try:
                self.on_done(text, ok)
            except Exception:
                pass

    @staticmethod
    def _speak_pyttsx3(text: str, lang: str) -> bool:
        try:
            import pyttsx3
        except ImportError:
            return False
        try:
            engine = pyttsx3.init()
            # 依語言挑 Windows 已安裝的語音（中文：Hanhan/Yating/Zhiwei…；英文：Zira/David/Mark…）
            keys = VOICE_KEYS_EN if lang == "en" else VOICE_KEYS_ZH
            for v in engine.getProperty("voices"):
                tag = f"{v.id} {v.name} {getattr(v, 'languages', '')}".lower()
                if any(k in tag for k in keys):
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
    def _speak_powershell(text: str, lang: str) -> bool:
        if not sys.platform.startswith("win"):
            return False
        b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
        ps = (
            "Add-Type -AssemblyName System.Speech;"
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
            f"try {{ $s.SelectVoiceByHints('NotSet','NotSet',0,[System.Globalization.CultureInfo]'{'en-US' if lang == 'en' else 'zh-TW'}') }} catch {{}};"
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
    """
    手術室器械手勢與語音雙模態辨識系統
    流程：手心朝上 → 機器人問「需要什麼？」→ 收音辨識器具 → 回覆「給予＋器具」
          握拳放下   → 機器人說「準備拿走器械」（不收音）
          手離開畫面 → 停止動作；手回來 → 重新辨識手勢
    """

    # (關鍵字, 顯示名稱, 播報名稱)
    # (關鍵字們, 顯示名稱, 播報名稱)
    # 含簡體字（Whisper 有時輸出簡體）與英文（比對時不分大小寫）
    VOICE_KEYWORD_MAP = [
        # (關鍵字們, 顯示名稱, 中文播報名稱, 英文播報名稱)
        (("刀", "scalpel", "knife", "blade"), "手術刀 (#3 Scalpel)", "手術刀", "scalpel"),
        (("剪", "scissor", "metzenbaum"), "手術剪 (Scissors)", "手術剪", "scissors"),
        (("鉗", "钳", "hemostat", "kelly", "clamp"), "止血鉗 (Kelly Hemostat)", "止血鉗", "hemostat"),
        (("鑷", "镊", "forcep", "tweezer", "adson", "pickup"), "鑷子 (Adson Forceps)", "鑷子", "forceps"),
        (("針", "针", "needle holder", "needle driver", "hegar"), "持針器 (Mayo-Hegar)", "持針器", "needle holder"),
        (("線", "线", "suture", "thread"), "縫線 (Suture)", "縫線", "suture"),
    ]

    GESTURE_COLORS = {
        G_GIVE: "#00E676",       # 綠：給予
        G_RETRIEVE: "#FFB74D",   # 橘：放下器械
        G_NONE: "#90A4AE",
        STOP_TEXT: "#FF5252",    # 紅：停止動作
    }
    GESTURE_RGBA = {
        G_GIVE: (0, 230, 118, 255),
        G_RETRIEVE: (255, 183, 77, 255),
        G_NONE: (176, 190, 197, 255),
    }

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("手術室器械手勢與語音雙模態辨識系統 (給予／放下器械／停止動作)")
        self.root.geometry("1220x780")
        self.root.minsize(1060, 700)
        self.root.configure(bg="#1E242B")

        self.is_running = True
        self.ui_queue = queue.Queue()   # 背景執行緒 → 主執行緒的 UI 更新佇列（Tkinter 只能在主執行緒操作）
        self.voice_ready = False        # Whisper 模型與麥克風都就緒後才允許進入「聆聽中」

        # ---- 流程狀態機 ----
        self.state = S_IDLE
        self.action = None              # 目前進行中的動作（給予／放下器械）
        self.speaking_text = ""         # 機器人正在說的話（顯示用）
        self.reply_lang = DEFAULT_REPLY_LANG  # 回覆語言：跟著使用者上一次說的語言
        self.listen_deadline = 0.0
        self.paused_action = None       # 停止動作時被中斷的動作（僅顯示用）
        self.listen_epoch = 0           # 狀態改變就 +1，丟棄過期的語音結果
        self.mic_mute_until = 0.0
        # ---- 手勢確認 ----
        self.last_hand_seen = time.monotonic()
        self.candidate = None
        self.candidate_count = 0
        self.blocked_action = None      # 剛完成的動作需先放下／換手勢才能再次觸發

        self.pil_font_zone = self._load_pil_font(22)
        self.pil_font_tag = self._load_pil_font(16)
        self.pil_font_big = self._load_pil_font(54)

        # 手部狀態變數（手1=右手、手2=左手）
        self.hand_count_var = tk.StringVar(value="0 隻手")
        self.hand_vars = {}
        for label in (HAND_RIGHT, HAND_LEFT):
            self.hand_vars[label] = {
                "title": tk.StringVar(),
                "zone": tk.StringVar(value="區域：--"),
                "gesture": tk.StringVar(value="等待手勢"),
                "conf": tk.StringVar(value="0%"),
                "conf_val": tk.DoubleVar(value=0.0),
            }

        # 流程／語音狀態變數
        self.state_var = tk.StringVar(value="等待手勢")
        self.detail_var = tk.StringVar(value="手心朝上＝給予　／　握拳放下＝準備拿走器械")
        self.progress_val = tk.DoubleVar(value=0.0)
        self.result_var = tk.StringVar(value="最後結果：--")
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

        self.speaker = Speaker(on_done=lambda text, ok: self._post(self._on_speak_done, text, ok))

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
        for name, color in (("Gesture", "#00E676"), ("Voice", "#29B6F6"), ("Flow", "#FFD54F")):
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

        # --- 手勢辨識（手1=右手、手2=左手）---
        gesture_card = tk.LabelFrame(
            right_panel, text=" ✋ 手勢辨識 (手心朝上＝給予／握拳＝放下器械) ",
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

        self.hand_gesture_lbls = {}
        for label in (HAND_RIGHT, HAND_LEFT):
            self.hand_gesture_lbls[label] = self._create_hand_subcard(gesture_card, self.hand_vars[label])
            self._set_hand_slot(label, None)

        # --- 流程狀態 ---
        flow_card = tk.LabelFrame(
            right_panel, text=" 🔁 流程：手勢確認 → 機器人回應 → 語音器具 → 回覆 ",
            font=("Microsoft JhengHei UI", 11, "bold"), fg="#FFD54F", bg="#252C35",
            bd=2, relief=tk.GROOVE, padx=12, pady=6,
        )
        flow_card.pack(fill=tk.X, pady=(0, 8))

        self.state_lbl = tk.Label(
            flow_card, textvariable=self.state_var, font=("Microsoft JhengHei UI", 15, "bold"),
            fg="#90A4AE", bg="#151A20", pady=6, padx=8,
        )
        self.state_lbl.pack(fill=tk.X, pady=(2, 4))
        tk.Label(
            flow_card, textvariable=self.detail_var, font=("Microsoft JhengHei UI", 10),
            fg="#D8DEE9", bg="#252C35", wraplength=380, justify=tk.LEFT,
        ).pack(anchor="w")
        ttk.Progressbar(
            flow_card, style="Flow.Horizontal.TProgressbar", orient=tk.HORIZONTAL,
            mode="determinate", maximum=100, variable=self.progress_val,
        ).pack(fill=tk.X, pady=(3, 6))

        self.result_lbl = tk.Label(
            flow_card, textvariable=self.result_var, font=("Microsoft JhengHei UI", 12, "bold"),
            fg="#ECEFF4", bg="#1B2128", pady=4, padx=8, anchor="w",
        )
        self.result_lbl.pack(fill=tk.X, pady=(0, 4))

        tk.Label(
            flow_card, textvariable=self.voice_raw_text_var, font=("Microsoft JhengHei UI", 9),
            fg="#90A4AE", bg="#252C35", wraplength=380, justify=tk.LEFT,
        ).pack(anchor="w")
        conf_row = tk.Frame(flow_card, bg="#252C35")
        conf_row.pack(fill=tk.X)
        tk.Label(conf_row, text="語音信心度：", font=("Microsoft JhengHei UI", 9),
                 fg="#B0BEC5", bg="#252C35").pack(side=tk.LEFT)
        tk.Label(conf_row, textvariable=self.voice_conf_var, font=("Consolas", 11, "bold"),
                 fg="#29B6F6", bg="#252C35").pack(side=tk.RIGHT)
        ttk.Progressbar(
            flow_card, style="Voice.Horizontal.TProgressbar", orient=tk.HORIZONTAL,
            mode="determinate", maximum=100, variable=self.voice_conf_val,
        ).pack(fill=tk.X, pady=(2, 2))

        # --- 紀錄 ---
        log_card = tk.LabelFrame(
            right_panel, text=" 📋 動作紀錄（口令：刀剪鉗鑷針線／scalpel, scissors…） ",
            font=("Microsoft JhengHei UI", 10, "bold"), fg="#EBCB8B", bg="#252C35",
            bd=2, relief=tk.GROOVE, padx=8, pady=6,
        )
        log_card.pack(fill=tk.BOTH, expand=True)
        self.log_text = tk.Text(
            log_card, height=5, bg="#1B2128", fg="#D8DEE9", bd=0,
            font=("Microsoft JhengHei UI", 9), wrap=tk.WORD, state=tk.DISABLED,
        )
        self.log_text.pack(fill=tk.BOTH, expand=True)
        self.log_text.tag_configure(G_GIVE, foreground=self.GESTURE_COLORS[G_GIVE])
        self.log_text.tag_configure(G_RETRIEVE, foreground=self.GESTURE_COLORS[G_RETRIEVE])
        self.log_text.tag_configure("stop", foreground=self.GESTURE_COLORS[STOP_TEXT])
        self.log_text.tag_configure("info", foreground="#90A4AE")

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

        gesture_lbl = tk.Label(
            box, textvariable=v["gesture"], font=("Microsoft JhengHei UI", 13, "bold"),
            fg="#90A4AE", bg="#151A20", pady=3, padx=8,
        )
        gesture_lbl.pack(fill=tk.X, pady=(3, 3))

        conf_row = tk.Frame(box, bg="#1E252D")
        conf_row.pack(fill=tk.X)
        tk.Label(conf_row, text="手勢信心度：", font=("Microsoft JhengHei UI", 9),
                 fg="#B0BEC5", bg="#1E252D").pack(side=tk.LEFT)
        tk.Label(conf_row, textvariable=v["conf"], font=("Consolas", 10, "bold"),
                 fg="#00E676", bg="#1E252D").pack(side=tk.RIGHT)
        ttk.Progressbar(
            box, style="Gesture.Horizontal.TProgressbar", orient=tk.HORIZONTAL,
            mode="determinate", maximum=100, variable=v["conf_val"],
        ).pack(fill=tk.X, pady=(2, 0))
        return gesture_lbl

    def _init_camera(self):
        """初始化攝影機並處理無攝影機權限或硬體缺失的防呆"""
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap or not self.cap.isOpened():
                self.cap = None
                self.video_label.config(
                    text="⚠️ 無法開啟攝影機\n請確認攝影機是否連接或已授予權限。",
                    fg="#FF8A80",
                )
        except Exception as e:
            self.cap = None
            self.video_label.config(text=f"⚠️ 攝影機初始化失敗:\n{e}", fg="#FF8A80")

    # ------------------------------------------------------------------ 手部顯示
    @staticmethod
    def _gesture_text(gesture: str) -> str:
        return {
            G_GIVE: "給予（手心朝上）",
            G_RETRIEVE: "放下器械（握拳）",
        }.get(gesture, "等待手勢")

    @staticmethod
    def _slot_name(label: str) -> str:
        return f"手1：{HAND_RIGHT}" if label == HAND_RIGHT else f"手2：{HAND_LEFT}"

    def _set_hand_slot(self, label: str, hand: dict | None):
        """更新右側面板中 右手(手1) / 左手(手2) 的顯示"""
        v = self.hand_vars[label]
        lbl = self.hand_gesture_lbls[label]
        if hand is None:
            v["title"].set(f"{self._slot_name(label)} (未偵測)")
            v["zone"].set("區域：--")
            v["gesture"].set("等待手勢")
            v["conf"].set("0%")
            v["conf_val"].set(0.0)
            lbl.config(fg=self.GESTURE_COLORS[G_NONE])
            return
        v["title"].set(self._slot_name(label))
        v["zone"].set(f"區域：【{hand['zone']}】")
        v["gesture"].set(self._gesture_text(hand["gesture"]))
        v["conf"].set(f"{hand['confidence']}%")
        v["conf_val"].set(float(hand["confidence"]))
        lbl.config(fg=self.GESTURE_COLORS.get(hand["gesture"], self.GESTURE_COLORS[G_NONE]))

    def _draw_three_zones_and_hands(self, rgb_frame: np.ndarray, hands: dict) -> Image.Image:
        """繪製 1:2:1 三區、手部標籤、目前流程狀態；停止動作時畫面中央顯示大字"""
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
            tag_text = f"手{hand['slot']} {hand['hand_label']}[{hand['zone']}] {hand['gesture']} ({hand['confidence']}%)"
            color = self.GESTURE_RGBA.get(hand["gesture"], self.GESTURE_RGBA[G_NONE])
            tb = draw.textbbox((0, 0), tag_text, font=self.pil_font_tag)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            bx1 = max(6, min(w - tw - 18, px - tw // 2))
            by1 = max(header_h + 8, min(h - th - 18, py + 24))
            draw.rectangle([bx1 - 6, by1 - 4, bx1 + tw + 6, by1 + th + 6],
                           fill=(15, 23, 30, 200), outline=color, width=2)
            draw.text((bx1, by1), tag_text, font=self.pil_font_tag, fill=color)

        # 停止動作：畫面中央大字
        if self.state == S_PAUSED:
            draw.rectangle([0, header_h + 2, w, h], fill=(0, 0, 0, 90))
            sb = draw.textbbox((0, 0), STOP_TEXT, font=self.pil_font_big)
            sw, sh = sb[2] - sb[0], sb[3] - sb[1]
            sx, sy = (w - sw) // 2, (h - sh) // 2
            draw.rectangle([sx - 24, sy - 16, sx + sw + 24, sy + sh + 28],
                           fill=(60, 10, 10, 210), outline=(255, 82, 82, 255), width=3)
            draw.text((sx, sy), STOP_TEXT, font=self.pil_font_big, fill=(255, 82, 82, 255))

        # 左下角：手數 + 流程狀態
        status = f"偵測手數：{len(present)} 隻手 ｜ {self.state_var.get()}"
        cb = draw.textbbox((0, 0), status, font=self.pil_font_tag)
        cw, ch = cb[2] - cb[0], cb[3] - cb[1]
        draw.rectangle([10, h - ch - 20, 26 + cw, h - 8], fill=(20, 28, 38, 210), outline=(255, 213, 79, 220), width=1)
        draw.text((18, h - ch - 16), status, font=self.pil_font_tag, fill=(255, 213, 79, 255))
        return pil_img

    def _update_hands(self, hands: dict) -> str | None:
        """更新雙手顯示並累積手勢確認，回傳已確認的動作（或 None）"""
        present = [hd for hd in (hands[HAND_RIGHT], hands[HAND_LEFT]) if hd is not None]
        self.hand_count_var.set(f"{len(present)} 隻手")
        self.hand_count_lbl.config(fg="#00E676" if present else "#90A4AE")
        self._set_hand_slot(HAND_RIGHT, hands[HAND_RIGHT])
        self._set_hand_slot(HAND_LEFT, hands[HAND_LEFT])

        if present:
            self.last_hand_seen = time.monotonic()

        # 本幀主要手勢：右手(手1)優先，其次左手(手2)
        gesture = None
        for label in (HAND_RIGHT, HAND_LEFT):
            hd = hands[label]
            if hd is not None and hd["gesture"] in ACTIONS:
                gesture = hd["gesture"]
                break

        # 連續幀確認（偶爾一兩幀誤判只會慢慢扣分，不會整個歸零）
        if gesture is None:
            self.candidate_count = max(0, self.candidate_count - 1)
            if self.candidate_count == 0:
                self.candidate = None
        elif gesture == self.candidate:
            self.candidate_count = min(CONFIRM_FRAMES * 3, self.candidate_count + 1)
        else:
            self.candidate = gesture
            self.candidate_count = 1

        # 手勢放下或換成別的 → 解除「剛完成的動作」鎖定
        if self.blocked_action is not None and self.candidate != self.blocked_action:
            self.blocked_action = None

        if self.candidate is not None and self.candidate_count >= CONFIRM_FRAMES:
            return self.candidate
        return None

    # ------------------------------------------------------------------ 流程狀態機
    def _set_state(self, state: str, action: str | None = None):
        self.state = state
        self.action = action
        self.listen_epoch += 1  # 狀態一改變，正在進行的聆聽結果就作廢

    def _tick_flow(self, confirmed: str | None):
        """每幀推進流程：停止動作 / 繼續動作 / 手勢確認 → 聆聽 / 逾時"""
        now = time.monotonic()

        # 機器人說話中（詢問或回覆）：等說完再繼續，不處理手勢
        if self.state in (S_ASKING, S_SPEAKING):
            self._render_flow()
            return

        hand_gone = (now - self.last_hand_seen) > HAND_LOST_SEC

        # 1) 手離開畫面 → 停止動作（中斷目前流程，已辨識的手勢與器具一律作廢）
        if hand_gone:
            if self.state != S_PAUSED:
                self.paused_action = self.action
                self._set_state(S_PAUSED)
                self.candidate, self.candidate_count = None, 0
                self.blocked_action = None
                tip = f"（中斷：{self.paused_action}）" if self.paused_action else ""
                self._append_log(f"{time.strftime('%H:%M:%S')}  {STOP_TEXT}{tip}", "stop")
            self._render_flow()
            return

        # 2) 手又出現 → 從頭重新辨識手勢
        if self.state == S_PAUSED:
            self._set_state(S_IDLE)
            self.paused_action = None
            self._append_log(f"{time.strftime('%H:%M:%S')}  手回到畫面，重新辨識手勢", "info")

        # 3) 手勢確認 → 機器人回應
        #    給予：先問「需要什麼？」，說完才收音（語音模型需已就緒）
        #    放下器械：直接說「準備拿走器械」，不收音
        if confirmed and confirmed != self.blocked_action:
            if confirmed == G_GIVE and self.state == S_IDLE and self.voice_ready:
                ask = ROBOT_TEXTS[self.reply_lang]["ask"]
                self._append_log(f"{time.strftime('%H:%M:%S')}  {G_GIVE} → 機器人：{ask}", G_GIVE)
                self._robot_say(S_ASKING, G_GIVE, ask)
                self._render_flow()
                return
            if confirmed == G_RETRIEVE and self.state in (S_IDLE, S_LISTENING):
                retrieve = ROBOT_TEXTS[self.reply_lang]["retrieve"]
                self.result_var.set(f"最後結果：{retrieve}")
                self.result_lbl.config(fg=self.GESTURE_COLORS[G_RETRIEVE])
                self._append_log(f"{time.strftime('%H:%M:%S')}  ✔【{G_RETRIEVE}】機器人：{retrieve}",
                                 G_RETRIEVE)
                self._robot_say(S_SPEAKING, G_RETRIEVE, retrieve)
                self._render_flow()
                return

        # 4) 聆聽逾時 → 回到等待手勢（同一手勢需放下再比一次）
        if self.state == S_LISTENING and now > self.listen_deadline:
            self._append_log(f"{time.strftime('%H:%M:%S')}  ⚠ {self.action}：逾時未收到器具", "stop")
            self.blocked_action = self.action
            self._set_state(S_IDLE)

        self._render_flow()

    def _robot_say(self, state: str, action: str, text: str):
        """讓機器人說話：進入對應狀態（說話期間麥克風不收音），說完由 _on_speak_done 接續"""
        self._set_state(state, action)
        self.speaking_text = text
        self.mic_status_var.set(f"🔊 機器人：{text}")
        self.speaker.say(text, self.reply_lang)

    def _render_flow(self):
        """依目前狀態更新流程面板"""
        now = time.monotonic()
        if self.state == S_PAUSED:
            self.state_var.set(STOP_TEXT)
            self.state_lbl.config(fg=self.GESTURE_COLORS[STOP_TEXT])
            self.detail_var.set("手不在畫面中，語音暫停；手回到畫面後將重新辨識手勢")
            self.progress_val.set(0.0)
        elif self.state == S_LISTENING:
            remain = max(0.0, self.listen_deadline - now)
            self.state_var.set(f"{self.action} → 請說出器具")
            self.state_lbl.config(fg=self.GESTURE_COLORS[self.action])
            self.detail_var.set(f"語音辨識中（剩餘 {remain:.1f} 秒）")
            self.progress_val.set(remain / LISTEN_TIMEOUT_SEC * 100.0)
        elif self.state == S_ASKING:
            self.state_var.set(f"{G_GIVE} → 機器人詢問中")
            self.state_lbl.config(fg=self.GESTURE_COLORS[G_GIVE])
            self.detail_var.set(f"機器人：「{self.speaking_text}」（說完後開始收音）")
            self.progress_val.set(100.0)
        elif self.state == S_SPEAKING:
            self.state_var.set("機器人回覆中")
            self.state_lbl.config(fg="#29B6F6")
            self.detail_var.set(f"機器人：「{self.speaking_text}」")
            self.progress_val.set(100.0)
        else:  # S_IDLE
            self.state_var.set("等待手勢")
            self.state_lbl.config(fg=self.GESTURE_COLORS[G_NONE])
            if not self.voice_ready:
                self.detail_var.set("語音模型載入中，請稍候（右上角顯示麥克風待命後即可使用）")
                self.progress_val.set(0.0)
            elif self.blocked_action:
                self.detail_var.set(f"已完成「{self.blocked_action}」，請先放下手或換手勢再進行下一次")
                self.progress_val.set(0.0)
            elif self.candidate:
                self.detail_var.set(f"確認手勢中：{self.candidate} ({min(self.candidate_count, CONFIRM_FRAMES)}/{CONFIRM_FRAMES})")
                self.progress_val.set(min(100.0, self.candidate_count / CONFIRM_FRAMES * 100.0))
            else:
                self.detail_var.set("手心朝上＝給予　／　握拳放下＝準備拿走器械")
                self.progress_val.set(0.0)

    def _on_speak_done(self, text: str, ok: bool):
        """
        （主執行緒）機器人說完話：
        - 剛問完「需要什麼？」→ 開始收音
        - 回覆完畢 → 回到等待手勢（同一手勢需放下再比一次）
        """
        if not self.is_running:
            return
        self.mic_mute_until = time.monotonic() + MIC_MUTE_AFTER_SPEAK  # 避免收到自己的回音
        if self.state == S_ASKING:
            self._set_state(S_LISTENING, G_GIVE)
            self.listen_deadline = time.monotonic() + MIC_MUTE_AFTER_SPEAK + LISTEN_TIMEOUT_SEC
            self._append_log(f"{time.strftime('%H:%M:%S')}  開始語音辨識器具", "info")
        elif self.state == S_SPEAKING:
            self.blocked_action = self.action
            self._set_state(S_IDLE)
        if not ok:
            self._append_log(f"⚠ 語音播報失敗（請 pip install pyttsx3）：{text}", "stop")

    def _append_log(self, text: str, tag: str | None = None):
        """在紀錄區最上方插入一筆紀錄（最多保留 50 筆）"""
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert("1.0", text + "\n", tag or ())
        if int(self.log_text.index("end-1c").split(".")[0]) > 50:
            self.log_text.delete("51.0", tk.END)
        self.log_text.config(state=tk.DISABLED)

    # ------------------------------------------------------------------ 執行緒間溝通
    def _post(self, func, *args):
        """背景執行緒呼叫：把要在主執行緒執行的 UI 動作放進佇列"""
        self.ui_queue.put((func, args))

    def _drain_ui_queue(self):
        """主執行緒呼叫：執行佇列中所有待處理的 UI 動作"""
        while True:
            try:
                func, args = self.ui_queue.get_nowait()
            except queue.Empty:
                break
            try:
                func(*args)
            except Exception as e:
                print(f"[UI 更新例外] {e}")

    def _set_voice_ready(self, ready: bool):
        self.voice_ready = ready

    # ------------------------------------------------------------------ 影像迴圈
    def _update_video_loop(self):
        """擷取影像 → 偵測雙手 → 推進流程 → 繪製畫面"""
        if not self.is_running:
            return
        self._drain_ui_queue()

        hands = {HAND_RIGHT: None, HAND_LEFT: None}
        rgb_frame = None
        if self.cap is not None and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret and frame is not None:
                frame = cv2.flip(frame, 1)  # 水平鏡像
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                if self.hand_tracker is not None:
                    hands = self.hand_tracker.process_and_draw(rgb_frame)

        confirmed = self._update_hands(hands)
        self._tick_flow(confirmed)

        if rgb_frame is not None:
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

        self.root.after(30, self._update_video_loop)

    # ------------------------------------------------------------------ 語音辨識
    def _parse_voice_command(self, text: str, api_conf):
        """
        關鍵字對應器械：回傳 ((顯示名稱, 中文名稱, 英文名稱) 或 None, 信心度, 語言 'zh'/'en')
        - 命中的是英文關鍵字 → 使用者說英文；命中中文字 → 說中文
        - 一句話裡同時出現 2 種以上器具時視為無效：多半是 Whisper 把提示詞照抄出來（幻覺）
        """
        low = text.lower()
        matched = []
        for kws, display, sp_zh, sp_en in self.VOICE_KEYWORD_MAP:
            hit = next((k for k in kws if k in low), None)
            if hit is not None:
                matched.append(((display, sp_zh, sp_en), "en" if hit.isascii() else "zh"))
        if len(matched) == 1:
            if api_conf is not None and api_conf > 0:
                conf = max(90, min(99, int(round(api_conf * 100))))
            else:
                conf = 95
            inst, lang = matched[0]
            return inst, conf, lang
        if len(matched) > 1:
            return None, 30, None
        fallback_conf = int(round(api_conf * 100)) if (api_conf and api_conf > 0) else 45
        return None, min(65, max(30, fallback_conf)), None

    def _update_voice_ui(self, raw_text, confidence, status_msg=None):
        """從主執行緒安全更新語音資訊"""
        if not self.is_running:
            return
        if raw_text is not None:
            self.voice_raw_text_var.set(raw_text)
        if confidence is not None:
            self.voice_conf_var.set(f"{confidence}%")
            self.voice_conf_val.set(float(confidence))
        if status_msg is not None:
            self.mic_status_var.set(status_msg)

    def _on_voice_command(self, transcript: str, api_conf, epoch: int):
        """（主執行緒）只有在「聆聽中」且狀態未改變時才接受語音結果"""
        if not self.is_running or self.state != S_LISTENING or epoch != self.listen_epoch:
            return
        inst, conf, lang = self._parse_voice_command(transcript, api_conf)
        if inst is None:
            low = transcript.lower()
            n = sum(1 for kws, *_ in self.VOICE_KEYWORD_MAP if any(k in low for k in kws))
            why = "同時出現多種器具" if n > 1 else "未匹配器具"
            self._update_voice_ui(f"辨識原文：「{transcript}」→ {why}，請再說一次", conf)
            return

        display_name, sp_zh, sp_en = inst
        self.reply_lang = lang                 # 記住使用者這次說的語言，之後的詢問／回覆都用它
        sentence = ROBOT_TEXTS[lang]["give"].format(inst=sp_zh if lang == "zh" else sp_en)
        # 例：給予手術刀 / Here is the scalpel.
        self._update_voice_ui(f"辨識原文：「{transcript}」", conf)
        self.result_var.set(f"最後結果：{G_GIVE} {display_name}")
        self.result_lbl.config(fg=self.GESTURE_COLORS[G_GIVE])
        self._append_log(f"{time.strftime('%H:%M:%S')}  ✔【{G_GIVE}】機器人：{sentence}", G_GIVE)
        self._robot_say(S_SPEAKING, G_GIVE, sentence)

    def _load_whisper(self):
        """載入 faster-whisper 模型；失敗時在 GUI 顯示原因並回傳 None"""
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            self._post(self._update_voice_ui, "未安裝 faster-whisper，請執行：pip install faster-whisper",
                            0, "  語音辨識無法啟動（缺少 faster-whisper）")
            return None
        try:
            self._post(self._update_voice_ui, None, None,
                            f" 載入 Whisper「{WHISPER_MODEL}」模型中（第一次需下載）...")
            try:
                # 優先使用本機已下載的模型（完全不連網，無網路環境可直接啟動）
                model = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE,
                                     local_files_only=True)
            except Exception:
                # 本機還沒有模型 → 連網下載一次（之後就能離線使用）
                self._post(self._update_voice_ui, None, None,
                           f" 本機尚無 Whisper「{WHISPER_MODEL}」模型，正在下載（需網路，只需一次）...")
                model = WhisperModel(WHISPER_MODEL, device=WHISPER_DEVICE, compute_type=WHISPER_COMPUTE)
            print(f"[語音] faster-whisper 模型載入完成：{WHISPER_MODEL} / {WHISPER_DEVICE} / {WHISPER_COMPUTE}")
            return model
        except Exception as e:
            self._post(self._update_voice_ui, f"Whisper 模型載入失敗：{e}", 0,
                            " 語音辨識無法啟動（模型載入失敗）")
            return None

    @staticmethod
    def _transcribe_whisper(model, audio) -> tuple[str, float | None]:
        """把 speech_recognition 的 AudioData 交給 Whisper：回傳 (文字, 信心度 0~1)"""
        raw = audio.get_raw_data(convert_rate=16000, convert_width=2)  # 16 kHz、16-bit PCM
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        segments, _ = model.transcribe(
            samples,
            language=None if VOICE_LANGUAGE == "auto" else VOICE_LANGUAGE,  # None = 自動判斷語言
            beam_size=WHISPER_BEAM_SIZE,
            initial_prompt=WHISPER_PROMPT,
            vad_filter=True,                    # 濾掉靜音，減少 Whisper 憑空產生文字
            vad_parameters=WHISPER_VAD_PARAMS,
            condition_on_previous_text=False,
        )
        texts, logprobs = [], []
        for seg in segments:
            if seg.no_speech_prob > 0.6:       # 模型判斷這段其實沒有人聲
                continue
            texts.append(seg.text)
            logprobs.append(seg.avg_logprob)
        text = "".join(texts).strip()
        conf = math.exp(sum(logprobs) / len(logprobs)) if logprobs else None
        return text, conf

    def _voice_recognition_worker(self):
        """背景執行緒：只在「聆聽中」狀態收音，並以 faster-whisper 在本機辨識"""
        whisper_model = self._load_whisper()
        if whisper_model is None:
            return  # 原因已顯示在 GUI 上
        engine_name = f"Whisper-{WHISPER_MODEL}"
        recognizer = sr.Recognizer()  # 只用來從麥克風收音與偵測一句話的起訖
        recognizer.dynamic_energy_threshold = True
        recognizer.pause_threshold = 0.6

        try:
            mic = sr.Microphone()
        except Exception as e:
            self._post(self._update_voice_ui, f"麥克風初始化失敗：{e}", 0, "麥克風未連接或無權限")
            return

        try:
            with mic as source:
                self._post(self._update_voice_ui, None, None, " 正在校正環境背景音量...")
                recognizer.adjust_for_ambient_noise(source, duration=1.0)
        except Exception as e:
            self._post(self._update_voice_ui, f"請檢查系統麥克風權限：{e}", 0, " 麥克風無法存取")
            return

        self._post(self._set_voice_ready, True)
        print(f"[語音] 就緒：{engine_name}")

        idle_msg_shown = False
        while self.is_running:
            # 只有確認手勢後（聆聽中）才收音；停止動作／播報中／待機時都不收音
            if self.state != S_LISTENING or time.monotonic() < self.mic_mute_until:
                if not idle_msg_shown and self.state not in (S_ASKING, S_SPEAKING):
                    msg = "停止動作：麥克風暫停" if self.state == S_PAUSED else " 等待手勢（麥克風待命）"
                    self._post(self._update_voice_ui, None, None, msg)
                    idle_msg_shown = True
                time.sleep(0.1)
                continue
            idle_msg_shown = False

            epoch = self.listen_epoch
            try:
                with mic as source:
                    self._post(self._update_voice_ui, None, None,
                                    f"麥克風收音中（{engine_name}），請說出器具名稱...")
                    audio = recognizer.listen(source, timeout=2.0, phrase_time_limit=4.0)

                if not self.is_running:
                    break
                if epoch != self.listen_epoch:
                    continue  # 收音期間狀態改變（手離開、換手勢）→ 丟棄

                self._post(self._update_voice_ui, None, None, f" {engine_name} 語音辨識分析中...")

                transcript, api_conf = self._transcribe_whisper(whisper_model, audio)
                if not transcript:
                    raise sr.UnknownValueError()

                if epoch == self.listen_epoch:
                    self._post(self._on_voice_command, transcript, api_conf, epoch)

            except sr.WaitTimeoutError:
                continue
            except sr.UnknownValueError:
                self._post(self._update_voice_ui, "偵測到聲音但無法辨識，請再說一次", 15)
            except Exception as e:
                if self.is_running:
                    self._post(self._update_voice_ui, f"語音處理發生例外: {e}", 0, " 語音模組重試中...")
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