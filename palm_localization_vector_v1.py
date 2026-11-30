# -*- coding: utf-8 -*-
"""
掌心座標即時追蹤 GUI 版（以畫面中心為原點 (0, 0)）
=====================================================
安裝指令（請先在終端機執行）：
    pip install opencv-python "mediapipe==0.10.21" numpy pillow

介面說明（深色 Tkinter）：
  左側：攝影機畫面（手部骨架、十字座標軸、掌心點、原點→掌心向量）
  右上：座標平面（-1 ~ 1 正規化座標、格線、象限、掌心移動軌跡；高度依寬度自動決定，不留白）
  右下：左右手數值面板（大字體；像素座標、正規化座標、距離、角度、象限、移動方向、速度）
  控制：掌心算法切換、平滑程度、鏡像、軌跡開關、清除軌跡、全螢幕

自適應螢幕：
  - 啟動時依螢幕解析度自動放大視窗（Windows 為最大化），字體依螢幕高度縮放
  - 影像與座標平面會隨視窗大小即時縮放，並維持攝影機原始長寬比（不變形）
  - F11 或「全螢幕」按鈕切換全螢幕；Esc 離開全螢幕

座標定義：
  X = px - W/2   （向右為正）
  Y = H/2 - py   （向上為正）
  正規化：X / (W/2)、Y / (H/2)，畫面四角為 (±1, ±1)

容錯機制：
  - mediapipe 新版沒有 mp.solutions 時，自動改用 Tasks API 並下載模型
  - 攝影機或 mediapipe 無法使用時進入 Mock 模式：滑鼠在左側畫面移動即模擬掌心，
    按 Q / E 旋轉模擬的手掌角度
  - 關閉視窗時會停止背景執行緒並釋放攝影機

【新增】階段二：手掌姿態計算
  - 掌心中心 C：沿用原本的掌心算法（多邊形中心 / 五點平均）
  - 放置向量（v2）：掌心中心 → 虎口 的單位向量，角度 θ = atan2(vy, vx)
      虎口點 H = (1-w)·P2 + w·P5（拇指根與食指根之間，w = HUKOU_W）
      PLACE_AXIS 改成 "17to5" 可切回 v1 的 小指根 → 食指根
  - 17→5 仍保留，用來檢查手掌是否攤平、兩軸是否垂直
  - 檢查項目：
      open      （v3）虎口張開 且 掌心放置區沒有被手指蓋住
                  ・虎口閉合：拇指尖(4)到食指根(5)距離 ÷ 手掌長度 < HUKOU_GAP_RATIO
                  ・手指蓋住掌心：拇指(3,4)或指尖(8,12,16,20)落在掌心多邊形內
                  → 四指微捲仍可通過，只有真的擋住放置位置才提示
      palm_side 看到的是掌心而不是手背（2D 外積正負號 + 左右手）
      flat      |17→5| / |手腕→指根中心| 夠大（手掌沒有側立）
      ortho     主軸（手腕→指根中心）與 17→5 接近垂直（偵測合理）
      size      手掌夠大（不會太遠）
  - 角度平滑：對 (cos θ, sin θ) 做 One Euro 濾波後再算角度，避免 ±180° 跳動

【新增】階段三：穩定判定
  - 連續 STABLE_FRAMES 幀全部檢查通過，且掌心位置、角度的抖動都在容許值內 → stable
  - 目標角度 = 手掌角度 + 器械偏移角，需落在手臂可達範圍內 → reachable
  - stable 且 reachable → ready，觸發一次 on_target_locked()，回傳掌心位置與向量

【新增】回傳介面
  - App.get_target(hand=None) → 最新的 PalmTarget（可給階段四的手臂執行緒呼叫）
  - App.target_queue           → 每次 ready 時推入一筆 PalmTarget
  - PalmTarget.to_dict()       → 轉成 dict / JSON（終端機會印出 [TARGET] {...}）

座標系統一使用「畫面中心為原點、X 向右、Y 向上」，角度 0° = 向右、逆時針為正。
"""

import json
import math
import queue
import os
import sys
import threading
import time
import tkinter as tk
import urllib.request
from collections import deque
from dataclasses import asdict, dataclass, field
from tkinter import ttk

import cv2
import numpy as np

try:
    from PIL import Image, ImageTk
except ImportError:
    print("[錯誤] 缺少 Pillow，請先執行：pip install pillow")
    sys.exit(1)

# ---------------------------------------------------------------
# 參數設定
# ---------------------------------------------------------------
CAMERA_INDEX = 0
FRAME_W, FRAME_H = 1280, 720
MIN_W, MIN_H = 960, 600               # 視窗最小尺寸
MAX_HANDS = 2
TRAIL_LEN = 90                        # 軌跡保留點數
STILL_SPEED = 40                      # 低於此速度 (px/s) 視為「靜止」

# ---- 階段二：手掌姿態 ----
HUKOU_GAP_RATIO = 0.35       # 拇指尖到食指根距離 ÷ 手掌長度，低於此值 → 虎口閉合
COVER_IDS = [3, 4, 8, 12, 16, 20]   # 會蓋住掌心的點：拇指關節、拇指尖、四指尖
MIN_PALM_LEN = 40            # 手腕→指根中心 長度下限 (px)，太小代表手太遠
FLAT_RATIO = 0.40            # |17→5| / |手腕→指根中心| 下限，低於此值代表手掌側立
ORTHO_TOL = 25.0             # 兩軸夾角可偏離 90° 的度數
PLACE_AXIS = "hukou"         # 放置方向："hukou" 掌心→虎口；"17to5" 小指根→食指根
HUKOU_W = 0.5                # 虎口點 = (1-w)*P2 + w*P5；w 越大越靠近食指根

# ---- 階段三：穩定判定 ----
STABLE_FRAMES = 15           # 需連續穩定的幀數
POS_TOL_RATIO = 0.12         # 掌心位置抖動容許值 = 手掌長度 × 此比例
ANG_TOL = 8.0                # 手掌角度抖動容許值 (度)
REACH_CHECK = False          # 是否檢查手臂可達角度（階段四接手臂後再開啟）
REACH_MIN, REACH_MAX = -120.0, 120.0   # 手臂腕部可達的目標角度範圍（依 TM 手臂實際調整）

# 器械偏移角：目標角度 = 手掌角度(17→5) + 偏移角
# 0° 表示器械尖端朝 17→5 方向（朝拇指側）；需要反向擺放就設 180°
INSTRUMENT_OFFSETS = {
    "手術刀 #3": 0.0,
    "手術剪": 0.0,
    "止血鉗 Kelly": 0.0,
    "鑷子 Adson": 0.0,
    "持針器 Mayo-Hegar": 0.0,
    "縫線": 0.0,
}

PALM_AVG_IDS = [0, 5, 9, 13, 17]      # 五點平均
PALM_POLY_IDS = [0, 1, 5, 9, 13, 17]  # 掌心多邊形（依序圍成手掌輪廓）

TASK_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                  "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
TASK_MODEL_PATH = "hand_landmarker.task"

# 深色主題配色
BG = "#1e1e1e"
PANEL = "#252526"
FG = "#d4d4d4"
DIM = "#808080"
ACCENT = "#4fc3f7"
HAND_COLORS = {"Left": "#66bb6a", "Right": "#ffa726", "Mock": "#ef5350"}
HAND_NAMES = {"Left": "左手", "Right": "右手", "Mock": "模擬"}
FONT_FAMILY = "Microsoft JhengHei" if sys.platform == "win32" else "Noto Sans CJK TC"


def hex_to_bgr(h):
    h = h.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


# ---------------------------------------------------------------
# 掌心算法
# ---------------------------------------------------------------
def palm_center_avg(pts):
    """五點平均：pts 為 21 個 (x, y) 像素座標"""
    sel = np.array([pts[i] for i in PALM_AVG_IDS])
    return sel.mean(axis=0)


def palm_center_polygon(pts):
    """掌心多邊形面積中心（不受點分布偏重影響）"""
    poly = np.array([pts[i] for i in PALM_POLY_IDS], dtype=float)
    x, y = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    area = cross.sum() / 2.0
    if abs(area) < 1e-3:              # 手側對鏡頭、面積趨近 0 → 退回平均
        return poly.mean(axis=0)
    cx = ((x + x1) * cross).sum() / (6 * area)
    cy = ((y + y1) * cross).sum() / (6 * area)
    return np.array([cx, cy])


METHODS = {"掌心多邊形中心（建議）": palm_center_polygon,
           "五點平均 (0,5,9,13,17)": palm_center_avg}


# ---------------------------------------------------------------
# 角度工具
# ---------------------------------------------------------------
def wrap_deg(a):
    """角度包到 (-180, 180]"""
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def circ_mean_deg(angles):
    """圓形平均（避免 179° 與 -179° 平均成 0°）"""
    r = np.radians(angles)
    return math.degrees(math.atan2(np.sin(r).mean(), np.cos(r).mean()))


# ---------------------------------------------------------------
# 階段二：虎口 / 放置區遮擋判定（v3 取代「四指伸直 + 拇指張開」）
# ---------------------------------------------------------------
def check_hukou(pts, palm_len):
    """
    判斷器械能不能放進掌心
    回傳 (是否可放置, 原因)：原因為 "OK" / "虎口閉合" / "手指蓋住掌心"
    """
    p = np.asarray(pts, dtype=np.float32)

    # 1. 虎口是否張開：拇指尖(4) 離食指根(5) 要夠遠（除以手掌長度，不受遠近影響）
    gap = float(np.linalg.norm(p[4] - p[5])) / (palm_len + 1e-6)
    if gap < HUKOU_GAP_RATIO:
        return False, "虎口閉合"

    # 2. 放置區是否被蓋住：拇指或指尖落在掌心多邊形內
    poly = p[PALM_POLY_IDS].reshape(-1, 1, 2)
    for i in COVER_IDS:
        if cv2.pointPolygonTest(poly, (float(p[i][0]), float(p[i][1])), False) > 0:
            return False, "手指蓋住掌心"

    return True, "OK"


# ---------------------------------------------------------------
# 階段二：手掌姿態計算
# ---------------------------------------------------------------
def analyze_palm(pts, label, mirror, flip_side=False, check_side=True, center=None):
    """
    pts：21 個 (x, y) 影像像素座標（y 向下）
    center：掌心中心（影像像素座標），PLACE_AXIS="hukou" 時用來算 掌心→虎口
    回傳 dict：
        unit      放置方向單位向量（中心座標系，Y 向上）
        hukou     虎口點影像座標（PLACE_AXIS="17to5" 時為 None）
        angle     手掌角度 θ（度，0° 向右、逆時針為正）
        palm_len  手腕→指根中心 長度 (px)
        ratio     |17→5| / palm_len
        ortho_dev 兩軸夾角與 90° 的差 (度)
        checks    各項檢查結果 (bool)
    """
    p = np.asarray(pts, dtype=float)
    wrist = p[0]
    mcp_center = p[[5, 9, 13, 17]].mean(axis=0)

    main_img = mcp_center - wrist        # 主軸：手腕 → 指根中心
    vec_img = p[5] - p[17]               # 橫軸：17 → 5（檢查用）
    palm_len = float(np.linalg.norm(main_img))
    width = float(np.linalg.norm(vec_img))

    # 影像座標 (y 向下) → 中心座標系 (y 向上)
    main = np.array([main_img[0], -main_img[1]])
    vec = np.array([vec_img[0], -vec_img[1]])

    # 放置方向：掌心中心 → 虎口（拇指根 2 與食指根 5 之間）
    hukou = None
    if PLACE_AXIS == "hukou" and center is not None:
        hukou = (1.0 - HUKOU_W) * p[2] + HUKOU_W * p[5]
        dir_img = hukou - np.asarray(center, dtype=float)
    else:
        dir_img = vec_img                # v1：17 → 5
    dvec = np.array([dir_img[0], -dir_img[1]])
    dn = float(np.linalg.norm(dvec))
    unit = dvec / dn if dn > 1e-6 else np.array([1.0, 0.0])
    angle = math.degrees(math.atan2(unit[1], unit[0]))

    # 兩軸夾角
    cos_a = float(np.dot(main, vec) / (palm_len * width + 1e-6))
    ortho_dev = abs(math.degrees(math.acos(np.clip(cos_a, -1.0, 1.0))) - 90.0)
    ratio = width / (palm_len + 1e-6)

    # 虎口 / 放置區遮擋（四指微捲仍可通過）
    open_ok, open_reason = check_hukou(p, palm_len)

    # 掌心 / 手背：(5-0) × (17-0) 的 2D 外積正負號
    # 推導：未鏡像影像中，右手掌心朝鏡頭時外積 < 0；左手相反；鏡像後全部相反
    a, b = p[5] - wrist, p[17] - wrist
    cross = a[0] * b[1] - a[1] * b[0]
    expected = -1.0 if label == "Right" else 1.0
    if mirror:
        expected = -expected
    if flip_side:                         # 實測方向相反時用 GUI 勾選反轉
        expected = -expected
    palm_side = (cross * expected > 0) if check_side else True

    checks = {
        "size": palm_len >= MIN_PALM_LEN,
        "open": open_ok,
        "palm_side": bool(palm_side),
        "flat": ratio >= FLAT_RATIO,
        "ortho": ortho_dev <= ORTHO_TOL,
    }
    return dict(unit=unit, angle=angle, palm_len=palm_len, ratio=ratio,
                ortho_dev=ortho_dev, checks=checks, open_reason=open_reason,
                hukou=None if hukou is None else (float(hukou[0]), float(hukou[1])))


def mock_palm(angle_deg):
    """Mock 模式：用鍵盤設定的角度產生一筆全部通過的結果"""
    r = math.radians(angle_deg)
    checks = {k: True for k in ("size", "open", "palm_side", "flat", "ortho")}
    return dict(unit=np.array([math.cos(r), math.sin(r)]), angle=angle_deg,
                palm_len=120.0, ratio=0.8, ortho_dev=0.0, checks=checks,
                open_reason="OK", hukou=None)


# ---------------------------------------------------------------
# 階段三：穩定判定
# ---------------------------------------------------------------
class PalmStabilizer:
    """保留最近 STABLE_FRAMES 幀的 (x, y, θ)，抖動過大就重新累計"""

    def __init__(self):
        self.hist = deque(maxlen=STABLE_FRAMES)

    def update(self, center, angle, palm_len, valid):
        """回傳 (progress 0~1, stable)"""
        if not valid:
            self.hist.clear()
            return 0.0, False
        self.hist.append((float(center[0]), float(center[1]), float(angle)))
        arr = np.array(self.hist)
        pos_dev = np.linalg.norm(arr[:, :2] - arr[:, :2].mean(axis=0), axis=1).max()
        mean_ang = circ_mean_deg(arr[:, 2])
        ang_dev = max(abs(wrap_deg(a - mean_ang)) for a in arr[:, 2])
        if pos_dev > max(POS_TOL_RATIO * palm_len, 3.0) or ang_dev > ANG_TOL:
            last = self.hist[-1]          # 動太多 → 從最新一幀重新累計
            self.hist.clear()
            self.hist.append(last)
        n = len(self.hist)
        return n / STABLE_FRAMES, n == STABLE_FRAMES


# ---------------------------------------------------------------
# 回傳資料格式
# ---------------------------------------------------------------
@dataclass
class PalmTarget:
    hand: str                 # Left / Right / Mock
    center: tuple             # 掌心位置（中心座標系 px，原點為畫面中心，Y 向上）
    center_norm: tuple        # 正規化掌心位置 (-1 ~ 1)
    center_img: tuple         # 原始影像像素座標 (px, py)，給 Homography 用
    vector: tuple             # 放置方向單位向量（v2 預設：掌心→虎口；中心座標系）
    palm_angle: float         # 手掌角度 (度)
    target_angle: float       # 目標放置角度 = 手掌角度 + 器械偏移角
    target_vector: tuple      # 目標放置方向單位向量
    instrument: str
    checks: dict = field(default_factory=dict)
    open_reason: str = "OK"   # 虎口判定原因：OK / 虎口閉合 / 手指蓋住掌心
    stable: bool = False
    reachable: bool = False
    ready: bool = False       # stable 且 reachable，可交給手臂
    progress: float = 0.0
    timestamp: float = 0.0

    def to_dict(self):
        return asdict(self)

    def to_json(self):
        return json.dumps(self.to_dict(), ensure_ascii=False)


def state_text(t):
    """中文狀態說明（數值面板用）"""
    c = t.checks
    if not c.get("size", True):
        return "手太遠"
    if not c.get("open", True):
        return "請張開虎口" if t.open_reason == "虎口閉合" else "手指蓋住掌心"
    if not c.get("palm_side", True):
        return "看到手背"
    if not c.get("flat", True):
        return "手掌側立"
    if not c.get("ortho", True):
        return "偵測不穩"
    if not t.stable:
        return f"穩定中 {int(t.progress * 100)}%"
    if not t.reachable:
        return "超出範圍,請轉手掌"
    return "可放置 ✔"


def state_code(t):
    """英文短碼（OpenCV 畫面用，putText 不支援中文）"""
    c = t.checks
    open_code = "HUKOU CLOSED" if t.open_reason == "虎口閉合" else "PALM COVERED"
    for k, s in (("size", "TOO FAR"), ("open", open_code), ("palm_side", "BACK SIDE"),
                 ("flat", "NOT FLAT"), ("ortho", "UNSTABLE")):
        if not c.get(k, True):
            return s
    if not t.stable:
        return f"HOLD {int(t.progress * 100)}%"
    if not t.reachable:
        return "OUT OF RANGE"
    return "READY"


# ---------------------------------------------------------------
# One Euro Filter：靜止時平滑、快速移動時低延遲
# ---------------------------------------------------------------
class OneEuro:
    def __init__(self, min_cutoff=1.0, beta=0.01, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.x_prev is None:
            self.x_prev, self.t_prev = x, t
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


class PointFilter:
    """對 x、y 各自套 One Euro"""
    def __init__(self, min_cutoff):
        self.fx, self.fy = OneEuro(min_cutoff), OneEuro(min_cutoff)

    def set_cutoff(self, c):
        self.fx.min_cutoff = self.fy.min_cutoff = c

    def __call__(self, p, t):
        return np.array([self.fx(p[0], t), self.fy(p[1], t)])


# ---------------------------------------------------------------
# 手部偵測器（solutions / Tasks API 自動切換）
# ---------------------------------------------------------------
class HandDetector:
    def __init__(self):
        import mediapipe as mp
        self.mp = mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self.hands = mp.solutions.hands.Hands(
                static_image_mode=False, max_num_hands=MAX_HANDS, model_complexity=1,
                min_detection_confidence=0.6, min_tracking_confidence=0.5)
            self.mode = "solutions"
            return
        if not os.path.exists(TASK_MODEL_PATH):
            print("下載 hand_landmarker.task 模型中 ...")
            urllib.request.urlretrieve(TASK_MODEL_URL, TASK_MODEL_PATH)
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=TASK_MODEL_PATH),
            running_mode=vision.RunningMode.VIDEO, num_hands=MAX_HANDS,
            min_hand_detection_confidence=0.6, min_tracking_confidence=0.5)
        self.landmarker = vision.HandLandmarker.create_from_options(opts)
        self.t0 = time.time()
        self.last_ts = -1
        self.mode = "tasks"

    def detect(self, frame_bgr):
        """回傳 list of (左右手標籤, 21 個 (x, y) 正規化座標)"""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        out = []
        if self.mode == "solutions":
            res = self.hands.process(rgb)
            if res.multi_hand_landmarks:
                for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                    out.append((hd.classification[0].label,
                                [(p.x, p.y) for p in lm.landmark]))
        else:
            ts = int((time.time() - self.t0) * 1000)
            ts = max(ts, self.last_ts + 1)   # Tasks API 要求時間戳嚴格遞增
            self.last_ts = ts
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
            res = self.landmarker.detect_for_video(img, ts)
            for lm, hd in zip(res.hand_landmarks, res.handedness):
                out.append((hd[0].category_name, [(p.x, p.y) for p in lm]))
        return out

    def close(self):
        try:
            (self.hands if self.mode == "solutions" else self.landmarker).close()
        except Exception:
            pass


# 手部骨架連線（21 點）
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
              (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


# ---------------------------------------------------------------
# 背景執行緒：讀攝影機 + 手部偵測（避免卡住 GUI）
# ---------------------------------------------------------------
class CaptureWorker(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.running = True
        self.mirror = True
        self.status = "starting"     # starting / ok / fail
        self.error = ""
        self.mode = ""
        self.lock = threading.Lock()
        self.latest = None           # (frame, hands, timestamp)
        self.cap = None
        self.detector = None

    def run(self):
        try:
            backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
            self.cap = cv2.VideoCapture(CAMERA_INDEX, backend)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
            if not (self.cap.isOpened() and self.cap.read()[0]):
                raise RuntimeError("無法開啟攝影機")
            self.detector = HandDetector()
            self.mode = self.detector.mode
            self.status = "ok"
        except Exception as e:
            self.error = str(e)
            self.status = "fail"
            self._release()
            return

        fail_count = 0
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                fail_count += 1
                if fail_count > 60:
                    self.error = "攝影機連續讀取失敗"
                    self.status = "fail"
                    break
                time.sleep(0.02)
                continue
            fail_count = 0
            if self.mirror:
                frame = cv2.flip(frame, 1)
            hands = self.detector.detect(frame)
            if self.mirror:
                # 實測：影像鏡像後 MediaPipe 判斷的左右手會相反，因此鏡像時對調標籤
                swap = {"Left": "Right", "Right": "Left"}
                hands = [(swap.get(l, l), pts) for l, pts in hands]
            with self.lock:
                self.latest = (frame, hands, time.time())
        self._release()

    def get(self):
        with self.lock:
            d, self.latest = self.latest, None
        return d

    def stop(self):
        self.running = False

    def _release(self):
        if self.detector is not None:
            self.detector.close()
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()


# ---------------------------------------------------------------
# 工具函式
# ---------------------------------------------------------------
def to_center(px, py, w, h):
    cx, cy = w / 2.0, h / 2.0
    x, y = px - cx, cy - py
    return x, y, x / cx, y / cy


def quadrant(x, y, eps=1.0):
    if abs(x) < eps and abs(y) < eps:
        return "原點"
    if abs(x) < eps:
        return "Y 軸上"
    if abs(y) < eps:
        return "X 軸上"
    if x > 0 and y > 0:
        return "第一象限（右上）"
    if x < 0 < y:
        return "第二象限（左上）"
    if x < 0 and y < 0:
        return "第三象限（左下）"
    return "第四象限（右下）"


def direction_text(vx, vy, speed):
    if speed < STILL_SPEED:
        return "靜止"
    names = ["→ 右", "↗ 右上", "↑ 上", "↖ 左上", "← 左", "↙ 左下", "↓ 下", "↘ 右下"]
    ang = math.degrees(math.atan2(vy, vx)) % 360
    return names[int((ang + 22.5) // 45) % 8]


# ---------------------------------------------------------------
# GUI 主程式
# ---------------------------------------------------------------
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("掌心座標追蹤（畫面中心為原點）")
        self.configure(bg=BG)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.worker = CaptureWorker()
        self.worker.start()
        self.mock = False
        self.mouse = None
        self.filters = {}                 # 每隻手的 One Euro 濾波器
        self.prev = {}                    # 每隻手上一幀 (x, y, t)，用來算速度
        self.trails = {k: deque(maxlen=TRAIL_LEN) for k in HAND_COLORS}
        self.fps, self.t_last = 0.0, time.time()
        self.photo = None

        # ---- 階段二、三 ----
        self.ang_filters = {}             # 每隻手的角度濾波器（濾 cos/sin）
        self.stabilizers = {}             # 每隻手的穩定判定
        self.ready_prev = {}              # 上一幀是否 ready（只在轉為 ready 時觸發一次）
        self.targets_lock = threading.Lock()
        self.latest_targets = {}          # hand → PalmTarget
        self.target_queue = queue.Queue() # 每次 ready 推入一筆，給階段四使用
        self.mock_angle = 0.0
        self.bind("<KeyPress-q>", lambda e: self._rotate_mock(5))
        self.bind("<KeyPress-e>", lambda e: self._rotate_mock(-5))

        # ---- 依螢幕大小設定視窗與字體縮放 ----
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.ui_scale = max(0.8, min(1.6, sh / 1080))      # 以 1080p 為基準
        self.video_area = (800, 450)      # 左側影像可用區域（隨視窗更新）
        self.disp_scale = 1.0             # 顯示影像 / 原始影像 的縮放比
        self.plane_rect = (0, 0, 480, 270)  # 座標平面繪圖區 (x0, y0, w, h)
        self.frame_aspect = FRAME_W / FRAME_H
        self.fullscreen = False

        self.minsize(MIN_W, MIN_H)
        self.geometry(f"{int(sw * 0.85)}x{int(sh * 0.85)}+{int(sw * 0.075)}+{int(sh * 0.05)}")
        if sys.platform == "win32":
            try:
                self.state("zoomed")      # Windows：啟動即最大化
            except tk.TclError:
                pass
        self.bind("<F11>", lambda e: self.toggle_fullscreen())
        self.bind("<Escape>", lambda e: self.set_fullscreen(False))

        self._build_style()
        self._build_ui()
        self.after(15, self.loop)

    def fs(self, size):
        """依螢幕縮放字體大小"""
        return max(8, int(round(size * self.ui_scale)))

    def set_fullscreen(self, on):
        self.fullscreen = on
        self.attributes("-fullscreen", on)

    def toggle_fullscreen(self):
        self.set_fullscreen(not self.fullscreen)

    # ---------------- 介面建立 ----------------
    def _build_style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=FG, font=(FONT_FAMILY, self.fs(10)))
        s.configure("TFrame", background=BG)
        s.configure("Panel.TFrame", background=PANEL)
        s.configure("TLabel", background=BG, foreground=FG)
        s.configure("Panel.TLabel", background=PANEL, foreground=FG)
        s.configure("Title.TLabel", background=PANEL, foreground=ACCENT,
                    font=(FONT_FAMILY, self.fs(12), "bold"))
        s.configure("TCheckbutton", background=BG, foreground=FG)
        s.map("TCheckbutton", background=[("active", BG)])
        s.configure("TButton", background="#3c3c3c", foreground=FG, borderwidth=0)
        s.map("TButton", background=[("active", "#505050")])
        s.configure("TCombobox", fieldbackground="#3c3c3c", background="#3c3c3c",
                    foreground=FG, arrowcolor=FG)
        s.configure("Horizontal.TScale", background=BG, troughcolor="#3c3c3c")
        self.option_add("*TCombobox*Listbox.background", "#3c3c3c")
        self.option_add("*TCombobox*Listbox.foreground", FG)

    def _build_ui(self):
        # 狀態列（先 pack 在最底，避免被主區塊擠掉）
        self.status = tk.StringVar(value="啟動攝影機中 ...")
        tk.Label(self, textvariable=self.status, bg="#007acc", fg="white", anchor="w",
                 font=(FONT_FAMILY, self.fs(9)), padx=8).pack(fill="x", side="bottom")

        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)
        root.columnconfigure(0, weight=3)     # 影像區占較大比例
        root.columnconfigure(1, weight=2)     # 右側面板
        root.rowconfigure(0, weight=0)        # 座標平面：高度依寬度自動決定，不額外撐高
        root.rowconfigure(1, weight=1)        # 數值面板：分到剩餘空間

        # 左：影像（影像框可伸縮，影像本身置中、維持長寬比）
        left = ttk.Frame(root)
        left.grid(row=0, column=0, rowspan=2, sticky="nsew")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        self.video_box = tk.Frame(left, bg="black")
        self.video_box.grid(row=0, column=0, sticky="nsew")
        self.video_box.bind("<Configure>", self.on_video_resize)
        self.video = tk.Label(self.video_box, bg="black", bd=0)
        self.video.place(relx=0.5, rely=0.5, anchor="center")   # place 不會反過來撐大框
        self.video.bind("<Motion>", lambda e: setattr(self, "mouse", (e.x, e.y)))
        self.video.bind("<Leave>", lambda e: setattr(self, "mouse", None))

        # 控制列
        ctrl = ttk.Frame(left, padding=(0, 8))
        ctrl.grid(row=1, column=0, sticky="ew")
        ttk.Label(ctrl, text="掌心算法").pack(side="left")
        self.method = tk.StringVar(value=list(METHODS)[0])
        ttk.Combobox(ctrl, textvariable=self.method, values=list(METHODS),
                     state="readonly", width=22).pack(side="left", padx=(4, 14))
        ttk.Label(ctrl, text="平滑程度").pack(side="left")
        self.smooth = tk.DoubleVar(value=0.6)   # 越大越平滑
        ttk.Scale(ctrl, from_=0.0, to=1.0, variable=self.smooth,
                  length=110).pack(side="left", padx=(4, 14))
        self.mirror = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="鏡像", variable=self.mirror).pack(side="left")
        self.show_trail = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="軌跡", variable=self.show_trail).pack(side="left", padx=6)
        ttk.Button(ctrl, text="清除軌跡", command=self.clear_trails).pack(side="left", padx=6)
        ttk.Button(ctrl, text="全螢幕 (F11)", command=self.toggle_fullscreen).pack(side="left", padx=6)

        # 第二列控制：器械、掌心/手背判斷
        ctrl2 = ttk.Frame(left, padding=(0, 0, 0, 8))
        ctrl2.grid(row=2, column=0, sticky="ew")
        ttk.Label(ctrl2, text="器械").pack(side="left")
        self.instrument = tk.StringVar(value=list(INSTRUMENT_OFFSETS)[0])
        ttk.Combobox(ctrl2, textvariable=self.instrument, values=list(INSTRUMENT_OFFSETS),
                     state="readonly", width=18).pack(side="left", padx=(4, 14))
        self.check_side = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl2, text="檢查掌心朝向", variable=self.check_side).pack(side="left")
        self.flip_side = tk.BooleanVar(value=False)
        ttk.Checkbutton(ctrl2, text="掌心/手背反轉", variable=self.flip_side).pack(side="left", padx=6)
        reach_txt = (f"可達範圍 {REACH_MIN:+.0f}° ~ {REACH_MAX:+.0f}°" if REACH_CHECK
                     else "可達範圍檢查：關閉")
        ttk.Label(ctrl2, text=reach_txt, foreground=DIM).pack(side="left", padx=10)

        # 右上：座標平面
        right = ttk.Frame(root, style="Panel.TFrame", padding=10)
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        ttk.Label(right, text="座標平面（正規化 -1 ~ 1）", style="Title.TLabel").pack(anchor="w")
        self.plane = tk.Canvas(right, width=480, height=270, bg=PANEL, highlightthickness=0)
        self.plane.pack(fill="x", pady=(6, 0))          # 只橫向填滿，高度另外計算
        self.plane.bind("<Configure>", self.on_plane_resize)

        # 右下：數值面板
        info = ttk.Frame(root, style="Panel.TFrame", padding=(14, 12))
        info.grid(row=1, column=1, sticky="nsew", padx=(10, 0), pady=(10, 0))
        info.columnconfigure(0, weight=1)
        info.columnconfigure(1, weight=1)
        self.info_vars = {}
        fields = ["掌心座標", "正規化座標", "放置向量", "手掌角度", "目標角度", "速度", "狀態"]
        for col, hand in enumerate(["Left", "Right"]):
            box = ttk.Frame(info, style="Panel.TFrame")
            box.grid(row=0, column=col, sticky="nw", padx=(0, 12))
            tk.Label(box, text=HAND_NAMES[hand], bg=PANEL, fg=HAND_COLORS[hand],
                     font=(FONT_FAMILY, self.fs(18), "bold")).grid(row=0, column=0, sticky="w", pady=(0, 6))
            vs = {}
            for r, f in enumerate(fields, start=1):
                tk.Label(box, text=f + "：", bg=PANEL, fg=DIM,
                         font=(FONT_FAMILY, self.fs(14))).grid(row=r, column=0, sticky="w", pady=2)
                v = tk.StringVar(value="—")
                tk.Label(box, textvariable=v, bg=PANEL, fg=FG, width=17, anchor="w",
                         font=("Consolas", self.fs(16), "bold")).grid(row=r, column=1, sticky="w", pady=2)
                vs[f] = v
            self.info_vars[hand] = vs

        self.show_frame(np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8))  # 先放黑畫面

    # ---------------- 視窗縮放 ----------------
    def on_video_resize(self, e):
        """影像框大小改變時記錄可用區域，下一幀依此縮放"""
        self.video_area = (max(e.width, 1), max(e.height, 1))

    def on_plane_resize(self, e=None):
        """座標平面依畫布大小重新計算繪圖區（維持攝影機長寬比、置中）"""
        cw = max(self.plane.winfo_width(), 1)
        # 畫布高度 = 寬度 ÷ 攝影機長寬比，剛好放得下座標平面，上下不留白
        ch = max(int(cw / self.frame_aspect), 1)
        if abs(self.plane.winfo_height() - ch) > 2:
            self.plane.configure(height=ch)
        w = min(cw, ch * self.frame_aspect)
        h = w / self.frame_aspect
        self.plane_rect = ((cw - w) / 2, (ch - h) / 2, w, h)
        self.draw_plane_grid()

    # ---------------- 座標平面 ----------------
    def n2plane(self, nx, ny):
        x0, y0, w, h = self.plane_rect
        return x0 + (nx + 1) / 2 * w, y0 + (1 - ny) / 2 * h

    def draw_plane_grid(self):
        c = self.plane
        c.delete("grid")
        x0, y0, w, h = self.plane_rect
        c.create_rectangle(x0, y0, x0 + w, y0 + h, fill="#111111", outline="", tags="grid")
        for v in np.arange(-1, 1.01, 0.05):
            x, _ = self.n2plane(v, 0)
            _, y = self.n2plane(0, v)
            col = "#555555" if abs(v) < 1e-6 else "#262626"
            c.create_line(x, y0, x, y0 + h, fill=col, tags="grid")
            c.create_line(x0, y, x0 + w, y, fill=col, tags="grid")
        for txt, (nx, ny) in {"I": (0.9, 0.85), "II": (-0.9, 0.85),
                              "III": (-0.9, -0.85), "IV": (0.9, -0.85)}.items():
            c.create_text(*self.n2plane(nx, ny), text=txt, fill="#444444",
                          font=("Consolas", self.fs(12), "bold"), tags="grid")
        cx, cy = self.n2plane(0, 0)
        c.create_text(x0 + w - 14, cy - 10, text="+X", fill=DIM, tags="grid")
        c.create_text(cx + 14, y0 + 10, text="+Y", fill=DIM, tags="grid")
        c.create_text(cx + 18, cy + 10, text="(0,0)", fill=DIM,
                      font=("Consolas", self.fs(8)), tags="grid")
        c.tag_lower("grid")

    def clear_trails(self):
        for t in self.trails.values():
            t.clear()

    def draw_plane(self, results):
        c = self.plane
        c.delete("dyn")
        for hand, trail in self.trails.items():
            color = HAND_COLORS[hand]
            if self.show_trail.get() and len(trail) > 1:
                pts = [p for xy in trail for p in self.n2plane(*xy)]
                c.create_line(*pts, fill=color, width=2, smooth=True, tags="dyn")
        for hand, r in results.items():
            x, y = self.n2plane(r["nx"], r["ny"])
            color = HAND_COLORS[hand]
            c.create_line(*self.n2plane(0, 0), x, y, fill=color, dash=(3, 3), tags="dyn")
            c.create_oval(x - 7, y - 7, x + 7, y + 7, outline=color, width=2, tags="dyn")
            c.create_oval(x - 2, y - 2, x + 2, y + 2, fill=color, outline="", tags="dyn")
            # 目標放置方向箭頭（中心座標系 Y 向上 → 畫布 Y 向下）
            tv = r["target"].target_vector
            L = 34
            c.create_line(x, y, x + tv[0] * L, y - tv[1] * L, fill=color, width=3,
                          arrow="last", arrowshape=(10, 12, 4), tags="dyn")

    # ---------------- 主迴圈 ----------------
    def loop(self):
        if not self.running_ok():
            return
        self.worker.mirror = self.mirror.get()

        if self.mock:
            frame = np.full((FRAME_H, FRAME_W, 3), 30, dtype=np.uint8)
            cv2.putText(frame, "MOCK MODE: move mouse here", (20, FRAME_H - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (80, 80, 239), 2)
            hands_px = {}
            if self.mouse is not None:
                k = 1.0 / self.disp_scale    # 顯示座標 → 原始影像座標
                hands_px["Mock"] = (np.array([self.mouse[0] * k, self.mouse[1] * k]), None)
            self.process(frame, hands_px, time.time())
        else:
            data = self.worker.get()
            if data is not None:
                frame, hands, t = data
                h, w = frame.shape[:2]
                func = METHODS[self.method.get()]
                hands_px = {}
                for label, lms in hands:
                    pts = [(x * w, y * h) for x, y in lms]
                    hands_px[label] = (func(pts), pts)
                self.process(frame, hands_px, t)

        self.after(15, self.loop)

    def running_ok(self):
        """檢查背景執行緒狀態，失敗時切換為 Mock 模式"""
        st = self.worker.status
        if st == "fail" and not self.mock:
            self.mock = True
            print(f"[警告] {self.worker.error} → 進入 Mock 模式")
            self.status.set(f"⚠ {self.worker.error}｜Mock 模式：在左側畫面移動滑鼠模擬掌心")
        elif st == "starting":
            self.status.set("啟動攝影機與手部偵測模型中 ...")
        return True

    def process(self, frame, hands_px, t):
        h, w = frame.shape[:2]
        # 平滑程度 0~1 → One Euro min_cutoff 5.0 ~ 0.3（cutoff 越低越平滑）
        cutoff = 5.0 - 4.7 * self.smooth.get()

        # 消失的手：重置濾波器、速度、穩定判定
        for k in list(self.filters):
            if k not in hands_px:
                self.filters.pop(k)
                self.prev.pop(k, None)
                self.ang_filters.pop(k, None)
                self.stabilizers.pop(k, None)
                self.ready_prev.pop(k, None)

        self.draw_axes(frame)
        results = {}
        targets = {}
        inst = self.instrument.get()
        offset = INSTRUMENT_OFFSETS.get(inst, 0.0)
        for label, (center, pts) in hands_px.items():
            if label not in self.filters:
                self.filters[label] = PointFilter(cutoff)
            f = self.filters[label]
            f.set_cutoff(cutoff)
            px, py = f(center, t)

            x, y, nx, ny = to_center(px, py, w, h)
            # 速度與方向（中心座標系，Y 向上）
            vx = vy = speed = 0.0
            if label in self.prev:
                x0, y0, t0 = self.prev[label]
                dt = max(t - t0, 1e-3)
                vx, vy = (x - x0) / dt, (y - y0) / dt
                speed = math.hypot(vx, vy)
            self.prev[label] = (x, y, t)

            # ---------- 階段二：手掌姿態 ----------
            if pts is not None:
                # 傳入「未濾波」的掌心中心，與虎口點同一幀、同座標系
                pa = analyze_palm(pts, label, self.worker.mirror,
                                  self.flip_side.get(), self.check_side.get(),
                                  center=center)
            else:
                pa = mock_palm(self.mock_angle)
            af = self.ang_filters.setdefault(label, PointFilter(cutoff))
            af.set_cutoff(cutoff)
            u = af(pa["unit"], t)                       # 濾 (cos, sin)
            n = np.linalg.norm(u)
            u = u / n if n > 1e-6 else pa["unit"]
            palm_angle = math.degrees(math.atan2(u[1], u[0]))
            target_angle = wrap_deg(palm_angle + offset)
            tr = math.radians(target_angle)
            valid = all(pa["checks"].values())

            # ---------- 階段三：穩定判定 ----------
            st = self.stabilizers.setdefault(label, PalmStabilizer())
            progress, stable = st.update((x, y), palm_angle, pa["palm_len"], valid)
            reachable = (REACH_MIN <= target_angle <= REACH_MAX) if REACH_CHECK else True
            ready = stable and reachable

            tgt = PalmTarget(
                hand=label,
                center=(round(float(x), 1), round(float(y), 1)),
                center_norm=(round(float(nx), 4), round(float(ny), 4)),
                center_img=(round(float(px), 1), round(float(py), 1)),
                vector=(round(float(u[0]), 4), round(float(u[1]), 4)),
                palm_angle=round(palm_angle, 2),
                target_angle=round(target_angle, 2),
                target_vector=(round(math.cos(tr), 4), round(math.sin(tr), 4)),
                instrument=inst,
                checks={k: bool(v) for k, v in pa["checks"].items()},
                open_reason=pa.get("open_reason", "OK"),
                stable=stable, reachable=reachable, ready=ready,
                progress=round(progress, 2), timestamp=t)
            targets[label] = tgt
            if ready and not self.ready_prev.get(label, False):
                self.on_target_locked(tgt)              # 轉為 ready 時只觸發一次
            self.ready_prev[label] = ready

            results[label] = dict(x=x, y=y, nx=nx, ny=ny, speed=speed, target=tgt)
            self.trails[label].append((nx, ny))
            self.draw_hand(frame, pts, px, py, label, x, y)
            self.draw_palm_vector(frame, px, py, pts, pa, tgt)

        with self.targets_lock:
            self.latest_targets = targets
        self.update_info(results)
        self.draw_plane(results)
        self.show_frame(frame)

        now = time.time()
        self.fps = 0.9 * self.fps + 0.1 / max(now - self.t_last, 1e-6)
        self.t_last = now
        if not self.mock:
            n = len(results)
            self.status.set(f"偵測模式：{self.worker.mode}｜FPS {self.fps:4.1f}｜"
                            f"偵測到 {n} 隻手｜{self.method.get()}")

    # ---------------- 影像繪製 ----------------
    def draw_axes(self, frame):
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        cv2.line(frame, (0, cy), (w, cy), (110, 110, 110), 1)
        cv2.line(frame, (cx, 0), (cx, h), (110, 110, 110), 1)
        cv2.circle(frame, (cx, cy), 5, (255, 255, 255), -1)
        cv2.putText(frame, "(0,0)", (cx + 8, cy - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)

    def draw_hand(self, frame, pts, px, py, label, x, y):
        color = hex_to_bgr(HAND_COLORS.get(label, "#ffffff"))
        h, w = frame.shape[:2]
        if pts is not None:
            for a, b in HAND_EDGES:
                cv2.line(frame, tuple(map(int, pts[a])), tuple(map(int, pts[b])),
                         (200, 200, 200), 2)
            for i, p in enumerate(pts):
                r = 6 if i in PALM_POLY_IDS else 4
                cv2.circle(frame, tuple(map(int, p)), r,
                           (0, 200, 255) if i in PALM_POLY_IDS else (180, 180, 180), -1)
        c = (int(px), int(py))
        cv2.line(frame, (w // 2, h // 2), c, color, 2)
        cv2.circle(frame, c, 14, color, 3)
        cv2.circle(frame, c, 4, color, -1)
        cv2.putText(frame, f"({x:+.0f}, {y:+.0f})", (c[0] + 18, c[1] - 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    def draw_palm_vector(self, frame, px, py, pts, pa, tgt):
        """畫虎口點、放置方向箭頭、穩定進度環與狀態（v3 起不再畫 17→5 連線）"""
        # 顏色：灰=檢查未過、黃=穩定中、橘=超出可達範圍、綠=可放置（BGR）
        if not all(tgt.checks.values()):
            color = (150, 150, 150)
        elif not tgt.stable:
            color = (0, 220, 255)
        elif not tgt.reachable:
            color = (0, 120, 255)
        else:
            color = (0, 230, 0)
        c = (int(px), int(py))
        L = int(max(pa["palm_len"] * 0.9, 60))

        if pa.get("hukou") is not None:   # 虎口點（紫色）
            h = tuple(map(int, pa["hukou"]))
            cv2.circle(frame, h, 8, (255, 0, 255), -1)
            cv2.putText(frame, "HUKOU", (h[0] + 10, h[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

        # 目標放置方向箭頭（粗、狀態色）
        tv = tgt.target_vector
        cv2.arrowedLine(frame, c, (int(px + tv[0] * L * 1.2), int(py - tv[1] * L * 1.2)),
                        color, 4, tipLength=0.25)

        # 穩定進度環
        cv2.ellipse(frame, c, (26, 26), -90, 0, int(360 * tgt.progress), color, 4)
        cv2.putText(frame, f"{state_code(tgt)}  {tgt.target_angle:+.0f} deg",
                    (c[0] + 18, c[1] + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

    def show_frame(self, frame):
        fh, fw = frame.shape[:2]
        if abs(fw / fh - self.frame_aspect) > 1e-3:   # 攝影機實際比例與預設不同時同步更新
            self.frame_aspect = fw / fh
            self.on_plane_resize()
        aw, ah = self.video_area
        self.disp_scale = max(min(aw / fw, ah / fh), 0.05)
        dw, dh = max(int(fw * self.disp_scale), 1), max(int(fh * self.disp_scale), 1)
        interp = cv2.INTER_AREA if self.disp_scale < 1 else cv2.INTER_LINEAR
        disp = cv2.resize(frame, (dw, dh), interpolation=interp)
        img = Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))
        self.photo = ImageTk.PhotoImage(img)   # 需保留參照，否則會被回收
        self.video.configure(image=self.photo)

    def update_info(self, results):
        for hand in ("Left", "Right"):
            vs = self.info_vars[hand]
            r = results.get(hand) or (results.get("Mock") if hand == "Right" else None)
            if r is None:
                for v in vs.values():
                    v.set("—")
                continue
            t = r["target"]
            vs["掌心座標"].set(f"({r['x']:+.0f}, {r['y']:+.0f}) px")
            vs["正規化座標"].set(f"({r['nx']:+.3f}, {r['ny']:+.3f})")
            vs["放置向量"].set(f"({t.vector[0]:+.3f}, {t.vector[1]:+.3f})")
            vs["手掌角度"].set(f"{t.palm_angle:+.1f}°")
            vs["目標角度"].set(f"{t.target_angle:+.1f}°")
            vs["速度"].set(f"{r['speed']:.0f} px/s")
            vs["狀態"].set(state_text(t))

    # ---------------- 回傳介面 ----------------
    def get_target(self, hand=None, ready_only=True):
        """
        取得最新的掌心位置與向量（執行緒安全，可由階段四的手臂執行緒呼叫）
        hand：'Left' / 'Right' / None（None 時回傳第一隻符合條件的手）
        ready_only：True 時只回傳 ready（穩定且可達）的目標
        回傳 PalmTarget 或 None
        """
        with self.targets_lock:
            items = dict(self.latest_targets)
        if hand is not None:
            items = {hand: items[hand]} if hand in items else {}
        for tgt in items.values():
            if tgt.ready or not ready_only:
                return tgt
        return None

    def on_target_locked(self, tgt):
        """手掌轉為 ready 時呼叫一次：推入佇列並印出 JSON（階段四在這裡接手臂）"""
        self.target_queue.put(tgt)
        print("[TARGET]", tgt.to_json())
        # TODO 階段四：Homography 轉手臂座標後送 TM 手臂，例如
        #   X, Y = homography(tgt.center_img); Rz = tgt.target_angle
        #   arm.move_to(X, Y, Z_FIXED, Rz)

    def _rotate_mock(self, d):
        if self.mock:
            self.mock_angle = wrap_deg(self.mock_angle + d)

    # ---------------- 關閉 ----------------
    def on_close(self):
        self.worker.stop()
        self.worker.join(timeout=2.0)   # 等背景執行緒結束並釋放攝影機
        self.destroy()
        print("已停止執行緒、釋放攝影機並關閉視窗")


if __name__ == "__main__":
    App().mainloop()