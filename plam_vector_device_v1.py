# -*- coding: utf-8 -*-
"""
掌心姿態 + 手術器械關鍵點 整合測試 GUI
=====================================================
本程式 = 「掌心座標即時追蹤（階段二、三）」 + 「best_s.pt 器械關鍵點辨識」

安裝指令（請先在終端機執行，已啟用 .venv）：
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    pip install "ultralytics>=8.4" opencv-python "mediapipe==0.10.21" numpy pillow

執行：
    python palm_instrument_gui.py
    best_s.pt 放在同一個資料夾會自動載入；沒有的話可按「選擇權重」，或先用器械 Mock 測試

-----------------------------------------------------
整體流程（三條執行緒）
-----------------------------------------------------
  [影像執行緒 CaptureWorker]  讀攝影機 / 影片 → 鏡像 → MediaPipe 手部 21 點
  [器械執行緒 InstrumentWorker] 取最新一幀 → YOLO26s-pose → 器械框 + 10 個關鍵點
        ※ YOLO 在 CPU 上較慢，獨立執行緒才不會拖慢掌心追蹤
  [主執行緒 GUI]  每幀做：
        1. 掌心中心 C（多邊形中心 / 五點平均）＋ One Euro 平滑
        2. 階段二 手掌姿態：放置向量（掌心→虎口）、檢查 open / palm_side / flat / ortho / size
        3. 器械解讀：器械中心、器械方向（PCA 主軸，或指定尖端關鍵點）
        4. 配對：每隻手配對一個器械（自動=離掌心最近，或指定類別）
        5. 目標角度 = 手掌角度 + 該器械偏移角；器械需旋轉 = 目標角度 - 器械目前角度
        6. 階段三 穩定判定：連續 STABLE_FRAMES 幀穩定 → stable；可達 → ready → on_target_locked()

-----------------------------------------------------
座標系（全部統一）
-----------------------------------------------------
  原點 = 畫面中心，X 向右為正，Y 向上為正
  X = px - W/2、Y = H/2 - py；正規化 X/(W/2)、Y/(H/2)，畫面四角為 (±1, ±1)
  角度 0° = 向右，逆時針為正，範圍 (-180, 180]

-----------------------------------------------------
掌心部分（沿用原程式）
-----------------------------------------------------
  放置向量（v2）：掌心中心 → 虎口，虎口點 H = (1-w)·P2 + w·P5（w = HUKOU_W）
  PLACE_AXIS 改成 "17to5" 可切回 小指根 → 食指根
  檢查：open（虎口張開且掌心沒被手指蓋住）、palm_side（看到掌心）、flat（手掌沒側立）、
        ortho（兩軸接近垂直）、size（手不會太遠）

-----------------------------------------------------
器械部分（best_s.pt）
-----------------------------------------------------
  類別：scissors 剪刀 / needle_nose_pliers 尖嘴鉗 / marker_pen 麥克筆
  每個器械 10 個關鍵點（編號 0~9，可勾選顯示編號，用來核對 Blender 標註定義）
  器械方向：
    - INST_TIP_KPT 為 None → 用可見關鍵點 PCA 主軸，沒有頭尾之分，需旋轉角度限制在 ±90°
    - INST_TIP_KPT 填入尖端點編號 → 方向 = 器械中心 → 尖端，有頭尾，需旋轉角度為 ±180°

回傳介面（給階段四手臂用）：
  App.get_target(hand=None) → 最新 PalmTarget（含掌心、放置向量、配對器械、需旋轉角度）
  App.target_queue          → 每次 ready 推入一筆
  終端機與「執行紀錄」都會印出 [TARGET] {...}

容錯：
  - 攝影機打不開 → 掌心 Mock：滑鼠在畫面上移動模擬掌心，Q / E 旋轉角度
  - mediapipe 無法使用 → 影像照常顯示，只關閉手部偵測（器械辨識仍可用）
  - ultralytics 未安裝或找不到 best_s.pt → 器械 Mock（畫面會標示 MOCK INSTRUMENT）
  - 關閉視窗時停止所有執行緒並釋放攝影機
"""

import json
import math
import os
import queue
import sys
import threading
import time
import tkinter as tk
import urllib.request
from collections import deque
from dataclasses import asdict, dataclass, field
from tkinter import filedialog, ttk

import cv2
import numpy as np

try:
    from PIL import Image, ImageTk
except ImportError:
    print("[錯誤] 缺少 Pillow，請先執行：pip install pillow")
    sys.exit(1)

# ultralytics 為選用：沒裝時器械改用 Mock，掌心功能不受影響
try:
    from ultralytics import YOLO
    ULTRA_OK, ULTRA_ERR = True, ""
except Exception as _e:  # noqa: BLE001
    ULTRA_OK, ULTRA_ERR = False, str(_e)

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------
# 參數設定：影像 / 掌心
# ---------------------------------------------------------------
CAMERA_INDEX = 0
FRAME_W, FRAME_H = 1280, 720
MIN_W, MIN_H = 1100, 680              # 視窗最小尺寸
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

PALM_AVG_IDS = [0, 5, 9, 13, 17]      # 五點平均
PALM_POLY_IDS = [0, 1, 5, 9, 13, 17]  # 掌心多邊形（依序圍成手掌輪廓）

TASK_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                  "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
TASK_MODEL_PATH = os.path.join(HERE, "hand_landmarker.task")

# ---------------------------------------------------------------
# 參數設定：器械（best_s.pt）
# ---------------------------------------------------------------
WEIGHT_FILE = "best_s.pt"
YOLO_CONF_DEFAULT = 0.5
YOLO_IMGSZ_DEFAULT = "1280"           # 訓練用 1280；CPU 太慢可在介面改 960 / 640
KPT_VIS_TH = 0.5                      # 關鍵點可信度 > 此值才算「可見」
INST_STALE_SEC = 1.5                  # 器械結果超過此秒數沒更新就視為失效（不顯示、不配對）
INST_ZH = {"scissors": "剪刀", "needle_nose_pliers": "尖嘴鉗", "marker_pen": "麥克筆"}
INST_COLORS = {"scissors": (60, 180, 255), "needle_nose_pliers": (80, 220, 120),
               "marker_pen": (255, 120, 200)}           # BGR

# 器械尖端關鍵點編號：確認 Blender 標註後填入（例如 0）；None = 用 PCA 主軸（無頭尾，±90°）
INST_TIP_KPT = {"scissors": None, "needle_nose_pliers": None, "marker_pen": None}

# 器械偏移角：目標角度 = 手掌角度 + 偏移角
# 0° 表示器械方向與放置向量（掌心→虎口）同向；需要反向擺放就設 180°
INSTRUMENT_OFFSETS = {"scissors": 0.0, "needle_nose_pliers": 0.0, "marker_pen": 0.0}

# 介面上的「目標器械」選項 → 類別名稱（None = 自動配對離掌心最近的器械）
INST_CHOICES = {"自動（離掌心最近）": None,
                "剪刀 scissors": "scissors",
                "尖嘴鉗 needle_nose_pliers": "needle_nose_pliers",
                "麥克筆 marker_pen": "marker_pen"}

# ---------------------------------------------------------------
# 深色主題配色
# ---------------------------------------------------------------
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
# 座標工具
# ---------------------------------------------------------------
def to_center(px, py, w, h):
    """影像像素座標 → 中心座標系 (X 右正、Y 上正) 與正規化座標"""
    cx, cy = w / 2.0, h / 2.0
    x, y = px - cx, cy - py
    return x, y, x / cx, y / cy


def wrap_deg(a):
    """角度包到 (-180, 180]"""
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def circ_mean_deg(angles):
    """圓形平均（避免 179° 與 -179° 平均成 0°）"""
    r = np.radians(angles)
    return math.degrees(math.atan2(np.sin(r).mean(), np.cos(r).mean()))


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
# 階段二：虎口 / 放置區遮擋判定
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
    回傳 dict：unit（放置方向單位向量，中心座標系）、hukou、angle、palm_len、ratio、
              ortho_dev、checks、open_reason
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
# 器械：解讀 YOLO 關鍵點 → 中心與方向（中心座標系）
# ---------------------------------------------------------------
def analyze_instrument(det, w, h):
    """
    det：{cls_id, name, conf, box(影像 xyxy), kpts(10x2 影像像素), kconf(10)}
    補上：n_vis、center_img、center、center_norm、dir_img、angle、has_head
    """
    kpts, kconf = det["kpts"], det["kconf"]
    vis = kconf > KPT_VIS_TH
    good = kpts[vis]
    det["n_vis"] = int(vis.sum())

    dir_img = None
    if len(good) >= 2:
        c_img = good.mean(axis=0)
        _, _, vt = np.linalg.svd(good - c_img)      # 第一主成分 = 器械長軸
        dir_img = vt[0]
    else:
        x1, y1, x2, y2 = det["box"]
        c_img = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])

    # 有指定尖端點且看得到 → 改用「中心 → 尖端」，方向有頭尾
    det["has_head"] = False
    tip = INST_TIP_KPT.get(det["name"])
    if tip is not None and tip < len(kpts) and kconf[tip] > KPT_VIS_TH:
        v = kpts[tip] - c_img
        n = float(np.linalg.norm(v))
        if n > 1.0:
            dir_img = v / n
            det["has_head"] = True

    x, y, nx, ny = to_center(c_img[0], c_img[1], w, h)
    det["center_img"] = c_img
    det["center"] = (x, y)
    det["center_norm"] = (nx, ny)
    det["dir_img"] = dir_img
    # 影像 y 向下 → 中心座標系 y 向上，所以 dy 取負號
    det["angle"] = None if dir_img is None else math.degrees(math.atan2(-dir_img[1], dir_img[0]))
    return det


def rotation_needed(target_angle, inst):
    """器械從目前方向轉到目標方向需要的角度（逆時針為正）；無頭尾時限制在 ±90°"""
    if inst is None or inst["angle"] is None:
        return None
    d = wrap_deg(target_angle - inst["angle"])
    if not inst["has_head"]:
        d = (d + 90.0) % 180.0 - 90.0
    return d


def pick_instrument(dets, palm_img, choice):
    """為一隻手挑一個器械：choice=None → 全部器械中離掌心最近；否則只在指定類別中挑最近"""
    cands = [d for d in dets if choice is None or d["name"] == choice]
    if not cands:
        return None
    return min(cands, key=lambda d: float(np.linalg.norm(d["center_img"] - palm_img)))


# ---------------------------------------------------------------
# 器械模型：真實（ultralytics）與 Mock
# ---------------------------------------------------------------
class RealModel:
    def __init__(self, path):
        self.model = YOLO(path)
        self.names = self.model.names
        self.task = getattr(self.model, "task", "?")

    def info(self):
        """讀出權重檔內的訓練資訊（讀不到就略過）"""
        info = {"task": self.task, "names": self.names}
        try:
            info["kpt_shape"] = self.model.model.yaml.get("kpt_shape")
        except Exception:  # noqa: BLE001
            pass
        try:
            info["train_imgsz"] = (self.model.ckpt or {}).get("train_args", {}).get("imgsz")
        except Exception:  # noqa: BLE001
            pass
        return info

    def run(self, frame, conf, imgsz):
        # 前處理 → 推論 → 後處理（信心度過濾）都在這一行
        res = self.model.predict(frame, imgsz=imgsz, conf=conf, verbose=False)[0]
        dets = []
        n = 0 if res.boxes is None else len(res.boxes)
        if n:
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            if res.keypoints is not None:
                kxy = res.keypoints.xy.cpu().numpy()                 # (n, 10, 2)
                kc = res.keypoints.conf
                kc = kc.cpu().numpy() if kc is not None else np.ones(kxy.shape[:2])
            else:
                kxy, kc = np.zeros((n, 0, 2)), np.zeros((n, 0))
            for i in range(n):
                dets.append({"cls_id": int(clss[i]), "name": self.names[int(clss[i])],
                             "conf": float(confs[i]), "box": boxes[i].tolist(),
                             "kpts": kxy[i], "kconf": kc[i]})
        return dets, dict(res.speed)


class MockModel:
    """沒有 ultralytics 或權重時使用：在畫面左下產生一把慢慢旋轉的假剪刀"""
    names = {0: "scissors", 1: "needle_nose_pliers", 2: "marker_pen"}
    task = "pose"

    def info(self):
        return {"task": "pose(mock)", "names": self.names, "kpt_shape": [10, 3]}

    def run(self, frame, conf, imgsz):
        time.sleep(0.05)                                 # 模擬推論時間
        h, w = frame.shape[:2]
        cx, cy = w * 0.28, h * 0.68
        ang = (time.time() * 0.4) % math.pi
        d = np.array([math.cos(ang), math.sin(ang)])
        pts = np.array([[cx, cy] + d * (i - 4.5) * 16 for i in range(10)])
        det = {"cls_id": 0, "name": "scissors", "conf": 0.95,
               "box": [cx - 90, cy - 90, cx + 90, cy + 90],
               "kpts": pts, "kconf": np.ones(10) * 0.9}
        return [det], {"preprocess": 0.0, "inference": 50.0, "postprocess": 0.0}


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
    vector: tuple             # 放置方向單位向量（掌心→虎口；中心座標系）
    palm_angle: float         # 手掌角度 (度)
    target_angle: float       # 目標放置角度 = 手掌角度 + 器械偏移角
    target_vector: tuple      # 目標放置方向單位向量
    instrument: str           # 用來決定偏移角的器械類別（配對到的，或介面指定的）
    checks: dict = field(default_factory=dict)
    open_reason: str = "OK"   # 虎口判定原因：OK / 虎口閉合 / 手指蓋住掌心
    stable: bool = False
    reachable: bool = False
    ready: bool = False       # stable 且 reachable，可交給手臂
    progress: float = 0.0
    timestamp: float = 0.0
    # ---- 器械（best_s.pt）----
    inst_found: bool = False          # 是否有配對到器械
    inst_conf: float = 0.0
    inst_center: tuple = ()           # 器械中心（中心座標系 px）
    inst_center_img: tuple = ()       # 器械中心（影像像素座標）
    inst_angle: object = None         # 器械目前角度（度，中心座標系）
    inst_has_head: bool = False       # True：方向有頭尾（用尖端點）；False：PCA 主軸 ±90°
    rotate_deg: object = None         # 器械需旋轉角度 = 目標角度 - 器械角度（逆時針為正）
    inst_dist: object = None          # 掌心 ↔ 器械中心距離 (px)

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
    return "可放置"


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
                min_detection_confidence=0.8, min_tracking_confidence=0.7)
            self.mode = "solutions"
            return
        if not os.path.exists(TASK_MODEL_PATH):
            print("下載 hand_landmarker.task 模型中 ...")
            urllib.request.urlretrieve(TASK_MODEL_URL, TASK_MODEL_PATH)
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        with open(TASK_MODEL_PATH, "rb") as f:          # 用 buffer 讀，避免中文路徑問題
            buf = f.read()
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_buffer=buf),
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
        except Exception:  # noqa: BLE001
            pass


# 手部骨架連線（21 點）
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
              (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


# ---------------------------------------------------------------
# 背景執行緒 1：讀影像 + 手部偵測
# ---------------------------------------------------------------
class CaptureWorker(threading.Thread):
    def __init__(self, source=CAMERA_INDEX):
        super().__init__(daemon=True)
        self.source = source             # int = 攝影機編號；str = 影片路徑
        self.is_video = isinstance(source, str)
        self.running = True
        self.mirror = True
        self.status = "starting"         # starting / ok / fail
        self.error = ""
        self.hand_error = ""             # mediapipe 失敗原因（影像仍會繼續）
        self.mode = ""
        self.lock = threading.Lock()
        self.latest = None               # (frame, hands, timestamp)：給 GUI，取走就清空
        self.yolo_frame = None           # (frame 複本, timestamp, mirror)：給器械執行緒
        self.cap = None
        self.detector = None

    def run(self):
        fps = 30.0
        try:
            if self.is_video:
                self.cap = cv2.VideoCapture(self.source)
                fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            else:
                backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
                self.cap = cv2.VideoCapture(self.source, backend)
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
            if not (self.cap.isOpened() and self.cap.read()[0]):
                raise RuntimeError("無法開啟影片" if self.is_video else "無法開啟攝影機")
            if self.is_video:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        except Exception as e:  # noqa: BLE001
            self.error = str(e)
            self.status = "fail"
            self._release()
            return

        # 手部模型失敗時不中斷影像，器械辨識仍可使用
        try:
            self.detector = HandDetector()
            self.mode = self.detector.mode
        except Exception as e:  # noqa: BLE001
            self.detector = None
            self.mode = "無（手部偵測關閉）"
            self.hand_error = str(e)
        self.status = "ok"

        fail_count = 0
        while self.running:
            t_start = time.time()
            ok, frame = self.cap.read()
            if not ok:
                fail_count += 1
                if self.is_video:                # 影片播完 → 從頭循環播放
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                if fail_count > 60:
                    self.error = "影像連續讀取失敗"
                    self.status = "fail"
                    break
                time.sleep(0.02)
                continue
            fail_count = 0
            mirror = self.mirror
            if mirror:
                frame = cv2.flip(frame, 1)
            hands = self.detector.detect(frame) if self.detector is not None else []
            if mirror:
                # 實測：影像鏡像後 MediaPipe 判斷的左右手會相反，因此鏡像時對調標籤
                swap = {"Left": "Right", "Right": "Left"}
                hands = [(swap.get(l, l), pts) for l, pts in hands]
            now = time.time()
            with self.lock:
                self.yolo_frame = (frame.copy(), now, mirror)   # 複本：GUI 會在 frame 上畫圖
                self.latest = (frame, hands, now)
            if self.is_video:                    # 影片依原始 FPS 播放
                time.sleep(max(0.0, 1.0 / fps - (time.time() - t_start)))
        self._release()

    def get(self):
        with self.lock:
            d, self.latest = self.latest, None
        return d

    def peek_yolo_frame(self):
        with self.lock:
            return self.yolo_frame

    def stop(self):
        self.running = False

    def _release(self):
        if self.detector is not None:
            self.detector.close()
        if self.cap is not None and self.cap.isOpened():
            self.cap.release()


# ---------------------------------------------------------------
# 背景執行緒 2：器械辨識（YOLO 只處理最新一幀，跟不上就跳幀）
# ---------------------------------------------------------------
class InstrumentWorker(threading.Thread):
    def __init__(self, frame_source, log):
        super().__init__(daemon=True)
        self.frame_source = frame_source   # 函式：回傳 (frame, ts, mirror) 或 None
        self.log = log
        self.running = True
        self.model = None
        self.is_mock = False
        # 以下由主執行緒更新
        self.enabled = True
        self.conf = YOLO_CONF_DEFAULT
        self.imgsz = int(YOLO_IMGSZ_DEFAULT)
        self.lock = threading.Lock()
        self.latest = None                 # dict(dets, ts, mirror, speed, total_ms, done)
        self.first_done = False

    def set_model(self, model, is_mock):
        with self.lock:
            self.model, self.is_mock = model, is_mock
            self.latest = None
        self.first_done = False

    def run(self):
        last_ts = None
        while self.running:
            model = self.model
            if not self.enabled or model is None:
                time.sleep(0.05)
                continue
            item = self.frame_source()
            if item is None or item[1] == last_ts:
                time.sleep(0.01)
                continue
            frame, ts, mirror = item
            last_ts = ts
            t0 = time.time()
            try:
                dets, speed = model.run(frame, self.conf, self.imgsz)
            except Exception as e:  # noqa: BLE001
                self.log(f"器械辨識錯誤：{e}", "err")
                time.sleep(0.5)
                continue
            h, w = frame.shape[:2]
            dets = [analyze_instrument(d, w, h) for d in dets]
            total_ms = (time.time() - t0) * 1000
            with self.lock:
                if model is self.model:        # 推論期間換過模型就丟棄這筆
                    self.latest = dict(dets=dets, ts=ts, mirror=mirror, speed=speed,
                                       total_ms=total_ms, done=time.time(), mock=self.is_mock)
            if not self.first_done:
                self.first_done = True
                self.log(f"【器械】第一次推論完成：原圖 {w}x{h} → imgsz {self.imgsz}，"
                         f"前處理 {speed.get('preprocess', 0):.0f} ms / 推論 {speed.get('inference', 0):.0f} ms / "
                         f"後處理 {speed.get('postprocess', 0):.0f} ms，找到 {len(dets)} 個器械", "step")

    def get(self):
        with self.lock:
            return self.latest

    def stop(self):
        self.running = False


# ---------------------------------------------------------------
# 工具函式
# ---------------------------------------------------------------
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
        self.title("掌心姿態 + 手術器械關鍵點 整合測試（畫面中心為原點）")
        self.configure(bg=BG)
        self.protocol("WM_DELETE_WINDOW", self.on_close)

        self.log_q = queue.Queue()        # 各執行緒的紀錄先放這裡，由主執行緒寫入
        self.mock = False                 # 掌心 Mock（攝影機失敗時）
        self.mock_frame = None            # Mock 時給器械執行緒用的畫面
        self.mouse = None
        self.filters = {}                 # 每隻手的 One Euro 濾波器
        self.prev = {}                    # 每隻手上一幀 (x, y, t)，用來算速度
        self.trails = {k: deque(maxlen=TRAIL_LEN) for k in HAND_COLORS}
        self.fps, self.t_last = 0.0, time.time()
        self.photo = None

        # ---- 階段二、三 ----
        self.ang_filters = {}
        self.stabilizers = {}
        self.ready_prev = {}
        self.targets_lock = threading.Lock()
        self.latest_targets = {}          # hand → PalmTarget
        self.target_queue = queue.Queue() # 每次 ready 推入一筆，給階段四使用
        self.mock_angle = 0.0
        self.bind("<KeyPress-q>", lambda e: self._rotate_mock(5))
        self.bind("<KeyPress-e>", lambda e: self._rotate_mock(-5))

        # ---- 器械 ----
        self.weight_status = "尚未載入"
        self.inst_dets = []               # 最新器械結果（主執行緒使用）
        self.inst_info = None
        self.prev_hand_set = set()
        self.prev_inst_set = set()
        self.last_table_t = 0.0

        # ---- 依螢幕大小設定視窗與字體縮放 ----
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.ui_scale = max(0.8, min(1.6, sh / 1080))
        self.video_area = (800, 450)
        self.disp_scale = 1.0
        self.plane_rect = (0, 0, 480, 270)
        self.frame_aspect = FRAME_W / FRAME_H
        self.fullscreen = False

        self.minsize(MIN_W, MIN_H)
        self.geometry(f"{int(sw * 0.85)}x{int(sh * 0.85)}+{int(sw * 0.075)}+{int(sh * 0.05)}")
        if sys.platform == "win32":
            try:
                self.state("zoomed")
            except tk.TclError:
                pass
        self.bind("<F11>", lambda e: self.toggle_fullscreen())
        self.bind("<Escape>", lambda e: self.set_fullscreen(False))

        self._build_style()
        self._build_ui()

        # ---- 啟動執行緒 ----
        self.source_desc = f"攝影機 {CAMERA_INDEX}"
        self.worker = CaptureWorker(CAMERA_INDEX)
        self.worker_reported = False
        self.worker.start()
        self.inst_worker = InstrumentWorker(self._frame_for_yolo, self.log)
        self.inst_worker.start()

        self.log("程式啟動：掌心姿態（MediaPipe）+ 器械關鍵點（best_s.pt）。", "step")
        self.log("座標系：原點 = 畫面中心，X 向右、Y 向上，角度 0° 向右、逆時針為正。")
        self.after(300, self._auto_load_weight)
        self.after(15, self.loop)

    def fs(self, size):
        return max(8, int(round(size * self.ui_scale)))

    def set_fullscreen(self, on):
        self.fullscreen = on
        self.attributes("-fullscreen", on)

    def toggle_fullscreen(self):
        self.set_fullscreen(not self.fullscreen)

    # ---------------- 紀錄 ----------------
    def log(self, msg, tag=None):
        """任何執行緒都可呼叫：只放進佇列，由主執行緒寫進「執行紀錄」"""
        self.log_q.put((time.strftime("%H:%M:%S"), msg, tag))

    def _drain_log(self):
        while not self.log_q.empty():
            ts, msg, tag = self.log_q.get_nowait()
            self.log_box.insert("end", f"[{ts}] {msg}\n", tag)
            self.log_box.see("end")
        if int(self.log_box.index("end-1c").split(".")[0]) > 600:
            self.log_box.delete("1.0", "150.0")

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
        s.configure("TNotebook", background=BG, borderwidth=0)
        s.configure("TNotebook.Tab", background="#2d2d2d", foreground=DIM,
                    padding=(12, 4), font=(FONT_FAMILY, self.fs(10), "bold"))
        s.map("TNotebook.Tab", background=[("selected", PANEL)], foreground=[("selected", ACCENT)])
        s.configure("Treeview", background=PANEL, foreground=FG, fieldbackground=PANEL,
                    rowheight=self.fs(24), font=("Consolas", self.fs(10)))
        s.configure("Treeview.Heading", background="#333333", foreground=ACCENT,
                    font=(FONT_FAMILY, self.fs(10), "bold"))
        self.option_add("*TCombobox*Listbox.background", "#3c3c3c")
        self.option_add("*TCombobox*Listbox.foreground", FG)

    def _build_ui(self):
        # 狀態列
        self.status = tk.StringVar(value="啟動攝影機中 ...")
        tk.Label(self, textvariable=self.status, bg="#007acc", fg="white", anchor="w",
                 font=(FONT_FAMILY, self.fs(9)), padx=8).pack(fill="x", side="bottom")

        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)
        root.columnconfigure(0, weight=3)
        root.columnconfigure(1, weight=2)
        root.rowconfigure(0, weight=0)
        root.rowconfigure(1, weight=1)

        # 左：影像
        left = ttk.Frame(root)
        left.grid(row=0, column=0, rowspan=2, sticky="nsew")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        self.video_box = tk.Frame(left, bg="black")
        self.video_box.grid(row=0, column=0, sticky="nsew")
        self.video_box.bind("<Configure>", self.on_video_resize)
        self.video = tk.Label(self.video_box, bg="black", bd=0)
        self.video.place(relx=0.5, rely=0.5, anchor="center")
        self.video.bind("<Motion>", lambda e: setattr(self, "mouse", (e.x, e.y)))
        self.video.bind("<Leave>", lambda e: setattr(self, "mouse", None))

        # 控制列 1：掌心
        ctrl = ttk.Frame(left, padding=(0, 8))
        ctrl.grid(row=1, column=0, sticky="ew")
        ttk.Label(ctrl, text="掌心算法").pack(side="left")
        self.method = tk.StringVar(value=list(METHODS)[0])
        ttk.Combobox(ctrl, textvariable=self.method, values=list(METHODS),
                     state="readonly", width=22).pack(side="left", padx=(4, 14))
        ttk.Label(ctrl, text="平滑程度").pack(side="left")
        self.smooth = tk.DoubleVar(value=0.6)
        ttk.Scale(ctrl, from_=0.0, to=1.0, variable=self.smooth,
                  length=110).pack(side="left", padx=(4, 14))
        self.mirror = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="鏡像", variable=self.mirror).pack(side="left")
        self.show_trail = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl, text="軌跡", variable=self.show_trail).pack(side="left", padx=6)
        ttk.Button(ctrl, text="清除軌跡", command=self.clear_trails).pack(side="left", padx=6)
        ttk.Button(ctrl, text="全螢幕 (F11)", command=self.toggle_fullscreen).pack(side="left", padx=6)

        # 控制列 2：目標器械、掌心/手背判斷
        ctrl2 = ttk.Frame(left, padding=(0, 0, 0, 8))
        ctrl2.grid(row=2, column=0, sticky="ew")
        ttk.Label(ctrl2, text="目標器械").pack(side="left")
        self.instrument = tk.StringVar(value=list(INST_CHOICES)[0])
        ttk.Combobox(ctrl2, textvariable=self.instrument, values=list(INST_CHOICES),
                     state="readonly", width=24).pack(side="left", padx=(4, 14))
        self.check_side = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl2, text="檢查掌心朝向", variable=self.check_side).pack(side="left")
        self.flip_side = tk.BooleanVar(value=False)
        ttk.Checkbutton(ctrl2, text="掌心/手背反轉", variable=self.flip_side).pack(side="left", padx=6)
        reach_txt = (f"可達範圍 {REACH_MIN:+.0f}° ~ {REACH_MAX:+.0f}°" if REACH_CHECK
                     else "可達範圍檢查：關閉")
        ttk.Label(ctrl2, text=reach_txt, foreground=DIM).pack(side="left", padx=10)

        # 控制列 3：器械辨識（YOLO）
        ctrl3 = ttk.Frame(left, padding=(0, 0, 0, 8))
        ctrl3.grid(row=3, column=0, sticky="ew")
        self.inst_on = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl3, text="器械辨識", variable=self.inst_on).pack(side="left")
        ttk.Label(ctrl3, text="conf").pack(side="left", padx=(10, 2))
        self.inst_conf = tk.DoubleVar(value=YOLO_CONF_DEFAULT)
        self.inst_conf_lbl = ttk.Label(ctrl3, text=f"{YOLO_CONF_DEFAULT:.2f}", width=4)
        ttk.Scale(ctrl3, from_=0.05, to=0.95, variable=self.inst_conf, length=90,
                  command=lambda v: self.inst_conf_lbl.config(text=f"{float(v):.2f}")).pack(side="left")
        self.inst_conf_lbl.pack(side="left", padx=(2, 10))
        ttk.Label(ctrl3, text="imgsz").pack(side="left")
        self.inst_imgsz = tk.StringVar(value=YOLO_IMGSZ_DEFAULT)
        ttk.Combobox(ctrl3, textvariable=self.inst_imgsz, values=["640", "960", "1280"],
                     state="readonly", width=5).pack(side="left", padx=(4, 10))
        self.show_kidx = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctrl3, text="器械點編號", variable=self.show_kidx).pack(side="left")
        ttk.Button(ctrl3, text="選擇權重", command=self.choose_weight).pack(side="left", padx=(10, 4))
        ttk.Button(ctrl3, text="開啟影片", command=self.open_video).pack(side="left", padx=4)
        ttk.Button(ctrl3, text="回到攝影機", command=lambda: self.restart_capture(CAMERA_INDEX)).pack(side="left", padx=4)

        # 右上：座標平面
        right = ttk.Frame(root, style="Panel.TFrame", padding=10)
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        ttk.Label(right, text="座標平面（正規化 -1 ~ 1）　● 掌心　◆ 器械",
                  style="Title.TLabel").pack(anchor="w")
        self.plane = tk.Canvas(right, width=480, height=270, bg=PANEL, highlightthickness=0)
        self.plane.pack(fill="x", pady=(6, 0))
        self.plane.bind("<Configure>", self.on_plane_resize)

        # 右下：分頁（手掌數值 / 器械 / 執行紀錄）
        nb = ttk.Notebook(root)
        nb.grid(row=1, column=1, sticky="nsew", padx=(10, 0), pady=(10, 0))

        # 分頁 1：手掌數值
        info = ttk.Frame(nb, style="Panel.TFrame", padding=(14, 12))
        nb.add(info, text="手掌數值")
        info.columnconfigure(0, weight=1)
        info.columnconfigure(1, weight=1)
        self.info_vars = {}
        fields = ["掌心座標", "放置向量", "手掌角度", "目標角度", "配對器械", "器械需旋轉", "速度", "狀態"]
        for col, hand in enumerate(["Left", "Right"]):
            box = ttk.Frame(info, style="Panel.TFrame")
            box.grid(row=0, column=col, sticky="nw", padx=(0, 12))
            tk.Label(box, text=HAND_NAMES[hand], bg=PANEL, fg=HAND_COLORS[hand],
                     font=(FONT_FAMILY, self.fs(16), "bold")).grid(row=0, column=0, sticky="w", pady=(0, 4))
            vs = {}
            for r, f in enumerate(fields, start=1):
                tk.Label(box, text=f + "：", bg=PANEL, fg=DIM,
                         font=(FONT_FAMILY, self.fs(12))).grid(row=r, column=0, sticky="w", pady=1)
                v = tk.StringVar(value="—")
                tk.Label(box, textvariable=v, bg=PANEL, fg=FG, width=17, anchor="w",
                         font=("Consolas", self.fs(13), "bold")).grid(row=r, column=1, sticky="w", pady=1)
                vs[f] = v
            self.info_vars[hand] = vs

        # 分頁 2：器械
        inst = ttk.Frame(nb, style="Panel.TFrame", padding=(10, 8))
        nb.add(inst, text="器械")
        self.weight_var = tk.StringVar(value="權重：尚未載入")
        ttk.Label(inst, textvariable=self.weight_var, style="Panel.TLabel",
                  wraplength=520, justify="left").pack(fill="x")
        self.inst_timing = tk.StringVar(value="推論 - ms")
        ttk.Label(inst, textvariable=self.inst_timing, style="Panel.TLabel",
                  foreground=ACCENT).pack(fill="x", pady=(2, 6))
        cols = ("id", "cls", "conf", "center", "angle", "head", "vis")
        self.tree = ttk.Treeview(inst, columns=cols, show="headings", height=6)
        for c, t, w in zip(cols, ("#", "類別", "信心度", "中心(X,Y)", "角度", "方向", "可見點"),
                           (30, 90, 60, 110, 70, 70, 60)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="center")
        self.tree.pack(fill="both", expand=True)
        ttk.Label(inst, style="Panel.TLabel", foreground=DIM, justify="left",
                  text="畫面：實心點=可見關鍵點、灰色空心=不可見、紅點=器械中心、黃箭頭=器械方向\n"
                       "　　　綠虛線=掌心↔配對器械，rot=器械需旋轉角度（逆時針為正）\n"
                       "方向「±90°」= 用 PCA 主軸，沒有頭尾；在 INST_TIP_KPT 填尖端點編號後變「有頭尾」"
                  ).pack(fill="x", pady=(6, 0))

        # 分頁 3：執行紀錄
        logf = ttk.Frame(nb, style="Panel.TFrame", padding=6)
        nb.add(logf, text="執行紀錄")
        self.log_box = tk.Text(logf, bg=PANEL, fg=FG, insertbackground=FG, wrap="word",
                               font=(FONT_FAMILY, self.fs(9)), relief="flat")
        self.log_box.pack(fill="both", expand=True)
        self.log_box.tag_config("step", foreground=ACCENT)
        self.log_box.tag_config("warn", foreground="#ffb74d")
        self.log_box.tag_config("err", foreground="#ef5350")
        self.log_box.tag_config("ok", foreground="#66bb6a")

        self.show_frame(np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8))

    # ---------------- 器械權重 / 影像來源 ----------------
    def _auto_load_weight(self):
        if not ULTRA_OK:
            self.log(f"無法匯入 ultralytics：{ULTRA_ERR}", "err")
            self.log('請執行 pip install "ultralytics>=8.4"；器械先改用 Mock。', "warn")
            self._use_inst_mock()
            return
        path = os.path.join(HERE, WEIGHT_FILE)
        if os.path.exists(path):
            self.load_weight(path)
        else:
            self.log(f"程式資料夾找不到 {WEIGHT_FILE}：器械先改用 Mock，可按「選擇權重」。", "warn")
            self._use_inst_mock()

    def choose_weight(self):
        path = filedialog.askopenfilename(title="選擇 YOLO 權重檔", filetypes=[("PyTorch 權重", "*.pt")])
        if path:
            self.load_weight(path)

    def load_weight(self, path):
        """在背景執行緒載入，避免卡住畫面"""
        if not ULTRA_OK:
            self.log("ultralytics 未安裝，無法載入真實權重。", "err")
            return
        name = os.path.basename(path)
        self.log(f"【載入器械模型】{name}（約需數秒，期間掌心追蹤照常運作）…", "step")
        self.weight_status = f"權重：{name} 載入中…"

        def job():
            try:
                t0 = time.time()
                m = RealModel(path)
                info = m.info()
                self.inst_worker.set_model(m, False)
                names = "、".join(f"{k}:{v}({INST_ZH.get(v, '')})" for k, v in info["names"].items())
                self.weight_status = (f"權重：{name}｜任務 {info.get('task')}｜kpt_shape {info.get('kpt_shape')}"
                                      f"｜訓練 imgsz {info.get('train_imgsz')}\n類別：{names}")
                self.log(f"器械模型載入完成，耗時 {time.time() - t0:.1f} 秒。", "ok")
                self.log(f"  任務={info.get('task')}，kpt_shape={info.get('kpt_shape')}（每個器械 10 點，每點 x, y, 可見度）")
                self.log(f"  類別：{names}")
                if info.get("task") != "pose":
                    self.log("注意：這不是 pose 模型，不會有關鍵點，器械方向將無法計算。", "warn")
            except Exception as e:  # noqa: BLE001
                self.log(f"器械模型載入失敗：{e}（YOLO26 需要 ultralytics >= 8.4）→ 改用 Mock", "err")
                self._use_inst_mock()

        threading.Thread(target=job, daemon=True).start()

    def _use_inst_mock(self):
        self.inst_worker.set_model(MockModel(), True)
        self.weight_status = "權重：Mock 模式（畫面左下是一把假的旋轉剪刀，只用來確認流程）"

    def open_video(self):
        p = filedialog.askopenfilename(title="選擇影片",
                                       filetypes=[("影片", "*.mp4 *.avi *.mov *.mkv"), ("全部", "*.*")])
        if p:
            self.mirror.set(False)          # 影片通常不需要鏡像，可自行再勾回
            self.restart_capture(p)

    def restart_capture(self, source):
        """切換影像來源：停止舊執行緒 → 清空狀態 → 啟動新執行緒"""
        self.worker.stop()
        self.worker.join(timeout=2.0)
        self.mock = False
        for d in (self.filters, self.prev, self.ang_filters, self.stabilizers, self.ready_prev):
            d.clear()
        self.clear_trails()
        self.source_desc = os.path.basename(source) if isinstance(source, str) else f"攝影機 {source}"
        self.worker = CaptureWorker(source)
        self.worker.mirror = self.mirror.get()
        self.worker_reported = False
        self.worker.start()
        self.log(f"切換影像來源：{self.source_desc}", "step")

    def _frame_for_yolo(self):
        """器械執行緒呼叫：回傳最新一幀 (frame, ts, mirror)"""
        if self.mock:
            return self.mock_frame
        return self.worker.peek_yolo_frame()

    # ---------------- 視窗縮放 ----------------
    def on_video_resize(self, e):
        self.video_area = (max(e.width, 1), max(e.height, 1))

    def on_plane_resize(self, e=None):
        cw = max(self.plane.winfo_width(), 1)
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

    def draw_plane(self, results, dets):
        c = self.plane
        c.delete("dyn")
        # 器械：菱形 + 方向線
        for d in dets:
            x, y = self.n2plane(*d["center_norm"])
            b, g, r = INST_COLORS.get(d["name"], (255, 255, 255))
            color = f"#{r:02x}{g:02x}{b:02x}"
            s = 7
            c.create_polygon(x, y - s, x + s, y, x, y + s, x - s, y, fill=color, outline="", tags="dyn")
            if d["angle"] is not None:
                a = math.radians(d["angle"])
                L = 26
                c.create_line(x - (0 if d["has_head"] else math.cos(a) * L),
                              y + (0 if d["has_head"] else math.sin(a) * L),
                              x + math.cos(a) * L, y - math.sin(a) * L, fill=color, width=2,
                              arrow="last" if d["has_head"] else "none", tags="dyn")
        # 掌心：軌跡、原點連線、目標方向箭頭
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
            tv = r["target"].target_vector
            L = 34
            c.create_line(x, y, x + tv[0] * L, y - tv[1] * L, fill=color, width=3,
                          arrow="last", arrowshape=(10, 12, 4), tags="dyn")
            t = r["target"]
            if t.inst_found:   # 掌心 ↔ 配對器械
                ix, iy = self.n2plane(*self._norm_of(t.inst_center))
                c.create_line(x, y, ix, iy, fill="#00e676", dash=(2, 4), tags="dyn")

    def _norm_of(self, center):
        """中心座標系 px → 正規化（用目前畫面尺寸）"""
        w, h = self.cur_wh
        return center[0] / (w / 2.0), center[1] / (h / 2.0)

    # ---------------- 主迴圈 ----------------
    def loop(self):
        self._drain_log()
        self.running_ok()
        self.worker.mirror = self.mirror.get()
        # 器械執行緒參數（只在主執行緒讀 tk 變數）
        self.inst_worker.enabled = self.inst_on.get()
        self.inst_worker.conf = float(self.inst_conf.get())
        self.inst_worker.imgsz = int(self.inst_imgsz.get())
        if self.weight_var.get() != self.weight_status:
            self.weight_var.set(self.weight_status)

        if self.mock:
            frame = np.full((FRAME_H, FRAME_W, 3), 30, dtype=np.uint8)
            self.mock_frame = (frame.copy(), time.time(), self.mirror.get())
            cv2.putText(frame, "MOCK MODE: move mouse here (Q/E rotate)", (20, FRAME_H - 25),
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
        """檢查影像執行緒狀態：成功時寫一次紀錄；失敗時切換為掌心 Mock"""
        st = self.worker.status
        if st == "fail" and not self.mock:
            self.mock = True
            self.log(f"{self.worker.error} → 進入掌心 Mock 模式（滑鼠模擬掌心，Q/E 旋轉）", "warn")
            self.status.set(f"⚠ {self.worker.error}｜Mock 模式：在左側畫面移動滑鼠模擬掌心")
        elif st == "starting":
            self.status.set("啟動影像與手部偵測模型中 ...")
        elif st == "ok" and not self.worker_reported:
            self.worker_reported = True
            self.log(f"影像來源已開啟：{self.source_desc}；手部偵測：{self.worker.mode}", "ok")
            if self.worker.hand_error:
                self.log(f"MediaPipe 無法使用：{self.worker.hand_error}（只關閉手部，器械照常）", "err")

    def _current_instruments(self, w, h):
        """取器械執行緒的最新結果；過期、鏡像不一致、尺寸不同就不用"""
        r = self.inst_worker.get()
        if not self.inst_on.get() or r is None:
            return [], r
        if time.time() - r["done"] > INST_STALE_SEC:
            return [], r
        if not self.mock and r["mirror"] != self.mirror.get():
            return [], r
        if r["dets"] and (r["dets"][0]["center_img"] is None):
            return [], r
        return r["dets"], r

    def process(self, frame, hands_px, t):
        h, w = frame.shape[:2]
        self.cur_wh = (w, h)
        cutoff = 5.0 - 4.7 * self.smooth.get()   # 平滑 0~1 → One Euro min_cutoff 5.0 ~ 0.3

        # 消失的手：重置濾波器、速度、穩定判定
        for k in list(self.filters):
            if k not in hands_px:
                self.filters.pop(k)
                self.prev.pop(k, None)
                self.ang_filters.pop(k, None)
                self.stabilizers.pop(k, None)
                self.ready_prev.pop(k, None)

        dets, inst_raw = self._current_instruments(w, h)
        self.inst_dets, self.inst_info = dets, inst_raw
        self._log_changes(hands_px, dets)

        self.draw_axes(frame)
        self.draw_instruments(frame, dets, inst_raw)

        results, targets = {}, {}
        choice = INST_CHOICES.get(self.instrument.get())
        for label, (center, pts) in hands_px.items():
            if label not in self.filters:
                self.filters[label] = PointFilter(cutoff)
            f = self.filters[label]
            f.set_cutoff(cutoff)
            px, py = f(center, t)

            x, y, nx, ny = to_center(px, py, w, h)
            vx = vy = speed = 0.0
            if label in self.prev:
                x0, y0, t0 = self.prev[label]
                dt = max(t - t0, 1e-3)
                vx, vy = (x - x0) / dt, (y - y0) / dt
                speed = math.hypot(vx, vy)
            self.prev[label] = (x, y, t)

            # ---------- 階段二：手掌姿態 ----------
            if pts is not None:
                pa = analyze_palm(pts, label, self.worker.mirror,
                                  self.flip_side.get(), self.check_side.get(), center=center)
            else:
                pa = mock_palm(self.mock_angle)
            af = self.ang_filters.setdefault(label, PointFilter(cutoff))
            af.set_cutoff(cutoff)
            u = af(pa["unit"], t)                       # 濾 (cos, sin)，避免 ±180° 跳動
            n = np.linalg.norm(u)
            u = u / n if n > 1e-6 else pa["unit"]
            palm_angle = math.degrees(math.atan2(u[1], u[0]))

            # ---------- 器械配對 → 偏移角 → 目標角度 → 需旋轉角度 ----------
            inst = pick_instrument(dets, np.array([px, py]), choice)
            inst_cls = inst["name"] if inst is not None else (choice or "")
            offset = INSTRUMENT_OFFSETS.get(inst_cls, 0.0)
            target_angle = wrap_deg(palm_angle + offset)
            tr = math.radians(target_angle)
            rot = rotation_needed(target_angle, inst)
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
                instrument=inst_cls,
                checks={k: bool(v) for k, v in pa["checks"].items()},
                open_reason=pa.get("open_reason", "OK"),
                stable=stable, reachable=reachable, ready=ready,
                progress=round(progress, 2), timestamp=t)
            if inst is not None:
                tgt.inst_found = True
                tgt.inst_conf = round(inst["conf"], 3)
                tgt.inst_center = (round(float(inst["center"][0]), 1), round(float(inst["center"][1]), 1))
                tgt.inst_center_img = (round(float(inst["center_img"][0]), 1),
                                       round(float(inst["center_img"][1]), 1))
                tgt.inst_angle = None if inst["angle"] is None else round(inst["angle"], 2)
                tgt.inst_has_head = bool(inst["has_head"])
                tgt.rotate_deg = None if rot is None else round(rot, 2)
                tgt.inst_dist = round(float(np.linalg.norm(inst["center_img"] - np.array([px, py]))), 1)

            targets[label] = tgt
            if ready and not self.ready_prev.get(label, False):
                self.on_target_locked(tgt)              # 轉為 ready 時只觸發一次
            self.ready_prev[label] = ready

            results[label] = dict(x=x, y=y, nx=nx, ny=ny, speed=speed, target=tgt)
            self.trails[label].append((nx, ny))
            self.draw_hand(frame, pts, px, py, label, x, y)
            self.draw_palm_vector(frame, px, py, pts, pa, tgt)
            if inst is not None:
                self.draw_pair(frame, (px, py), inst, rot)

        with self.targets_lock:
            self.latest_targets = targets
        self.update_info(results)
        self.draw_plane(results, dets)
        self.show_frame(frame)
        self.update_inst_tab(dets, inst_raw)

        now = time.time()
        self.fps = 0.9 * self.fps + 0.1 / max(now - self.t_last, 1e-6)
        self.t_last = now
        if not self.mock:
            yolo = ""
            if inst_raw is not None:
                yolo = f"｜器械推論 {inst_raw['total_ms']:.0f} ms" + ("（Mock）" if inst_raw["mock"] else "")
            self.status.set(f"來源：{self.source_desc}｜手部：{self.worker.mode}｜FPS {self.fps:4.1f}｜"
                            f"手 {len(results)} 隻｜器械 {len(dets)} 個{yolo}｜{self.method.get()}")

    def _log_changes(self, hands_px, dets):
        """手或器械出現 / 消失時寫紀錄（不逐幀洗版）"""
        hs = set(hands_px)
        for k in hs - self.prev_hand_set:
            self.log(f"偵測到 {HAND_NAMES.get(k, k)}")
        for k in self.prev_hand_set - hs:
            self.log(f"{HAND_NAMES.get(k, k)} 離開畫面")
        self.prev_hand_set = hs
        ins = {d["name"] for d in dets}
        for k in ins - self.prev_inst_set:
            d = max((x for x in dets if x["name"] == k), key=lambda x: x["conf"])
            ang = "—" if d["angle"] is None else f"{d['angle']:+.1f}°"
            self.log(f"偵測到器械 {INST_ZH.get(k, k)}：信心度 {d['conf']:.2f}，可見點 {d['n_vis']}/10，"
                     f"中心 ({d['center'][0]:+.0f}, {d['center'][1]:+.0f})，角度 {ang}")
        for k in self.prev_inst_set - ins:
            self.log(f"器械 {INST_ZH.get(k, k)} 消失")
        self.prev_inst_set = ins

    # ---------------- 影像繪製 ----------------
    def draw_axes(self, frame):
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        cv2.line(frame, (0, cy), (w, cy), (110, 110, 110), 1)
        cv2.line(frame, (cx, 0), (cx, h), (110, 110, 110), 1)
        cv2.circle(frame, (cx, cy), 5, (255, 255, 255), -1)
        cv2.putText(frame, "(0,0)", (cx + 8, cy - 8), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)

    def draw_instruments(self, frame, dets, raw):
        show_idx = self.show_kidx.get()
        for k, d in enumerate(dets):
            col = INST_COLORS.get(d["name"], (255, 255, 255))
            x1, y1, x2, y2 = map(int, d["box"])
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            label = f"#{k} {d['name']} {d['conf']:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), col, -1)
            cv2.putText(frame, label, (x1 + 3, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
            # 關鍵點：實心=可見、灰色空心=不可見；旁邊標 0~9
            for j, (p, c) in enumerate(zip(d["kpts"], d["kconf"])):
                ptx, pty = int(p[0]), int(p[1])
                if ptx == 0 and pty == 0:
                    continue
                if c > KPT_VIS_TH:
                    cv2.circle(frame, (ptx, pty), 5, col, -1)
                else:
                    cv2.circle(frame, (ptx, pty), 5, (128, 128, 128), 1)
                if show_idx:
                    cv2.putText(frame, str(j), (ptx + 6, pty - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                    cv2.putText(frame, str(j), (ptx + 6, pty - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            # 器械方向（黃）：有頭尾 → 中心指向尖端；無頭尾 → 穿過中心的雙向線
            cx, cy = d["center_img"]
            if d["dir_img"] is not None:
                L = 0.5 * max(x2 - x1, y2 - y1)
                dx, dy = d["dir_img"] * L
                if d["has_head"]:
                    cv2.arrowedLine(frame, (int(cx), int(cy)), (int(cx + dx), int(cy + dy)),
                                    (0, 255, 255), 3, tipLength=0.2)
                else:
                    cv2.line(frame, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)),
                             (0, 255, 255), 3)
            cv2.circle(frame, (int(cx), int(cy)), 6, (0, 0, 255), -1)
        if raw is not None and raw.get("mock"):
            cv2.putText(frame, "MOCK INSTRUMENT (fake)", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

    def draw_pair(self, frame, palm_img, inst, rot):
        """掌心 ↔ 配對器械：綠色虛線 + 需旋轉角度"""
        p1 = np.array(palm_img, dtype=float)
        p2 = np.array(inst["center_img"], dtype=float)
        dist = float(np.linalg.norm(p2 - p1))
        n = max(int(dist // 12), 1)
        for i in range(0, n, 2):
            a = p1 + (p2 - p1) * i / n
            b = p1 + (p2 - p1) * min(i + 1, n) / n
            cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 230, 118), 2)
        if rot is not None:
            m = (p1 + p2) / 2
            txt = f"rot {rot:+.0f} deg" + ("" if inst["has_head"] else " (+/-90)")
            cv2.putText(frame, txt, (int(m[0]) + 6, int(m[1]) - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 230, 118), 2)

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
        """畫虎口點、目標放置方向箭頭、穩定進度環與狀態"""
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
            hk = tuple(map(int, pa["hukou"]))
            cv2.circle(frame, hk, 8, (255, 0, 255), -1)
            cv2.putText(frame, "HUKOU", (hk[0] + 10, hk[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

        tv = tgt.target_vector
        cv2.arrowedLine(frame, c, (int(px + tv[0] * L * 1.2), int(py - tv[1] * L * 1.2)),
                        color, 4, tipLength=0.25)
        cv2.ellipse(frame, c, (26, 26), -90, 0, int(360 * tgt.progress), color, 4)
        cv2.putText(frame, f"{state_code(tgt)}  {tgt.target_angle:+.0f} deg",
                    (c[0] + 18, c[1] + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

    def show_frame(self, frame):
        fh, fw = frame.shape[:2]
        if abs(fw / fh - self.frame_aspect) > 1e-3:
            self.frame_aspect = fw / fh
            self.on_plane_resize()
        aw, ah = self.video_area
        self.disp_scale = max(min(aw / fw, ah / fh), 0.05)
        dw, dh = max(int(fw * self.disp_scale), 1), max(int(fh * self.disp_scale), 1)
        interp = cv2.INTER_AREA if self.disp_scale < 1 else cv2.INTER_LINEAR
        disp = cv2.resize(frame, (dw, dh), interpolation=interp)
        img = Image.fromarray(cv2.cvtColor(disp, cv2.COLOR_BGR2RGB))
        self.photo = ImageTk.PhotoImage(img)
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
            vs["放置向量"].set(f"({t.vector[0]:+.3f}, {t.vector[1]:+.3f})")
            vs["手掌角度"].set(f"{t.palm_angle:+.1f}°")
            vs["目標角度"].set(f"{t.target_angle:+.1f}°")
            if t.inst_found:
                vs["配對器械"].set(f"{INST_ZH.get(t.instrument, t.instrument)} {t.inst_conf:.2f}")
                if t.rotate_deg is None:
                    vs["器械需旋轉"].set("無方向")
                else:
                    vs["器械需旋轉"].set(f"{t.rotate_deg:+.1f}°" + ("" if t.inst_has_head else " ±90"))
            else:
                vs["配對器械"].set("未偵測")
                vs["器械需旋轉"].set("—")
            vs["速度"].set(f"{r['speed']:.0f} px/s")
            vs["狀態"].set(state_text(t))

    def update_inst_tab(self, dets, raw):
        """器械分頁：每 0.2 秒更新一次，避免表格頻繁重建"""
        now = time.time()
        if now - self.last_table_t < 0.2:
            return
        self.last_table_t = now
        if raw is None:
            self.inst_timing.set("器械辨識：等待第一次推論…" if self.inst_on.get() else "器械辨識：已關閉")
        else:
            sp = raw["speed"]
            age = now - raw["done"]
            self.inst_timing.set(f"前處理 {sp.get('preprocess', 0):.0f} ms｜推論 {sp.get('inference', 0):.0f} ms｜"
                                 f"後處理 {sp.get('postprocess', 0):.0f} ms｜整體 {raw['total_ms']:.0f} ms"
                                 f"（≈{1000 / max(raw['total_ms'], 1):.1f} 次/秒）｜結果 {age:.1f} 秒前")
        self.tree.delete(*self.tree.get_children())
        for k, d in enumerate(dets):
            ang = "—" if d["angle"] is None else f"{d['angle']:+.1f}°"
            self.tree.insert("", "end", values=(
                k, INST_ZH.get(d["name"], d["name"]), f"{d['conf']:.2f}",
                f"({d['center'][0]:+.0f},{d['center'][1]:+.0f})", ang,
                "有頭尾" if d["has_head"] else "±90°", f"{d['n_vis']}/10"))

    # ---------------- 回傳介面 ----------------
    def get_target(self, hand=None, ready_only=True):
        """
        取得最新的掌心位置、向量與配對器械（執行緒安全，可由階段四的手臂執行緒呼叫）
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
        """手掌轉為 ready 時呼叫一次：推入佇列、印出 JSON、寫入紀錄（階段四在這裡接手臂）"""
        self.target_queue.put(tgt)
        print("[TARGET]", tgt.to_json())
        inst = (f"，配對 {INST_ZH.get(tgt.instrument, tgt.instrument)}，需旋轉 "
                f"{'—' if tgt.rotate_deg is None else f'{tgt.rotate_deg:+.1f}°'}") if tgt.inst_found else "，未配對到器械"
        self.log(f"[TARGET 鎖定] {HAND_NAMES.get(tgt.hand, tgt.hand)} 掌心 ({tgt.center[0]:+.0f}, {tgt.center[1]:+.0f})，"
                 f"目標角度 {tgt.target_angle:+.1f}°{inst}", "ok")
        # TODO 階段四：Homography 轉手臂座標後送 TM 手臂，例如
        #   X, Y = homography(tgt.center_img); Rz = tgt.target_angle
        #   夾取器械：homography(tgt.inst_center_img)，夾爪旋轉 tgt.rotate_deg
        #   arm.move_to(X, Y, Z_FIXED, Rz)

    def _rotate_mock(self, d):
        if self.mock:
            self.mock_angle = wrap_deg(self.mock_angle + d)

    # ---------------- 關閉 ----------------
    def on_close(self):
        self.worker.stop()
        self.inst_worker.stop()
        self.worker.join(timeout=2.0)       # 等影像執行緒結束並釋放攝影機
        self.inst_worker.join(timeout=3.0)  # YOLO 正在推論時最多等 3 秒
        self.destroy()
        print("已停止執行緒、釋放攝影機並關閉視窗")


if __name__ == "__main__":
    App().mainloop()