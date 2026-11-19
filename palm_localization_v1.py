# -*- coding: utf-8 -*-
"""
掌心座標即時追蹤 GUI 版（以畫面中心為原點 (0, 0)）
=====================================================
安裝指令（請先在終端機執行）：
    pip install opencv-python "mediapipe==0.10.21" numpy pillow

介面說明（深色 Tkinter）：
  左側：攝影機畫面（手部骨架、十字座標軸、掌心點、原點→掌心向量）
  右側：座標平面（-1 ~ 1 正規化座標、格線、象限、掌心移動軌跡）
  下方：左右手數值面板（像素座標、正規化座標、距離、角度、象限、移動方向、速度）
  控制：掌心算法切換、平滑程度、鏡像、軌跡開關、清除軌跡

座標定義：
  X = px - W/2   （向右為正）
  Y = H/2 - py   （向上為正）
  正規化：X / (W/2)、Y / (H/2)，畫面四角為 (±1, ±1)

容錯機制：
  - mediapipe 新版沒有 mp.solutions 時，自動改用 Tasks API 並下載模型
  - 攝影機或 mediapipe 無法使用時進入 Mock 模式：滑鼠在左側畫面移動即模擬掌心
  - 關閉視窗時會停止背景執行緒並釋放攝影機
"""

import math
import os
import sys
import threading
import time
import tkinter as tk
import urllib.request
from collections import deque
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
DISPLAY_W = 800                       # 左側影像顯示寬度（高度依比例）
DISPLAY_H = int(DISPLAY_W * FRAME_H / FRAME_W)
PLANE_W, PLANE_H = 480, 270           # 右側座標平面大小（與畫面同為 16:9）
MAX_HANDS = 2
TRAIL_LEN = 90                        # 軌跡保留點數
STILL_SPEED = 40                      # 低於此速度 (px/s) 視為「靜止」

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
            print("[資訊] 下載 hand_landmarker.task 模型中 ...")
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
                raise RuntimeError("無法開啟攝影機（請檢查是否被其他程式占用或權限未開）")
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
            if not self.mirror:
                # MediaPipe 假設輸入為鏡像影像；不鏡像時左右手標籤要對調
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

        self._build_style()
        self._build_ui()
        self.after(15, self.loop)

    # ---------------- 介面建立 ----------------
    def _build_style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=FG, font=(FONT_FAMILY, 10))
        s.configure("TFrame", background=BG)
        s.configure("Panel.TFrame", background=PANEL)
        s.configure("TLabel", background=BG, foreground=FG)
        s.configure("Panel.TLabel", background=PANEL, foreground=FG)
        s.configure("Title.TLabel", background=PANEL, foreground=ACCENT,
                    font=(FONT_FAMILY, 12, "bold"))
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
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        # 左：影像
        left = ttk.Frame(root)
        left.grid(row=0, column=0, rowspan=2, sticky="n")
        self.video = tk.Label(left, bg="black", bd=0)
        self.video.pack()
        self.show_frame(np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8))  # 先放黑畫面固定大小
        self.video.bind("<Motion>", lambda e: setattr(self, "mouse", (e.x, e.y)))
        self.video.bind("<Leave>", lambda e: setattr(self, "mouse", None))

        # 控制列
        ctrl = ttk.Frame(left, padding=(0, 8))
        ctrl.pack(fill="x")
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

        # 右上：座標平面
        right = ttk.Frame(root, style="Panel.TFrame", padding=10)
        right.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        ttk.Label(right, text="座標平面（正規化 -1 ~ 1）", style="Title.TLabel").pack(anchor="w")
        self.plane = tk.Canvas(right, width=PLANE_W, height=PLANE_H, bg="#111111",
                               highlightthickness=0)
        self.plane.pack(pady=(6, 0))

        # 右下：數值面板
        info = ttk.Frame(root, style="Panel.TFrame", padding=10)
        info.grid(row=1, column=1, sticky="nsew", padx=(10, 0), pady=(10, 0))
        self.info_vars = {}
        fields = ["像素座標", "正規化座標", "離中心距離", "角度", "所在位置", "移動方向", "速度"]
        for col, hand in enumerate(["Left", "Right"]):
            box = ttk.Frame(info, style="Panel.TFrame")
            box.grid(row=0, column=col, sticky="n", padx=(0, 20))
            tk.Label(box, text=HAND_NAMES[hand], bg=PANEL, fg=HAND_COLORS[hand],
                     font=(FONT_FAMILY, 12, "bold")).grid(row=0, column=0, sticky="w")
            vs = {}
            for r, f in enumerate(fields, start=1):
                ttk.Label(box, text=f + "：", style="Panel.TLabel",
                          foreground=DIM).grid(row=r, column=0, sticky="w")
                v = tk.StringVar(value="—")
                tk.Label(box, textvariable=v, bg=PANEL, fg=FG, width=18, anchor="w",
                         font=("Consolas", 11)).grid(row=r, column=1, sticky="w")
                vs[f] = v
            self.info_vars[hand] = vs

        # 狀態列
        self.status = tk.StringVar(value="啟動攝影機中 ...")
        tk.Label(self, textvariable=self.status, bg="#007acc", fg="white", anchor="w",
                 font=(FONT_FAMILY, 9), padx=8).pack(fill="x", side="bottom")

        self.draw_plane_grid()

    # ---------------- 座標平面 ----------------
    def n2plane(self, nx, ny):
        return (nx + 1) / 2 * PLANE_W, (1 - ny) / 2 * PLANE_H

    def draw_plane_grid(self):
        c = self.plane
        c.delete("grid")
        for v in np.arange(-1, 1.01, 0.25):
            x, _ = self.n2plane(v, 0)
            _, y = self.n2plane(0, v)
            col = "#555555" if abs(v) < 1e-6 else "#262626"
            c.create_line(x, 0, x, PLANE_H, fill=col, tags="grid")
            c.create_line(0, y, PLANE_W, y, fill=col, tags="grid")
        for txt, (nx, ny) in {"I": (0.9, 0.85), "II": (-0.9, 0.85),
                              "III": (-0.9, -0.85), "IV": (0.9, -0.85)}.items():
            c.create_text(*self.n2plane(nx, ny), text=txt, fill="#444444",
                          font=("Consolas", 12, "bold"), tags="grid")
        c.create_text(PLANE_W - 14, PLANE_H / 2 - 10, text="+X", fill=DIM, tags="grid")
        c.create_text(PLANE_W / 2 + 14, 10, text="+Y", fill=DIM, tags="grid")
        c.create_text(PLANE_W / 2 + 18, PLANE_H / 2 + 10, text="(0,0)", fill=DIM,
                      font=("Consolas", 8), tags="grid")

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
            c.create_line(PLANE_W / 2, PLANE_H / 2, x, y, fill=color, dash=(3, 3), tags="dyn")
            c.create_oval(x - 7, y - 7, x + 7, y + 7, outline=color, width=2, tags="dyn")
            c.create_oval(x - 2, y - 2, x + 2, y + 2, fill=color, outline="", tags="dyn")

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
                sx, sy = FRAME_W / DISPLAY_W, FRAME_H / DISPLAY_H
                hands_px["Mock"] = (np.array([self.mouse[0] * sx, self.mouse[1] * sy]), None)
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

        # 消失的手：重置濾波器與速度
        for k in list(self.filters):
            if k not in hands_px:
                self.filters.pop(k)
                self.prev.pop(k, None)

        self.draw_axes(frame)
        results = {}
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

            results[label] = dict(x=x, y=y, nx=nx, ny=ny, speed=speed,
                                  dist=math.hypot(x, y),
                                  ang=math.degrees(math.atan2(y, x)) % 360,
                                  quad=quadrant(x, y),
                                  dir=direction_text(vx, vy, speed))
            self.trails[label].append((nx, ny))
            self.draw_hand(frame, pts, px, py, label, x, y)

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

    def show_frame(self, frame):
        disp = cv2.resize(frame, (DISPLAY_W, DISPLAY_H))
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
            vs["像素座標"].set(f"({r['x']:+6.0f}, {r['y']:+6.0f}) px")
            vs["正規化座標"].set(f"({r['nx']:+.3f}, {r['ny']:+.3f})")
            vs["離中心距離"].set(f"{r['dist']:6.0f} px")
            vs["角度"].set(f"{r['ang']:6.1f}°")
            vs["所在位置"].set(r["quad"])
            vs["移動方向"].set(r["dir"])
            vs["速度"].set(f"{r['speed']:6.0f} px/s")

    # ---------------- 關閉 ----------------
    def on_close(self):
        self.worker.stop()
        self.worker.join(timeout=2.0)   # 等背景執行緒結束並釋放攝影機
        self.destroy()
        print("[資訊] 已停止執行緒、釋放攝影機並關閉視窗")


if __name__ == "__main__":
    App().mainloop()