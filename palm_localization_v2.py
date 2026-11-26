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
MIN_W, MIN_H = 960, 600               # 視窗最小尺寸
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
        fields = ["像素座標", "正規化座標", "離中心距離", "角度", "所在位置", "移動方向", "速度"]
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
            vs["像素座標"].set(f"({r['x']:+.0f}, {r['y']:+.0f}) px")
            vs["正規化座標"].set(f"({r['nx']:+.3f}, {r['ny']:+.3f})")
            vs["離中心距離"].set(f"{r['dist']:.0f} px")
            vs["角度"].set(f"{r['ang']:.1f}°")
            vs["所在位置"].set(r["quad"])
            vs["移動方向"].set(r["dir"])
            vs["速度"].set(f"{r['speed']:.0f} px/s")

    # ---------------- 關閉 ----------------
    def on_close(self):
        self.worker.stop()
        self.worker.join(timeout=2.0)   # 等背景執行緒結束並釋放攝影機
        self.destroy()
        print("已停止執行緒、釋放攝影機並關閉視窗")


if __name__ == "__main__":
    App().mainloop()
