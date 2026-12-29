"""Tkinter 介面。"""
import math
import os
import queue
import shutil
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Linux 中文輸入法會攔截空白鍵，要在匯入 tkinter 之前關掉
if sys.platform.startswith("linux"):
    os.environ["XMODIFIERS"] = "@im=none"

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, simpledialog, ttk
    from PIL import ImageTk
    TK_OK, TK_ERR = True, ""
except Exception as _e:  # noqa: BLE001
    tk = ttk = filedialog = messagebox = simpledialog = ImageTk = None
    TK_OK, TK_ERR = False, str(_e)

from scrub_robot import config
from scrub_robot.config import *
from scrub_robot.common import *
from scrub_robot.voice import surgical_rag
from scrub_robot.voice.pedal import *
from scrub_robot.voice.speaker import *
from scrub_robot.voice.listener import *
from scrub_robot.vision.geometry import *
from scrub_robot.vision.capture import *
from scrub_robot.vision.perception import *
from scrub_robot.arm.sim import *
from scrub_robot.flow.controller import *

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


_TTC_INDEX = {}


def _ttc_index_tc(path):
    """
    Noto Sans CJK 的 .ttc 裡有 JP / KR / SC / TC / HK 好幾種字形，預設第 0 個是日文字形。
    找名稱含「TC」的那一個（找不到就用 0）；結果記起來，不用每次都找
    """
    if path in _TTC_INDEX:
        return _TTC_INDEX[path]
    idx = 0
    if path.lower().endswith(".ttc") and "noto" in path.lower():
        for i in range(10):
            try:
                if " TC" in ImageFont.truetype(path, 12, index=i).getname()[0]:
                    idx = i
                    break
            except Exception:  # noqa: BLE001
                break
    _TTC_INDEX[path] = idx
    return idx


def load_cjk_font(size):
    cands = ["msjhbd.ttc", "msjh.ttc", "mingliu.ttc", "C:/Windows/Fonts/msjh.ttc",
             "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
             "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
             "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
             "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
             "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
             "/System/Library/Fonts/PingFang.ttc", "NotoSansCJK-Regular.ttc", "arial.ttf"]
    for c in cands:
        try:
            return ImageFont.truetype(c, size, index=_ttc_index_tc(c))
        except Exception:  # noqa: BLE001
            continue
    return ImageFont.load_default()


def bgr2rgb(c):
    return c[2], c[1], c[0]


class Tooltip:
    """滑鼠移到元件上 0.3 秒 → 顯示說明小視窗；移開就消失"""

    def __init__(self, widget, text, delay_ms=300, wrap_px=380):
        self.widget, self.text, self.delay, self.wrap = widget, text, delay_ms, wrap_px
        self.tip, self.job = None, None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._toggle, add="+")     # 觸控螢幕沒有滑鼠移入 → 點一下也能看

    def _schedule(self, _e=None):
        self._cancel()
        self.job = self.widget.after(self.delay, self._show)

    def _cancel(self):
        if self.job is not None:
            self.widget.after_cancel(self.job)
            self.job = None

    def _toggle(self, _e=None):
        if self.tip is None:
            self._show()
        else:
            self._hide()

    def _show(self):
        self.job = None
        if self.tip is not None:
            return
        x = self.widget.winfo_rootx() + 12
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 6
        self.tip = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.attributes("-topmost", True)
        tk.Label(tw, text=self.text, justify="left", wraplength=self.wrap, bg="#fffde7", fg="#212121",
                 relief="solid", bd=1, padx=10, pady=8).pack()
        tw.update_idletasks()
        # 靠近螢幕下緣／右緣時改往上、往左放，避免被切掉
        sw, sh = tw.winfo_screenwidth(), tw.winfo_screenheight()
        w, h = tw.winfo_reqwidth(), tw.winfo_reqheight()
        if x + w > sw:
            x = sw - w - 8
        if y + h > sh:
            y = self.widget.winfo_rooty() - h - 6
        tw.wm_geometry(f"+{x}+{y}")

    def _hide(self, _e=None):
        self._cancel()
        if self.tip is not None:
            self.tip.destroy()
            self.tip = None


_TkBase = tk.Tk if TK_OK else object


class App(_TkBase):
    def __init__(self):
        super().__init__()
        self.title("手術器械遞交流程整合系統（腳踏 + 語音 + 掌心 + 器械關鍵點 + 模擬手臂）")
        self.configure(bg=BG)
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.ui_scale = max(0.8, min(1.6, sh / 1080))
        self.minsize(1150, 700)
        self.geometry(f"{int(sw * 0.9)}x{int(sh * 0.88)}+{int(sw * 0.05)}+{int(sh * 0.04)}")
        try:
            if sys.platform == "win32":
                self.state("zoomed")
            elif sys.platform.startswith("linux"):
                self.attributes("-zoomed", True)      # Linux（X11）的最大化寫法
        except tk.TclError:
            pass
        self.fullscreen = False

        self.log_q, self.ui_q = queue.Queue(), queue.Queue()
        self.geo = TableMap(CALIB_IMG_NORM, CALIB_TABLE_MM)
        # 區域編輯：zone_edit = 編輯模式中；zone_drag = 正在拖曳的區域；zone_dirty = 改過但還沒存檔
        self.zone_edit, self.zone_drag, self.zone_dirty = False, None, False
        self.zone_path = ZONES_FILE
        self.builder = PerceptionBuilder()
        self.frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        self.perc = Perception.empty(time.time())
        self.mock_cam = False
        self.cam_fail = False                 # 攝影機失效且沒開 --mock-hand → 顯示錯誤畫面、不提供假的手
        self.mock_yolo_frame = None
        self.mouse, self.mouse_down, self.mock_angle = None, False, 90.0
        self.disp_scale, self.video_area, self.photo = 1.0, (800, 450), None
        self._layout_ready = False
        f28 = load_cjk_font(28)

        def _w(z):
            try:
                return int(f28.getlength(z))
            except Exception:  # noqa: BLE001
                return 28 * len(z)
        self._detail_x = 14 + max(_w(z) for z in STATE_ZH.values()) + 24   # 依最長的狀態名稱決定，位置固定不跳
        self.fonts = {s: load_cjk_font(s) for s in (18, 22, 28, 72)}
        self.rec_phase, self._rec_active, self._release_job = "待命", False, None
        self.last_voice = None
        self.weight_status = "權重：尚未載入"
        self.t_mock_frame = 0.0

        self._build_style()
        self._build_ui()

        self.sound = SoundFX(self.log)
        self.speaker = Speaker(self.log)
        self.arm = SimArm(ARM_HOME)
        if self.arm.is_real and (config.MOCK_HAND or config.MOCK_INST):
            raise SystemExit("[錯誤] 接實體手臂時不能使用 --mock / --mock-hand / --mock-inst（假資料會讓手臂真的動）")
        if RAG_ENABLED and RAG_OK and RAG_USE_LLM:     # v5：開程式就先把 LLM 載入顯示卡，第一次問才不會等很久
            surgical_rag.warmup(log=lambda m: self.log(m, "info"))
        self.flow = FlowController(self.arm, self.speaker, self.sound, self.geo, log=self.log,
                                   voice_log=VoiceLog(new_voice_log_path(), self.log))
        self.pedal = PedalDetector()
        self.chat_pause = ChatPause(self.speaker)
        self.cap = CaptureWorker(CAMERA_INDEX)
        self.cap.mirror = self.mirror_var.get()
        self.cap.start()
        self.cap_reported = False
        self.inst_worker = InstrumentWorker(self._frame_for_yolo, self.log)
        self.inst_worker.start()
        self.voice = VoiceWorker(self._post, self._on_voice_result, self.log)
        self.voice.start()
        self._bind_keys()

        self.log("程式啟動：按住空白鍵 0.6 秒說話、快速按兩下強制鬆手，ESC = 軟體急停", "step")
        self.log("手臂目前為模擬手臂（SimArm）；實體急停按鈕請另外保留", "warn")
        self._load_zones_at_start()
        self.t_prev = time.time()
        self.t_panel = 0.0
        self._last_cfg = {}
        self.after(300, self._auto_load_weight)
        self.after(3000, self._lock_layout)
        self.after(15, self.loop)

    # ---------------------------------------------------------------- 基本
    def fs(self, size):
        return max(8, int(round(size * self.ui_scale)))

    def log(self, msg, tag=None):
        """任何執行緒都可呼叫：放進佇列，主執行緒寫入紀錄"""
        self.log_q.put((time.strftime("%H:%M:%S"), msg, tag))
        print(f"[{time.strftime('%H:%M:%S')}] {msg}")

    def _post(self, func, *args):
        self.ui_q.put((func, args))

    def _drain(self):
        while True:
            try:
                func, args = self.ui_q.get_nowait()
            except queue.Empty:
                break
            try:
                func(*args)
            except Exception as e:  # noqa: BLE001
                self.log(f"UI 更新例外：{e}", "err")
        while not self.log_q.empty():
            ts, msg, tag = self.log_q.get_nowait()
            self.log_box.insert("end", f"[{ts}] {msg}\n", tag)
            self.log_box.see("end")
        if int(self.log_box.index("end-1c").split(".")[0]) > 600:
            self.log_box.delete("1.0", "150.0")

    # ---------------------------------------------------------------- 介面
    def _build_style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=FG, font=(FONT_FAMILY, self.fs(10)))
        s.configure("TFrame", background=BG)
        s.configure("TLabel", background=BG, foreground=FG)
        s.configure("TCheckbutton", background=BG, foreground=FG)
        s.map("TCheckbutton", background=[("active", BG)],
              # clam 主題勾選時畫「X」不直觀 → 勾選＝整格填滿亮色、沒勾＝深灰空格
              indicatorbackground=[("selected", ACCENT), ("!selected", "#3c3c3c")],
              indicatorforeground=[("selected", ACCENT), ("!selected", "#3c3c3c")])
        s.configure("TCheckbutton", indicatorsize=14, upperbordercolor="#9e9e9e", lowerbordercolor="#9e9e9e")
        s.configure("TButton", background="#3c3c3c", foreground=FG, borderwidth=0)
        s.map("TButton", background=[("active", "#505050")])
        s.configure("TCombobox", fieldbackground="#3c3c3c", background="#3c3c3c", foreground=FG, arrowcolor=FG)
        s.configure("Horizontal.TScale", background=BG, troughcolor="#3c3c3c")
        # 唯讀下拉選單（imgsz、播報語速、區域設定）在 clam 主題會變成「白底白字」看不到內容 → 固定深底亮字
        s.map("TCombobox", fieldbackground=[("readonly", "#3c3c3c")], foreground=[("readonly", FG)],
              selectbackground=[("readonly", "#3c3c3c")], selectforeground=[("readonly", FG)])
        # 數字輸入欄（器械信心、平滑）：深底亮字，數值看得清楚
        s.configure("TSpinbox", fieldbackground="#3c3c3c", background="#3c3c3c", foreground=FG,
                    arrowcolor=FG, insertcolor=FG)
        s.map("TSpinbox", fieldbackground=[("readonly", "#3c3c3c")])
        s.configure("Flow.Horizontal.TProgressbar", troughcolor="#2a323d", background="#ffd54f",
                    bordercolor="#2a323d", lightcolor="#ffd54f", darkcolor="#ffd54f")
        self.option_add("*TCombobox*Listbox.background", "#3c3c3c")
        self.option_add("*TCombobox*Listbox.foreground", FG)

    def _card(self, parent, title, color=ACCENT):
        f = tk.LabelFrame(parent, text=f" {title} ", bg=PANEL, fg=color, bd=1, relief="groove",
                          font=(FONT_FAMILY, self.fs(11), "bold"), padx=8, pady=6)
        f.pack(fill="x", pady=(0, 8))
        return f

    def _label(self, parent, var, size=10, color=FG, bold=False, wrap=420, bg=PANEL, lines=None):
        """lines：固定行數。文字長短改變時標籤高度不變，整個面板才不會一直重新排版（避免閃爍、跳動）"""
        lb = tk.Label(parent, textvariable=var, bg=bg, fg=color, anchor="nw", justify="left", wraplength=wrap,
                      font=(FONT_FAMILY, self.fs(size), "bold" if bold else "normal"))
        if lines:
            lb.config(height=lines)
        lb.pack(fill="x")
        return lb

    def _build_ui(self):
        self.status_var = tk.StringVar(value="啟動中 ...")
        tk.Label(self, textvariable=self.status_var, bg="#007acc", fg="white", anchor="w", width=1,
                 font=(FONT_FAMILY, self.fs(9)), padx=8).pack(fill="x", side="bottom")
        root = ttk.Frame(self, padding=8)
        root.pack(fill="both", expand=True)
        root.columnconfigure(0, weight=3)
        root.columnconfigure(1, weight=0)
        root.rowconfigure(0, weight=1)

        # ---- 左：影像 + 控制列 ----
        left = ttk.Frame(root)
        left.grid(row=0, column=0, sticky="nsew")
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        self.video_box = tk.Frame(left, bg="black")
        self.video_box.grid(row=0, column=0, sticky="nsew")
        self.video_box.bind("<Configure>", self._on_video_resize)
        self.video = tk.Label(self.video_box, bg="black", bd=0)
        self.video.place(relx=0.5, rely=0.5, anchor="center")
        self.video.bind("<Motion>", lambda e: setattr(self, "mouse", (e.x, e.y)))
        self.video.bind("<Leave>", lambda e: setattr(self, "mouse", None))
        self.video.bind("<ButtonPress-1>", self._video_press)
        self.video.bind("<B1-Motion>", self._video_drag)
        self.video.bind("<ButtonRelease-1>", self._video_release)

        c1 = ttk.Frame(left, padding=(0, 6))
        c1.grid(row=1, column=0, sticky="ew")
        self.mirror_var = tk.BooleanVar(value=MIRROR_DEFAULT)
        self.side_var = tk.BooleanVar(value=True)
        self.flip_var = tk.BooleanVar(value=False)
        for text, var in (("鏡像", self.mirror_var), ("檢查掌心朝向", self.side_var), ("掌心/手背反轉", self.flip_var)):
            ttk.Checkbutton(c1, text=text, variable=var, takefocus=0).pack(side="left", padx=(0, 8))
        ttk.Label(c1, text="平滑").pack(side="left")
        # 原本是滑桿（看不到數值）→ 改成數字欄位 0.0～1.0，上下箭頭每次 ±0.1
        self.smooth_value = SMOOTH_DEFAULT
        self.smooth_text = tk.StringVar(value=f"{SMOOTH_DEFAULT:.1f}")
        sm_box = ttk.Spinbox(c1, from_=0.0, to=1.0, increment=0.1, format="%.1f",
                             textvariable=self.smooth_text, width=4, takefocus=0, command=self._apply_smooth)
        sm_box.pack(side="left", padx=(4, 0))
        for ev in ("<Return>", "<KP_Enter>"):
            sm_box.bind(ev, lambda e: (self._apply_smooth(), self.focus_set()))
        sm_box.bind("<FocusOut>", lambda e: self._apply_smooth())
        sm_info = ttk.Label(c1, text=" ⓘ", foreground="#4fc3f7", cursor="question_arrow")
        sm_info.pack(side="left", padx=(0, 12))
        Tooltip(sm_info, SMOOTH_HELP)
        self.inst_on = tk.BooleanVar(value=True)
        ttk.Checkbutton(c1, text="器械辨識", variable=self.inst_on, takefocus=0).pack(side="left")
        ttk.Label(c1, text="器械信心").pack(side="left", padx=(8, 2))
        # 原本是滑桿（看不到數值、不好調）→ 改成可直接輸入的數字欄位，旁邊上下箭頭每次 ±0.05
        self.inst_conf_value = YOLO_CONF_DEFAULT
        self.inst_conf = tk.StringVar(value=f"{YOLO_CONF_DEFAULT:.2f}")
        conf_box = ttk.Spinbox(c1, from_=INST_CONF_MIN, to=INST_CONF_MAX, increment=0.05, format="%.2f",
                               textvariable=self.inst_conf, width=5, takefocus=0,
                               command=self._apply_inst_conf)
        conf_box.pack(side="left")
        conf_box.bind("<Return>", lambda e: (self._apply_inst_conf(), self.focus_set()))   # Enter：套用並把焦點還給腳踏
        conf_box.bind("<KP_Enter>", lambda e: (self._apply_inst_conf(), self.focus_set()))
        conf_box.bind("<FocusOut>", lambda e: self._apply_inst_conf())
        info = ttk.Label(c1, text=" ⓘ", foreground="#4fc3f7", cursor="question_arrow")
        info.pack(side="left")
        Tooltip(info, INST_CONF_HELP)
        ttk.Label(c1, text="imgsz").pack(side="left", padx=(8, 2))
        self.inst_imgsz = tk.StringVar(value=YOLO_IMGSZ_DEFAULT)
        ttk.Combobox(c1, textvariable=self.inst_imgsz, values=["640", "960", "1280"], state="readonly",
                     width=5, takefocus=0).pack(side="left")
        ttk.Button(c1, text="選擇權重", command=self.choose_weight, takefocus=0).pack(side="left", padx=8)
        self.fs_btn = ttk.Button(c1, text="全螢幕 (F11)", command=self.toggle_fullscreen, takefocus=0)
        self.fs_btn.pack(side="left")
        # 結束程式：按一下就關閉（先軟體急停讓手臂停下，再釋放攝影機、麥克風）
        tk.Button(c1, text="⏻ 結束程式", command=self.quit_app, bg="#5d4037", fg="white",
                  activebackground="#795548", activeforeground="white", relief="flat",
                  padx=10, takefocus=0, cursor="hand2").pack(side="left", padx=(8, 0))
        # 「結束全螢幕」按鈕：只在全螢幕時出現，固定在影像右上角，一眼就看得到
        self.exit_fs_btn = tk.Button(self.video_box, text="✕ 結束全螢幕", command=self.exit_fullscreen,
                                     bg="#37474f", fg="white", activebackground="#546e7a", activeforeground="white",
                                     relief="flat", padx=12, pady=6, takefocus=0, cursor="hand2")

        # ---- 區域設定（術前校正）----
        c2 = ttk.Frame(left, padding=(0, 0, 0, 4))
        c2.grid(row=2, column=0, sticky="ew")
        ttk.Label(c2, text="區域設定：").pack(side="left")
        self.preset_var = tk.StringVar()
        self.preset_box = ttk.Combobox(c2, textvariable=self.preset_var, state="readonly", width=16, takefocus=0,
                                       postcommand=self._refresh_presets)     # 每次點開都重新讀資料夾
        self.preset_box.pack(side="left")
        self.preset_box.bind("<<ComboboxSelected>>", self._on_preset_selected)
        self.zone_btn = ttk.Button(c2, text="編輯區域", command=self.toggle_zone_edit, takefocus=0)
        self.zone_btn.pack(side="left", padx=(6, 0))
        ttk.Button(c2, text="儲存", command=self.save_zones, takefocus=0).pack(side="left", padx=(6, 0))
        ttk.Button(c2, text="另存新設定…", command=self.save_zones_as, takefocus=0).pack(side="left", padx=(6, 0))
        ttk.Button(c2, text="開啟資料夾外的檔案…", command=self.load_zones_dialog, takefocus=0).pack(side="left", padx=(6, 0))
        ttk.Button(c2, text="還原預設", command=self.reset_zones, takefocus=0).pack(side="left", padx=(6, 0))
        self.zone_file_var = tk.StringVar()
        ttk.Label(c2, textvariable=self.zone_file_var, foreground=DIM).pack(side="left", padx=(10, 0))

        # ---- 右：面板 ----
        right = tk.Frame(root, bg=BG, width=int(470 * self.ui_scale))
        right.grid(row=0, column=1, sticky="ns", padx=(10, 0))
        right.pack_propagate(False)

        f = self._card(right, "流程狀態", "#ffd54f")
        self.state_var, self.detail_var, self.info_var = tk.StringVar(), tk.StringVar(), tk.StringVar()
        self.state_lbl = self._label(f, self.state_var, 15, "#ffd54f", True, lines=1)
        self._label(f, self.detail_var, 10, lines=2)
        self.progress_var = tk.DoubleVar(value=0.0)
        ttk.Progressbar(f, style="Flow.Horizontal.TProgressbar", maximum=1.0,
                        variable=self.progress_var).pack(fill="x", pady=4)
        self._label(f, self.info_var, 9, DIM, lines=4)

        f = self._card(right, "空白鍵 / 語音", "#29b6f6")
        row = tk.Frame(f, bg=PANEL)
        row.pack(fill="x")
        self.pedal_var = tk.StringVar(value="空白鍵：待命")
        self.pedal_lbl = tk.Label(row, textvariable=self.pedal_var, bg="#333", fg="white", width=16,
                                  font=(FONT_FAMILY, self.fs(12), "bold"), pady=4)
        self.pedal_lbl.pack(side="left")
        # 播報語速：術前按「語音測試」聽聽看，太快太慢就換一個；會跟區域一起存進醫師的設定檔
        row = tk.Frame(f, bg=PANEL)
        row.pack(fill="x", pady=(6, 4))
        tk.Label(row, text="播報語速", bg=PANEL, fg=FG, font=(FONT_FAMILY, self.fs(10))).pack(side="left")
        self.rate_var = tk.StringVar(value=rate_label(rate_pct(EDGE_RATE)))
        self.rate_box = ttk.Combobox(row, textvariable=self.rate_var, state="readonly", width=12, takefocus=0,
                                     values=[rate_label(p) for _, p in VOICE_RATE_OPTIONS])
        self.rate_box.pack(side="left", padx=(6, 6))
        self.rate_box.bind("<<ComboboxSelected>>", self._on_rate_selected)
        ttk.Button(row, text="▶ 語音測試", command=self.voice_test, takefocus=0).pack(side="left")
        self.voice_status_var, self.voice_text_var, self.cmd_var = tk.StringVar(), tk.StringVar(value="尚無語音"), tk.StringVar()
        self.voice_status_lbl = self._label(f, self.voice_status_var, 9, DIM, lines=2)
        self.mic_level_var = tk.DoubleVar(value=0.0)
        self.mic_level_txt = tk.StringVar(value="麥克風音量：—")
        self._label(f, self.mic_level_txt, 9, DIM, lines=1)
        ttk.Progressbar(f, style="Flow.Horizontal.TProgressbar", maximum=1.0,
                        variable=self.mic_level_var).pack(fill="x", pady=(0, 4))
        self._label(f, self.voice_text_var, 11, "#e0e0e0", True, lines=1)
        self.cmd_lbl = self._label(f, self.cmd_var, 13, "#a5d6a7", True, lines=1)

        f = self._card(right, "手臂（模擬）", "#ef9a9a")
        self.arm_var = tk.StringVar()
        self._label(f, self.arm_var, 9, FG, lines=2)
        row = tk.Frame(f, bg=PANEL)
        row.pack(fill="x", pady=(4, 0))
        tk.Button(row, text="軟體急停 (ESC)", bg="#b71c1c", fg="white", activebackground="#d32f2f", relief="flat",
                  takefocus=0, command=lambda: self.flow.estop(),
                  font=(FONT_FAMILY, self.fs(10), "bold")).pack(side="left")
        ttk.Button(row, text="解除急停", command=lambda: self.flow.reset_estop(), takefocus=0).pack(side="left", padx=6)
        self.auto_collect_var = tk.BooleanVar(value=NEUTRAL_AUTO_COLLECT)
        ttk.Checkbutton(row, text="自動收中立區", variable=self.auto_collect_var, takefocus=0).pack(side="left")

        f = self._card(right, "紀錄", "#ebcb8b")
        self.log_box = tk.Text(f, bg="#1b2128", fg=FG, height=12, wrap="word", relief="flat",
                               font=(FONT_FAMILY, self.fs(9)), takefocus=0)
        self.log_box.pack(fill="both", expand=True)
        for tag, col in (("step", ACCENT), ("warn", "#ffb74d"), ("err", "#ef5350"), ("ok", "#66bb6a"),
                         ("say", "#ce93d8"), ("voice", "#4dd0e1"), ("state", "#fff59d"), ("info", "#b0bec5")):
            self.log_box.tag_config(tag, foreground=col)
        tk.Label(right, bg=BG, fg=DIM, justify="left", anchor="w", wraplength=int(450 * self.ui_scale),
                 font=(FONT_FAMILY, self.fs(8)),
                 text="按住空白鍵 0.6 秒＝說話、按兩下＝強制鬆手｜ESC＝急停｜F 按住＝模擬拉動器械\n"
                      "Mock 掌心（--mock）：滑鼠＝掌心、按住左鍵＝握住、Q/E 旋轉").pack(fill="x")

    def _bind_keys(self):
        self.bind_all(f"<KeyPress-{PEDAL_KEYSYM}>", self._key_down)
        self.bind_all(f"<KeyRelease-{PEDAL_KEYSYM}>", self._key_up)
        self.bind_all("<Escape>", lambda e: self.flow.estop())
        self.bind_all("<KeyPress-f>", lambda e: None if self._is_entry(e.widget) else setattr(self.arm, "sim_load", 1.0))
        self.bind_all("<KeyRelease-f>", lambda e: setattr(self.arm, "sim_load", 0.0))
        self.bind_all("<KeyPress-q>", lambda e: None if self._is_entry(e.widget) else self._rotate_mock(5))
        self.bind_all("<KeyPress-e>", lambda e: None if self._is_entry(e.widget) else self._rotate_mock(-5))
        self.bind_all("<F11>", lambda e: self.toggle_fullscreen())

    @staticmethod
    def _is_entry(w):
        """
        焦點在「可以打字」的輸入框 → 空白鍵／F／Q／E 留給打字用，不當成快捷鍵。
        注意：ttk.Combobox 是 tk.Entry 的子類別，但唯讀下拉選單（語速、區域設定）不能打字，
        不排除的話，選完選項後焦點停在選單上，空白鍵就會整個失效
        """
        if not isinstance(w, tk.Entry):
            return False
        try:
            return str(w.cget("state")) not in ("readonly", "disabled")
        except tk.TclError:
            return True

    def _video_press(self, e):
        self.focus_set()                       # 把焦點從輸入框移走，空白鍵才會觸發說話
        if self.zone_edit:                     # 編輯區域時，滑鼠是拿來拉框，不是 Mock 掌心
            self._zone_grab(e)
            return
        self.mouse_down = True

    def _video_release(self, e):
        self.mouse_down = False
        self.zone_drag = None

    # ---------------------------------------------------------------- 區域編輯（術前校正）
    def _ev_norm(self, e):
        """滑鼠在影像上的螢幕座標 → 正規化座標 (u, v)"""
        fh, fw = self.frame.shape[:2]
        return e.x / self.disp_scale / fw, e.y / self.disp_scale / fh

    def _zone_grab(self, e):
        """
        判斷抓到哪一區的哪裡：
          靠近邊 → 拉那條邊；靠近角 → 同時拉兩條邊；在區域中間 → 整個區域平移
        相鄰兩區共用一條邊時，以游標所在那一區為準
        """
        u, v = self._ev_norm(e)
        fh, fw = self.frame.shape[:2]
        tu, tv = ZONE_GRAB_PX / self.disp_scale / fw, ZONE_GRAB_PX / self.disp_scale / fh
        best = None                            # (優先順序, 區域, 要拉的邊)
        for name, (x0, y0, x1, y1) in ZONES.items():
            if not (x0 - tu <= u <= x1 + tu and y0 - tv <= v <= y1 + tv):
                continue
            sides = set()                      # 0 = 左 x0、1 = 上 y0、2 = 右 x1、3 = 下 y1
            if abs(u - x0) <= tu:
                sides.add(0)
            elif abs(u - x1) <= tu:
                sides.add(2)
            if abs(v - y0) <= tv:
                sides.add(1)
            elif abs(v - y1) <= tv:
                sides.add(3)
            inside = x0 <= u < x1 and y0 <= v < y1
            prio = 0 if (sides and inside) else (1 if sides else (2 if inside else None))
            if prio is not None and (best is None or prio < best[0]):
                best = (prio, name, sides or "move")
        if best is not None:
            self.zone_drag = dict(name=best[1], sides=best[2], start=ZONES[best[1]], u0=u, v0=v)

    def _video_drag(self, e):
        self.mouse = (e.x, e.y)                # 按住拖曳時 <Motion> 不會觸發，這裡補上
        dr = self.zone_drag
        if not self.zone_edit or dr is None:
            return
        u, v = self._ev_norm(e)
        du, dv = u - dr["u0"], v - dr["v0"]
        x0, y0, x1, y1 = dr["start"]
        m = ZONE_MIN_SIZE
        if dr["sides"] == "move":              # 整區平移：大小不變，不能拖出畫面
            nx0 = min(max(x0 + du, 0.0), 1.0 - (x1 - x0))
            ny0 = min(max(y0 + dv, 0.0), 1.0 - (y1 - y0))
            z = [nx0, ny0, nx0 + (x1 - x0), ny0 + (y1 - y0)]
        else:                                  # 拉邊：不能拉出畫面，也不能小於最小尺寸
            z = [x0, y0, x1, y1]
            if 0 in dr["sides"]:
                z[0] = min(max(x0 + du, 0.0), z[2] - m)
            if 2 in dr["sides"]:
                z[2] = max(min(x1 + du, 1.0), z[0] + m)
            if 1 in dr["sides"]:
                z[1] = min(max(y0 + dv, 0.0), z[3] - m)
            if 3 in dr["sides"]:
                z[3] = max(min(y1 + dv, 1.0), z[1] + m)
        ZONES[dr["name"]] = tuple(round(c, 4) for c in z)
        self.zone_dirty = True

    def _zones_locked(self):
        """不能改區域的原因；可以改回傳 None"""
        if self.flow.state != S.IDLE:
            return f"手臂正在「{STATE_ZH[self.flow.state]}」，請等回到待命再調整區域"
        if ZONE_LOCK_AFTER_PREP and self.flow.ledger.active:
            return "已說「準備手術」，區域已鎖定（術中不可更改；要重設請重新啟動程式）"
        return None

    def toggle_zone_edit(self):
        if not self.zone_edit:
            why = self._zones_locked()
            if why:
                self.log(why, "warn")
                return
            self.zone_edit, self.mouse_down = True, False
            self.zone_btn.config(text="完成編輯")
            self.log("區域編輯：拖曳邊／角調整大小、拖曳中間移動；編輯中空白鍵（叫器械）停用", "step")
            return
        probs = zone_problems(ZONES, self.geo)
        if probs:
            self.log("區域設定有問題，請修正後再完成：" + "；".join(probs), "err")
            return
        self.zone_edit, self.zone_drag = False, None
        self.zone_btn.config(text="編輯區域")
        if self.zone_dirty:
            self.log("區域已套用；按「儲存」才會保留到下次啟動", "info")

    def _apply_zones(self, zones, path, msg):
        ZONES.update(zones)
        rate = read_voice_rate(path)                    # 舊版設定檔沒有語速 → 維持目前語速
        if rate is not None:
            self._set_voice_rate(rate)
            msg += f"｜語速 {rate_label(rate)}"
        self._set_zone_path(path)
        self.zone_dirty = False
        self.log(msg, "ok")

    # ---------------------------------------------------------------- 播報語速 / 語音測試
    def _set_voice_rate(self, pct):
        self.speaker.set_rate(pct)
        self.rate_var.set(rate_label(self.speaker.rate_pct))

    def _on_rate_selected(self, _e=None):
        self.focus_set()                                # 焦點還給主視窗，空白鍵（腳踏）才能馬上用
        m = re.search(r"\(([+-]?\d+)%\)", self.rate_var.get())
        if not m:
            return
        pct = int(m.group(1))
        if pct == self.speaker.rate_pct:
            return
        self._set_voice_rate(pct)
        self.zone_dirty = True                          # 語速也是設定檔的一部分 → 顯示「未儲存」
        self.log(f"播報語速改為 {rate_label(pct)}（按「儲存」才會記進目前的設定檔）", "info")
        self.voice_test()                               # 選完馬上播一次，直接聽差別

    def voice_test(self):
        """播一句包含器械名稱、常用提示的測試語音；只在待命時播，避免和遞交流程的提示搞混"""
        self.focus_set()
        if self.flow.state != S.IDLE:
            self.log(f"手臂正在「{STATE_ZH[self.flow.state]}」，請回到待命再做語音測試", "warn")
            return
        self.speaker.clear()                            # 連按好幾次也只播最後一次
        lang = self.flow.lang
        self.speaker.say(VOICE_TEST_TEXT[lang], lang)
        self.log(f"語音測試（{rate_label(self.speaker.rate_pct)}）：{VOICE_TEST_TEXT[lang]}", "say")

    def _set_zone_path(self, path):
        """記下目前使用的設定檔：下拉選單顯示它的名稱，下次啟動自動載入它"""
        self.zone_path = path
        self.preset_var.set(os.path.splitext(os.path.basename(path))[0])
        try:
            write_last_preset(path)
        except OSError as e:
            self.log(f"無法記錄上次使用的設定檔：{e}", "warn")

    def _refresh_presets(self):
        self.preset_box.config(values=list_zone_presets())

    def _load_zones_at_start(self):
        os.makedirs(ZONES_DIR, exist_ok=True)
        old = os.path.join(HERE, "zones.json")          # 舊版放在程式旁邊的設定檔 → 搬進資料夾
        if os.path.exists(old) and not os.path.exists(ZONES_FILE):
            try:
                shutil.move(old, ZONES_FILE)
                self.log(f"舊的 zones.json 已搬到 {os.path.basename(ZONES_DIR)}/{os.path.basename(ZONES_FILE)}", "info")
            except OSError:
                pass
        self._refresh_presets()
        path = read_last_preset() or (ZONES_FILE if os.path.exists(ZONES_FILE) else None)
        if path is None:
            self.zone_path = ZONES_FILE
            self.preset_var.set("（預設，未存檔）")
            self.log(f"{os.path.basename(ZONES_DIR)} 資料夾還沒有設定檔，使用預設區域", "info")
            return
        try:
            self._apply_zones(load_zones_file(path, self.geo), path,
                              f"已載入區域設定：{os.path.splitext(os.path.basename(path))[0]}")
        except Exception as e:  # noqa: BLE001
            self.zone_path = ZONES_FILE
            self.log(f"區域設定檔「{os.path.basename(path)}」無法使用（{e}）→ 改用預設區域", "err")

    def _on_preset_selected(self, _e=None):
        self.focus_set()
        name = self.preset_var.get()
        cur = os.path.splitext(os.path.basename(self.zone_path))[0]
        why = self._zones_locked()
        if why:
            self.log(why, "warn")
            self.preset_var.set(cur)
            return
        if self.zone_dirty and not messagebox.askyesno(
                "切換區域設定", f"目前的調整還沒儲存，切換到「{name}」會放棄這些調整。要繼續嗎？"):
            self.preset_var.set(cur)
            return
        path = preset_path(name)
        try:
            self._apply_zones(load_zones_file(path, self.geo), path, f"已切換區域設定：{name}")
        except Exception as e:  # noqa: BLE001
            self.preset_var.set(cur)
            self.log(f"區域設定檔「{name}」無法使用：{e}", "err")

    def save_zones(self, path=None):
        path = path or self.zone_path
        probs = zone_problems(ZONES, self.geo)
        if probs:
            self.log("區域設定有問題，沒有存檔：" + "；".join(probs), "err")
            return
        try:
            save_zones_file(path, ZONES, self.speaker.rate_pct)
        except OSError as e:
            self.log(f"區域設定存檔失敗：{e}", "err")
            return
        self._set_zone_path(path)
        self.zone_dirty = False
        self._refresh_presets()
        self.log(f"設定已存檔：{os.path.splitext(os.path.basename(path))[0]}（區域＋語速 {rate_label(self.speaker.rate_pct)}）", "ok")
        h, w = self.frame.shape[:2]          # 存檔時提醒：有器械落在所有區域外面 → 清點會漏算
        out = [d for d in self.perc.insts if zone_of(d.center_px[0] / w, d.center_px[1] / h) == "區外"]
        if out:
            self.log("注意：" + "、".join(inst_label(d.name) for d in out) + " 不在任何區域內，清點時不會算到", "warn")

    def save_zones_as(self):
        """自己取名，存到 zone_presets 資料夾（例如「王醫師」「3號手術室」「王醫師_左手」）"""
        text = simpledialog.askstring("另存新設定", "設定檔名稱（例如：王醫師、3號手術室、王醫師_左手）：", parent=self)
        if text is None:
            return
        name = zone_preset_name(text)
        if not name:
            self.log("名稱是空的，沒有存檔", "warn")
            return
        if name != text.strip():
            self.log(f"名稱含有不能當檔名的字元，改存成「{name}」", "info")
        path = preset_path(name)
        if os.path.exists(path) and not messagebox.askyesno("覆蓋設定檔", f"「{name}」已經存在，要覆蓋嗎？"):
            return
        self.save_zones(path)

    def load_zones_dialog(self):
        why = self._zones_locked()
        if why:
            self.log(why, "warn")
            return
        path = filedialog.askopenfilename(title="開啟區域設定檔", initialdir=ZONES_DIR, filetypes=[("區域設定", "*.json")])
        if not path:
            return
        try:
            self._apply_zones(load_zones_file(path, self.geo), path, f"已載入區域設定：{os.path.basename(path)}")
        except Exception as e:  # noqa: BLE001
            self.log(f"區域設定檔無法使用：{e}", "err")

    def reset_zones(self):
        why = self._zones_locked()
        if why:
            self.log(why, "warn")
            return
        ZONES.update(DEFAULT_ZONES)
        self.zone_dirty = True
        self.log("區域已還原成預設（尚未存檔）", "info")

    def _rotate_mock(self, d):
        if self.mock_cam:
            self.mock_angle = wrap_deg(self.mock_angle + d)

    def toggle_fullscreen(self):
        self.set_fullscreen(not self.fullscreen)

    def exit_fullscreen(self):
        self.set_fullscreen(False)

    def set_fullscreen(self, on):
        self.fullscreen = bool(on)
        self.attributes("-fullscreen", self.fullscreen)
        self.fs_btn.config(text="結束全螢幕 (F11)" if self.fullscreen else "全螢幕 (F11)")
        if self.fullscreen:
            self.exit_fs_btn.place(relx=1.0, rely=0.0, x=-10, y=10, anchor="ne")
            self.exit_fs_btn.lift()
        else:
            self.exit_fs_btn.place_forget()
        self.focus_set()                       # 焦點回到主視窗，空白鍵（腳踏）照常可用

    def _apply_smooth(self):
        """讀取平滑欄位：不是數字 → 恢復上一次的值；超出範圍 → 夾到 0.0～1.0"""
        try:
            v = float(self.smooth_text.get().strip())
        except (ValueError, tk.TclError):
            v = self.smooth_value
        v = round(min(1.0, max(0.0, v)), 2)
        if abs(v - self.smooth_value) > 1e-9:
            self.log(f"掌心平滑：{self.smooth_value:.1f} → {v:.1f}", "info")
        self.smooth_value = v
        self.smooth_text.set(f"{v:.1f}")
        return v

    def _apply_inst_conf(self):
        """讀取器械信心欄位：不是數字 → 恢復上一次的有效值；超出範圍 → 夾到 0.05～0.95"""
        try:
            v = float(self.inst_conf.get().strip())
        except (ValueError, tk.TclError):
            v = self.inst_conf_value
        v = min(INST_CONF_MAX, max(INST_CONF_MIN, v))
        if abs(v - self.inst_conf_value) > 1e-9:
            self.log(f"器械信心門檻：{self.inst_conf_value:.2f} → {v:.2f}", "info")
        self.inst_conf_value = v
        self.inst_conf.set(f"{v:.2f}")
        return v

    # ---------------------------------------------------------------- 腳踏
    def _key_down(self, e):
        if self._is_entry(e.widget):
            return None
        if self._release_job is not None:      # X11 自動重複：放開後馬上又按下 → 當作沒放開
            self.after_cancel(self._release_job)
            self._release_job = None
            return "break"
        self._pedal_press(time.time())
        return "break"

    def _key_up(self, e):
        if self._is_entry(e.widget):
            return None
        t = time.time()
        self._release_job = self.after(PEDAL_AUTOREPEAT_MS, lambda: self._release_confirm(t))
        return "break"

    def _release_confirm(self, t):
        self._release_job = None
        self._pedal_release(t)

    def _pedal_press(self, t):
        self.chat_pause.press()                # 一踩下去聊天就暫停，不要被麥克風錄進去
        for ev in self.pedal.press(t):
            self._on_pedal(ev)

    def _pedal_release(self, t):
        for ev in self.pedal.release(t):
            self._on_pedal(ev)
        self.chat_pause.release()              # 有錄音的話，會等辨識結果出來才恢復聊天

    def _on_pedal(self, ev):
        kind, _ = ev
        if kind == "LONG_START":
            if self.zone_edit:
                self.sound.error()
                self.log("區域編輯中：空白鍵停用，請先按「完成編輯」", "warn")
                return
            if self.flow.state == S.ESTOP:
                self.log("急停中：空白鍵無效", "warn")
                return
            if not self.voice.ready():
                self.sound.error()
                self.rec_phase = "語音未就緒"
                self.after(2000, lambda: setattr(self, "rec_phase", "待命") if self.rec_phase == "語音未就緒" else None)
                self.log(f"語音尚未就緒：{self.voice.status_msg}", "warn")
                return
            self._rec_active = True
            self.rec_phase = "收音中"
            self.sound.ding_up()
            self.voice.start_recording(skip_sec=DING_SEC)
            self.chat_pause.rec_start()
        elif kind == "LONG_END":
            if not self._rec_active:
                return
            self._rec_active = False
            self.rec_phase = "尾音"
            self.voice.stop_recording(REC_TAIL_SEC)
            self.after(int(REC_TAIL_SEC * 1000), self._after_tail)
        elif kind == "DOUBLE_TAP":
            self.log("空白鍵：按兩下", "info")
            self.flow.on_double_tap()
        elif kind == "INVALID":
            self.log("空白鍵按住時間介於點按與長按之間，忽略", "info")

    def _after_tail(self):
        self.sound.ding_down()
        self.rec_phase = "辨識中"

    def _on_voice_result(self, res):
        try:
            self._show_voice_result(res)
        finally:                               # 處理時出錯也要恢復；口令的回覆已經排進去，會比聊天先唸
            self.chat_pause.result()

    def _show_voice_result(self, res):
        self.rec_phase = "待命"
        self.last_voice = res
        if res.get("ok"):
            lang = LANG_NAME.get(res.get("lang"), "")
            self.voice_text_var.set(f"{'[' + lang + '] ' if lang else ''}「{res['text']}」 信心 {res.get('conf', 0) * 100:.0f}%")
        else:
            self.voice_text_var.set(f"辨識失敗：{res.get('reason', '')}")
        self.flow.on_voice(res)
        cmd = self.flow.last_cmd
        if not res.get("ok"):
            self.cmd_var.set("未辨識到語音，請再說一次")
            self.cmd_lbl.config(fg="#ffb74d")
        elif self.flow.last_reject:              # 聽懂了，但信心低於 VOICE_CONF_MIN
            short = "已取消，沒有改拿" if self.flow.voice_outcome.startswith("信心太低：只取消") else "請再說一次"
            self.cmd_var.set(f"信心太低（{res.get('conf', 0) * 100:.0f}%）：{cmd.describe() if cmd else ''}，{short}")
            self.cmd_lbl.config(fg="#ffb74d")
        elif cmd is not None and cmd.kind in ("none", "ambiguous"):
            self.cmd_var.set("未有符合器械" + ("（同時聽到多種器械）" if cmd.kind == "ambiguous" else ""))
            self.cmd_lbl.config(fg="#ef5350")
        elif cmd is not None:
            self.cmd_var.set(f"→ {cmd.describe()}")
            self.cmd_lbl.config(fg="#a5d6a7")

    # ---------------------------------------------------------------- 權重 / 影像
    def _auto_load_weight(self):
        if not ULTRA_OK:
            self._inst_unavailable(f"無法匯入 ultralytics：{ULTRA_ERR}")
            return
        path = os.path.join(HERE, "models", WEIGHT_FILE)
        if os.path.exists(path):
            self.load_weight(path)
        else:
            self._inst_unavailable(f"找不到 {WEIGHT_FILE}（可按「選擇權重」）")

    def _inst_unavailable(self, why):
        """器械模型無法使用：有 --mock-inst 才換假剪刀，否則器械辨識停用（叫器械會說「盤中沒有」，不會動）"""
        if config.MOCK_INST:
            self.log(f"{why} → 器械改用 Mock（--mock-inst）", "warn")
            self._use_inst_mock()
            return
        if self.inst_worker.model is None:
            self.weight_status = "權重：未載入（器械辨識停用）"
        self.log(f"{why} → 器械辨識無法使用，不使用模擬資料。只想測試流程，請加參數：--mock-inst（或 --mock）", "err")

    def choose_weight(self):
        path = filedialog.askopenfilename(title="選擇 YOLO 權重檔", filetypes=[("PyTorch 權重", "*.pt")])
        if path:
            self.load_weight(path)

    def load_weight(self, path):
        if not ULTRA_OK:
            self.log("ultralytics 未安裝，無法載入權重", "err")
            return
        name = os.path.basename(path)
        self.weight_status = f"權重：{name} 載入中…"
        self.log(f"載入器械模型 {name} …", "step")

        def job():
            try:
                m = RealModel(path, self.log)
                self.inst_worker.set_model(m, False)
                self.weight_status = f"權重：{name}"
                self.log(f"器械模型載入完成：{m.names}｜{m.device_desc}", "ok")
                if m.task != "pose":
                    self.log("注意：不是 pose 模型，沒有關鍵點，器械方向無法計算", "warn")
            except Exception as e:  # noqa: BLE001
                self._inst_unavailable(f"器械模型載入失敗：{e}")
        threading.Thread(target=job, daemon=True).start()

    def _use_inst_mock(self):
        self.inst_worker.set_model(MockModel(), True)
        self.weight_status = "權重：Mock（盤裡一把假的旋轉剪刀）"

    def _frame_for_yolo(self):
        return self.mock_yolo_frame if self.mock_cam else self.cap.peek_yolo_frame()

    def _current_instruments(self):
        r = self.inst_worker.get()
        if not self.inst_on.get() or r is None:
            return [], r
        if time.time() - r["done"] > INST_STALE_SEC:
            return [], r
        if not self.mock_cam and r["mirror"] != self.mirror_var.get():
            return [], r
        return r["dets"], r

    def _check_capture(self):
        st = self.cap.status
        if st == "fail" and not (self.mock_cam or self.cam_fail):
            if config.MOCK_HAND:
                self.mock_cam = True
                self.log(f"{self.cap.error} → Mock 掌心（--mock-hand）：滑鼠移動＝掌心、按住左鍵＝握住、Q/E 旋轉", "warn")
                return
            self.cam_fail = True
            if self.cap_reported:              # 執行中斷線：看不到手就不能安全遞交 → 軟體急停，等人處理
                self.log(f"攝影機中途失效（{self.cap.error}）→ 軟體急停；接回攝影機並重新啟動程式", "err")
                self.flow.estop()
            else:
                self.log(f"攝影機無法開啟（{self.cap.error}）→ 不使用模擬資料。"
                         "只想用滑鼠測試流程，請加參數：--mock-hand（或 --mock）", "err")
        elif st == "ok" and not self.cap_reported:
            self.cap_reported = True
            self.log(f"攝影機已開啟；手部偵測：{self.cap.mode}", "ok")
            if self.cap.hand_error:
                self.log(f"MediaPipe 無法使用：{self.cap.hand_error}", "err")

    # ---------------------------------------------------------------- 主迴圈
    def loop(self):
        try:
            self._loop_once()
        except Exception as e:  # noqa: BLE001
            self.log(f"主迴圈例外：{e}", "err")
        self.after(15, self.loop)

    def _loop_once(self):
        now = time.time()
        dt = min(max(now - self.t_prev, 0.0), 0.1)
        self.t_prev = now
        self._drain()
        self._check_capture()
        self.cap.mirror = self.mirror_var.get()
        self.inst_worker.enabled = self.inst_on.get()
        self.inst_worker.conf = self.inst_conf_value      # 只用確認過的值；打字打到一半不會出錯
        self.inst_worker.imgsz = int(self.inst_imgsz.get())
        self.flow.neutral_auto = self.auto_collect_var.get() and not self.zone_edit   # 編輯區域時手臂不自己動

        new = False
        if self.mock_cam:
            if now - self.t_mock_frame >= 1.0 / 30:
                self.t_mock_frame = now
                frame = np.full((FRAME_H, FRAME_W, 3), 40, dtype=np.uint8)
                self.mock_yolo_frame = (frame.copy(), now, False)
                dets, raw = self._current_instruments()
                mp_px = None if (self.mouse is None or self.zone_edit) else (self.mouse[0] / self.disp_scale, self.mouse[1] / self.disp_scale)
                self.perc = self.builder.build_mock(now, FRAME_W, FRAME_H, mp_px, self.mouse_down, self.mock_angle,
                                                    dets, inst_mock=bool(raw and raw.get("mock")))
                self.frame, new = frame, True
        elif self.cam_fail:                      # 沒有影像：黑畫面＋錯誤訊息，感知資料一律清空
            if now - self.t_mock_frame >= 0.2:
                self.t_mock_frame = now
                self.frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
                self.perc = Perception.empty(now)
                new = True
        else:
            data = self.cap.get()
            if data is not None:
                frame, hands, t = data
                h, w = frame.shape[:2]
                dets, raw = self._current_instruments()
                self.perc = self.builder.build(t, w, h, hands, dets, self.cap.mirror, self.flip_var.get(),
                                               self.side_var.get(), self.smooth_value,
                                               inst_mock=bool(raw and raw.get("mock")))
                self.frame, new = frame, True
        perc = self.perc
        if now - perc.t > PERCEPTION_STALE_SEC:
            perc = perc.blind(now)

        for ev in self.pedal.tick(now):
            self._on_pedal(ev)
        self.arm.update(dt)
        self.flow.tick(now, perc)
        if new:
            self._render(perc)
        if now - self.t_panel >= 0.1:            # 面板 10 Hz 更新就夠，不必跟著主迴圈 60 Hz 一直重畫
            self.t_panel = now
            self._update_panel()

    # ---------------------------------------------------------------- 畫面
    def _render(self, perc):
        frame = self.frame.copy()
        h, w = frame.shape[:2]
        texts = []                               # (x, y, 文字, RGB, 字級)
        ov = frame.copy()
        for name, (x0, y0, x1, y1) in ZONES.items():
            cv2.rectangle(ov, (int(x0 * w), int(y0 * h)), (int(x1 * w) - 1, int(y1 * h) - 1), ZONE_COLORS[name], -1)
        frame = cv2.addWeighted(ov, ZONE_FILL_ALPHA, frame, 1.0 - ZONE_FILL_ALPHA, 0)
        hw = ZONE_LINE_W // 2                    # 框線往內縮半個線寬：相鄰兩區的粗框線並排，不會互相蓋掉
        for name, (x0, y0, x1, y1) in ZONES.items():
            cv2.rectangle(frame, (int(x0 * w) + hw, int(y0 * h) + hw), (int(x1 * w) - 1 - hw, int(y1 * h) - 1 - hw),
                          ZONE_COLORS[name], ZONE_LINE_W)
            texts.append((int(x0 * w) + ZONE_LINE_W + 8, int(y0 * h) + ZONE_LINE_W + 4, ZONE_LABELS.get(name, name),
                          bgr2rgb(ZONE_COLORS[name]), 22))

        # 區域編輯模式：四個角與四邊中點畫拉把，設定有問題時用紅字列出
        if self.zone_edit:
            for name, (x0, y0, x1, y1) in ZONES.items():
                col = ZONE_COLORS[name]
                xs, ys = (x0 * w, (x0 + x1) / 2 * w, x1 * w), (y0 * h, (y0 + y1) / 2 * h, y1 * h)
                for i, px in enumerate(xs):
                    for j, py in enumerate(ys):
                        if i == 1 and j == 1:
                            continue
                        p = (int(min(max(px, 8), w - 9)), int(min(max(py, 8), h - 9)))
                        cv2.rectangle(frame, (p[0] - 7, p[1] - 7), (p[0] + 7, p[1] + 7), (255, 255, 255), -1)
                        cv2.rectangle(frame, (p[0] - 7, p[1] - 7), (p[0] + 7, p[1] + 7), col, 2)
                cx, cy = int((x0 + x1) / 2 * w), int((y0 + y1) / 2 * h)
                texts.append((cx - 90, cy - 12, f"{x1 - x0:.0%} × {y1 - y0:.0%}", (255, 255, 255), 22))
            probs = zone_problems(ZONES, self.geo)
            msg = "區域編輯中：拖曳邊／角調整大小、拖曳中間移動"
            texts.append((w // 2 - 260, 70, msg, (255, 235, 59), 22))
            for k, p in enumerate(probs[:4]):
                texts.append((w // 2 - 260, 100 + 28 * k, "！" + p, (255, 82, 82), 22))

        # 器械（程式 B 的畫法）
        for d in perc.insts:
            col = INST_COLORS.get(d.name, (255, 255, 255))
            x1, y1, x2, y2 = map(int, d.box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            for p, c in zip(d.kpts, d.kconf):
                if p[0] == 0 and p[1] == 0:
                    continue
                cv2.circle(frame, (int(p[0]), int(p[1])), 4, col if c > KPT_VIS_TH else (128, 128, 128),
                           -1 if c > KPT_VIS_TH else 1)
            cx, cy = d.center_px
            if d.angle is not None:
                L = 0.5 * max(x2 - x1, y2 - y1)
                dx, dy = math.cos(math.radians(d.angle)) * L, -math.sin(math.radians(d.angle)) * L
                cv2.line(frame, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)), (0, 255, 255), 2)
            cv2.circle(frame, (int(cx), int(cy)), 5, (0, 0, 255), -1)
            texts.append((x1, max(0, y1 - 26), f"{INST_ZH.get(d.name, d.name)} {d.conf:.2f}", bgr2rgb(col), 18))

        # 手（只畫遞交區的手；其他區域的手不畫，畫面比較乾淨）
        for hd in perc.hands:
            col = hex_to_bgr(HAND_COLORS.get(hd.label, "#ffffff"))
            if hd.pts_px is not None:
                for a, b in HAND_EDGES:
                    cv2.line(frame, tuple(map(int, hd.pts_px[a])), tuple(map(int, hd.pts_px[b])), (200, 200, 200), 2)
            if hd.hull_px is not None:
                cv2.polylines(frame, [np.int32(hd.hull_px)], True, col, 1)
            c = (int(hd.center_px[0]), int(hd.center_px[1]))
            ring = (0, 230, 0) if hd.ready else ((0, 220, 255) if all(hd.checks.values()) else (150, 150, 150))
            cv2.circle(frame, c, 5, col, -1)
            cv2.ellipse(frame, c, (24, 24), -90, 0, int(360 * hd.progress), ring, 4)
            L = max(hd.palm_len * 0.9, 60)
            a = math.radians(hd.angle)
            cv2.arrowedLine(frame, c, (int(c[0] + L * math.cos(a)), int(c[1] - L * math.sin(a))), ring, 3, tipLength=0.25)
            g = {"fist": "握拳", "open": "張開"}.get(hd.gesture, "")
            texts.append((c[0] + 28, c[1] + 22, f"{hd.state_text} {g}", bgr2rgb(ring), 18))

        # 手臂（模擬）
        x, y, z, yaw = self.arm.pose()
        ee = np.array(self.geo.mm2px(x, y, w, h))
        base = np.array(self.geo.mm2px(ARM_HOME[0], ARM_HOME[1] - 40, w, h))
        cv2.line(frame, tuple(map(int, base)), tuple(map(int, ee)), (120, 120, 120), 10)
        cv2.circle(frame, tuple(map(int, base)), 14, (90, 90, 90), -1)
        if self.arm.holding:
            u = self.geo.mm_dir_to_px(x, y, yaw, w, h)
            n = np.array([-u[1], u[0]])
            half = INSTR_LEN_MM / 2 * (w / (CALIB_TABLE_MM[1][0] - CALIB_TABLE_MM[0][0]))
            poly = np.int32([ee + half * u + 6 * n, ee - half * u + 6 * n, ee - half * u - 6 * n, ee + half * u - 6 * n])
            cv2.fillPoly(frame, [poly], (180, 220, 255))
            cv2.arrowedLine(frame, tuple(map(int, ee)), tuple(map(int, ee + half * u)), (0, 140, 255), 2, tipLength=0.2)
            texts.append((int(ee[0]) + 18, int(ee[1]) - 40, f"夾著：{INST_ZH.get(self.arm.holding, self.arm.holding)}",
                          (255, 200, 120), 18))
        r = int(8 + max(0.0, z) / 15)
        cv2.circle(frame, tuple(map(int, ee)), r, (0, 165, 255) if self.arm.gripper_closed else (255, 255, 0), 3)
        d = self.geo.mm_dir_to_px(x, y, yaw, w, h)
        cv2.line(frame, tuple(map(int, ee)), tuple(map(int, ee + d * (r + 18))), (255, 255, 255), 2)
        texts.append((int(ee[0]) + r + 6, int(ee[1]) + 4, f"z {z:.0f}", (220, 220, 220), 18))

        # 遞交目標、手把與握住判定
        if self.flow.plan is not None:
            tp = tuple(map(int, self.geo.mm2px(self.flow.plan[0], self.flow.plan[1], w, h)))
            cv2.drawMarker(frame, tp, (255, 0, 255), cv2.MARKER_CROSS, 30, 2)
        gv = self.flow.grip_vis if self.flow.state in (S.INSERT, S.CONFIRM, S.TB_WAIT) else None
        if gv is not None:
            okc = gv["overlap"] >= GRIP_OVERLAP_MIN
            cv2.polylines(frame, [np.int32(gv["poly"])], True, (0, 230, 0) if okc else (0, 0, 255), 2)
            for p, cvd in zip(gv["feats"], gv["covered"]):
                cv2.circle(frame, (int(p[0]), int(p[1])), 7, (0, 230, 0) if cvd else (0, 0, 255), 2)

        # 模擬模式／沒有影像：一直顯示，不會只在紀錄裡出現一行就被忽略
        mocks = [n for n, on in (("滑鼠掌心", self.mock_cam), ("假器械", self.inst_worker.is_mock)) if on]
        if mocks:
            cv2.rectangle(frame, (0, h - 104), (w, h - 64), (0, 110, 230), -1)
            texts.append((14, h - 100, f"！模擬模式（{'、'.join(mocks)}）：畫面上的手／器械不是真的，僅供測試流程",
                          (255, 255, 255), 22))
        if self.cam_fail:
            texts.append((w // 2 - 330, h // 2 - 120, "攝影機無法使用", (255, 82, 82), 72))
            texts.append((w // 2 - 330, h // 2 - 20, "看不到手與器械，手臂不會遞交；只測流程請加 --mock-hand",
                          (255, 255, 255), 22))

        # 底部狀態列
        st = self.flow.status()
        cv2.rectangle(frame, (0, h - 64), (w, h), (25, 25, 25), -1)
        texts.append((14, h - 58, st["zh"], (255, 213, 79), 28))
        texts.append((self._detail_x, h - 50, st["detail"][:60], (230, 230, 230), 18))   # 固定 x，不隨狀態名稱長短左右跳
        if st["big"]:
            texts.append((w // 2 - 60, 60, st["big"], (255, 82, 82), 72))
        if self.flow.state == S.ESTOP:
            red = frame.copy()
            red[:] = (0, 0, 120)
            frame = cv2.addWeighted(red, 0.35, frame, 0.65, 0)
            texts.append((w // 2 - 250, h // 2 - 50, "軟體急停中", (255, 255, 255), 72))

        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        for tx, ty, t, rgb, size in texts:
            draw.text((tx, ty), t, font=self.fonts[size], fill=rgb, stroke_width=2, stroke_fill=(0, 0, 0))
        self._show(img)

    def _lock_layout(self):
        """啟動 3 秒後把視窗大小固定成目前的樣子。
        Tk 視窗預設會跟著內容「想要的大小」自動伸縮（例如狀態列文字變長），鎖住後只有使用者拖曳才會改變"""
        try:
            if not self.fullscreen:
                self.geometry(f"{self.winfo_width()}x{self.winfo_height()}")
        except tk.TclError:
            pass
        self._layout_ready = True

    def _on_video_resize(self, e):
        """影像區大小改變。差不到 8 像素就忽略，避免版面微調時影像跟著一直縮放、跳動"""
        new = (max(e.width, 1), max(e.height, 1))
        old = self.video_area
        if abs(new[0] - old[0]) < 8 and abs(new[1] - old[1]) < 8:
            return
        self.video_area = new
        if self._layout_ready:                   # 啟動後才記錄，方便找出畫面跳動的原因
            self.log(f"影像區大小改變：{old[0]}×{old[1]} → {new[0]}×{new[1]}", "info")

    def _show(self, img):
        fw, fh = img.size
        aw, ah = self.video_area
        self.disp_scale = max(min(aw / fw, ah / fh), 0.05)
        disp = img.resize((max(int(fw * self.disp_scale), 1), max(int(fh * self.disp_scale), 1)), Image.BILINEAR)
        if self.photo is not None and (self.photo.width(), self.photo.height()) == disp.size:
            self.photo.paste(disp)               # 同尺寸直接覆寫像素，不換圖片物件
        else:
            self.photo = ImageTk.PhotoImage(disp)
            self.video.configure(image=self.photo)

    def _setv(self, var, value):
        """內容沒變就不更新：Tk 每次 set 都會重新排版，頻繁更新是畫面閃爍的主因之一"""
        if var.get() != value:
            var.set(value)

    def _cfg(self, widget, key, **kw):
        if self._last_cfg.get(key) != kw:
            self._last_cfg[key] = kw
            widget.config(**kw)

    def _update_panel(self):
        st = self.flow.status()
        self._setv(self.state_var, st["zh"])
        self._setv(self.detail_var, st["detail"])
        self._setv(self.progress_var, round(float(st["progress"]), 2))
        cur = self.flow.cur_spec.zh if self.flow.cur_spec else "—"
        pend = self.flow.pending_spec.zh if self.flow.pending_spec else "—"
        s = self.flow.stats
        self._setv(self.info_var, f"目前器械：{cur}｜排隊：{pend}｜最後播報：{self.flow.last_say}\n"
                          f"交付 {s['handed']}、取消 {s['canceled']}、放中立區 {s['neutral']}、強制鬆手 {s['forced']}、"
                          f"收回 {s['returned']}、自動收 {s['collected']}\n{self.flow.ledger.summary()}")
        pedal = self.rec_phase if self.rec_phase != "待命" else ("按下" if self.pedal.down else "待命")
        self._setv(self.pedal_var, f"空白鍵：{pedal}")
        self._cfg(self.pedal_lbl, "pedal", bg={"收音中": "#2e7d32", "尾音": "#1565c0", "辨識中": "#6a1b9a", "語音未就緒": "#c62828",
                                  "按下": "#f9a825"}.get(pedal, "#333333"))
        self._setv(self.voice_status_var, self.voice.status_msg)
        self._cfg(self.voice_status_lbl, "vstat", fg="#ef5350" if self.voice.status == "fail" else ("#66bb6a" if self.voice.ready() else "#ffb74d"))
        if self.voice.mic_ok:
            lv = self.voice.level_dbfs
            self._setv(self.mic_level_var, round(min(1.0, max(0.0, (lv + 70.0) / 60.0)), 2))     # -70 ~ -10 dBFS 對應 0 ~ 1
            self._setv(self.mic_level_txt, f"麥克風音量：{lv:5.1f} dBFS（說話時應明顯跳動）")
        else:
            self._setv(self.mic_level_var, 0.0)
            self._setv(self.mic_level_txt, "麥克風音量：未開啟")
        x, y, z, yaw = self.arm.pose()
        self._setv(self.arm_var, f"位置 ({x:.0f}, {y:.0f}, {z:.0f}) mm｜yaw {yaw:+.0f}°｜夾爪 "
                         f"{'閉合' if self.arm.gripper_closed else '張開'}｜夾著 {self.arm.holding or '—'}"
                         f"{'｜暫停中' if self.arm.paused else ''}｜佇列 {len(self.arm.queue)}")
        locked = ZONE_LOCK_AFTER_PREP and self.flow.ledger.active
        self._setv(self.zone_file_var, f"{'（未儲存）' if self.zone_dirty else ''}"
                                       f"{'｜編輯中' if self.zone_edit else ''}{'｜術中鎖定' if locked else ''}")
        src = ("Mock 掌心（滑鼠）" if self.mock_cam else
               f"攝影機 {CAMERA_INDEX}（無法使用）" if self.cam_fail else f"攝影機 {CAMERA_INDEX}")
        self._setv(self.status_var, f"影像：{src}｜手 {len(self.perc.hands)} 隻（遞交區）／{len(self.perc.hands_all)} 隻（全部）｜器械 {len(self.perc.insts)} 個｜"
                            f"{self.weight_status}｜{self._device_text()}｜語言：{LANG_NAME[self.flow.lang]}｜語音播報：{self.speaker.engine}")

    def _device_text(self):
        m = self.inst_worker.model
        yolo = getattr(m, "device_desc", "YOLO：Mock") if m is not None else "YOLO：未載入"
        return f"{yolo}｜{self.voice.device_desc}"

    # ---------------------------------------------------------------- 關閉
    def quit_app(self):
        """「結束程式」按鈕：先軟體急停（手臂立即停止），再走跟關閉視窗一樣的收尾流程"""
        try:
            self.flow.estop()
        except Exception:  # noqa: BLE001
            pass
        self.on_close()

    def on_close(self):
        self.cap.stop()
        self.inst_worker.stop()
        self.voice.stop()
        self.speaker.stop()
        self.sound.stop()
        self.cap.join(timeout=2.0)
        self.inst_worker.join(timeout=3.0)
        self.destroy()
        print("已停止執行緒、釋放攝影機並關閉視窗")