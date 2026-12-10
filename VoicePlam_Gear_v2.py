# -*- coding: utf-8 -*-
"""
手術器械遞交流程整合系統（腳踏 + 語音 + 掌心姿態 + 器械關鍵點 + 模擬手臂）
==========================================================================
以兩支既有程式為基礎：
  (A) 手術室器械手勢與語音雙模態辨識系統：faster-whisper 語音、TTS 播報、關鍵字器械對應、握拳判斷
  (B) 掌心姿態 + 手術器械關鍵點整合測試：MediaPipe 掌心/虎口放置向量、One Euro 平滑、穩定判定、
      best_s.pt（YOLO26-pose）器械 10 關鍵點、PCA 器械方向
依流程圖實作：
  叫器械：踩住腳踏 0.6 秒 →「叮↑」收音 → 放開再收 0.3 秒 →「叮↓」→ Whisper + 關鍵字 → 複誦 → 夾取 → 預備點
              （銳器：直接放中立區）；辨識失敗：「嘟嘟」+「請再說一次」
  接器械：到預備點提示 → 相機確認手心朝上在遞交區且穩定 → 移到手上方 → 低速送最後 5 cm
              → 確認握住（手蓋住手把特徵點 + 手與手把重疊 0.5 秒）→「器械交給您」→ 開爪
  取消：踩住說「取消」→「已取消」→ 停止、器械放回原位 → 待命；說「不是，要 XX」→ 取消後直接改拿 XX
  手離開畫面（送進手過程中）：原地暫停、繼續夾著 → 5 秒內回來繼續；超過 5 秒放到中立區
  強制鬆手：腳踏踩兩下 →「即將放手」→ 立即鬆開夾爪
  收器械：(1) 手握器械說「拿走器械」→ 夾住 →「已握緊，請鬆手」→ 上提 → 醫師鬆手 → 送已使用區
              （5 秒沒鬆手 → 鬆爪「請再試一次」）；(2) 醫師放到中立區 → 相機確認放下 → 空檔收到已使用區
  ※ 實體急停按鈕另外保留（硬體直接切斷伺服），本程式的 ESC 只是「軟體急停」

-----------------------------------------------------------------
安裝（已啟用 .venv）：
  Windows 筆電（沒有 GPU）：
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
  Ubuntu 桌機（NVIDIA GPU）：
    pip install torch torchvision                    # 預設就是 CUDA 版
    pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"   # faster-whisper 用 GPU 需要
    sudo apt install python3-tk portaudio19-dev espeak-ng speech-dispatcher alsa-utils fonts-noto-cjk
  共同：
    pip install "ultralytics>=8.4" opencv-python "mediapipe==0.10.21" numpy pillow
    pip install faster-whisper SpeechRecognition pyaudio pyttsx3 edge-tts
  機器人語音（Ubuntu）：sudo apt install mpg123 espeak-ng speech-dispatcher

GPU / CPU：COMPUTE_DEVICE = "auto" 時自動偵測；YOLO 看 PyTorch、Whisper 看 CTranslate2，
           有 GPU 先用 GPU（半精度），載入或推論失敗會自動改回 CPU，狀態列會顯示目前用哪一個。

執行：
    python handover_flow_gui.py              # 開啟 GUI
    python handover_flow_gui.py --selftest   # 不開攝影機／麥克風，只用模擬資料測試整個流程狀態機
    python handover_flow_gui.py --mic-test   # 只測麥克風與 Whisper：列裝置、錄 3 秒、顯示音量與辨識結果

操作：
    空白鍵 = 腳踏（目前還沒有實體踏板，先用空白鍵代替；之後接 USB 踏板改 PEDAL_KEYSYM 即可）
             按住 0.6 秒 → 開始收音；放開 → 結束；快速按兩下 → 強制鬆手
    ESC = 軟體急停；「解除急停」按鈕恢復
    F（按住）= 模擬醫師拉動器械（夾爪負載；GRIP_REQUIRE_FORCE=True 時才會用到）
    Mock 掌心（攝影機打不開時自動切換）：滑鼠移動 = 掌心；按住左鍵 = 手握住／握拳；Q/E 旋轉掌心角度
    語言：自動判斷每句話是中文或英文，機器人用同一種語言回覆（一開始中文；VOICE_LANGUAGE 可固定 "zh" / "en"）
    語音：只接受麥克風說的話（沒有手動輸入）；沒裝 faster-whisper / PyAudio 或麥克風打不開時，
          畫面會用紅字寫出原因，按空白鍵只會「嘟嘟」提示。說的話沒有對應口令 → 顯示「未有符合器械」

手臂：
    目前用 SimArm（模擬手臂，畫在影像上），運動採梯形速度曲線。
    接實體手臂（例如 TM 手臂）時，繼承 ArmBase 實作同樣的方法即可，流程程式不用改。
-----------------------------------------------------------------
"""

# =============================================================================
# 0. 匯入（選用套件失敗時改走 Mock，不讓整支程式掛掉）
# =============================================================================
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import wave
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    print("[錯誤] 缺少 Pillow，請先執行：pip install pillow")
    sys.exit(1)

# Linux 中文輸入法（新酷音／IBus）會攔截空白鍵拿去選字 → 這支程式不經過輸入法
if sys.platform.startswith("linux"):
    os.environ["XMODIFIERS"] = "@im=none"

try:
    import tkinter as tk
    from tkinter import filedialog, ttk
    from PIL import ImageTk
    TK_OK, TK_ERR = True, ""
except Exception as _e:  # noqa: BLE001  （--selftest 不需要 tkinter）
    tk = ttk = filedialog = ImageTk = None
    TK_OK, TK_ERR = False, str(_e)

try:
    from ultralytics import YOLO
    ULTRA_OK, ULTRA_ERR = True, ""
except Exception as _e:  # noqa: BLE001
    YOLO = None
    ULTRA_OK, ULTRA_ERR = False, str(_e)

HERE = os.path.dirname(os.path.abspath(__file__))


def torch_cuda_info():
    """PyTorch（YOLO 用）看得到 GPU 嗎 → (可用, 說明)"""
    try:
        import torch
        if torch.cuda.is_available():
            return True, torch.cuda.get_device_name(0)
        return False, "PyTorch 看不到 CUDA（CPU 版 PyTorch 或沒有 NVIDIA GPU）"
    except Exception as e:  # noqa: BLE001
        return False, f"無法匯入 torch：{e}"


def preload_cuda_libs_for_whisper():
    """
    faster-whisper（CTranslate2）需要 CUDA 12 的 cuBLAS 與 cuDNN 9。
    用 pip 安裝的 nvidia-cublas-cu12 / nvidia-cudnn-cu12 放在 site-packages/nvidia/*/lib，
    系統預設找不到 → 這裡先用 ctypes 以 RTLD_GLOBAL 載入，CTranslate2 之後就能找到。
    回傳 (已載入的檔名清單, 找不到的項目清單)
    """
    if not sys.platform.startswith("linux"):
        return [], []
    import ctypes
    import glob
    import site
    roots = [p for p in sys.path if p and os.path.isdir(p)]
    try:
        roots += site.getsitepackages() + [site.getusersitepackages()]
    except Exception:  # noqa: BLE001
        pass
    wanted = [("cublas", ["libcublasLt.so.12", "libcublas.so.12"]),
              ("cudnn", ["libcudnn.so.9", "libcudnn_ops.so.9", "libcudnn_cnn.so.9"])]
    loaded, missing = [], []
    for pkg, libs in wanted:
        for lib in libs:
            hits = []
            for r in dict.fromkeys(roots):
                hits += glob.glob(os.path.join(r, "nvidia", pkg, "lib", lib))
            if not hits:
                missing.append(lib)
                continue
            try:
                ctypes.CDLL(hits[0], mode=ctypes.RTLD_GLOBAL)
                loaded.append(lib)
            except OSError as e:
                missing.append(f"{lib}（{e}）")
    return loaded, missing


def ct2_cuda_count():
    """faster-whisper 底層的 CTranslate2 看得到幾張 GPU"""
    try:
        import ctranslate2
        return int(ctranslate2.get_cuda_device_count())
    except Exception:  # noqa: BLE001
        return 0


# =============================================================================
# 1. 參數設定（全部集中在這裡，實測時只改這一區）
# =============================================================================
# ---- 1-1 影像 ----
CAMERA_INDEX = 0
FRAME_W, FRAME_H = 1280, 720
MIRROR_DEFAULT = True            # ※ Homography 校正時的鏡像設定必須和執行時相同
MAX_HANDS = 2
PERCEPTION_STALE_SEC = 0.6       # 超過這麼久沒有新影像 → 視為看不到手（避免拿舊畫面當真）

# ---- 1-2 腳踏（叫器械、取消、強制鬆手）----
PEDAL_KEYSYM = "space"           # 目前用空白鍵代替踏板；USB 踏板多半模擬鍵盤按鍵，到時改這裡
PEDAL_LONG_SEC = 0.6             # 踩住超過這個時間 → 開始收音（叫器械、取消、拿走器械）
PEDAL_TAP_MAX_SEC = 0.35         # 一次「點踩」的最長時間
PEDAL_DOUBLE_GAP_SEC = 0.40      # 兩次點踩的間隔上限 → 踩兩下（強制鬆手）
PEDAL_AUTOREPEAT_MS = 40         # 放開後 40 ms 內又按下 → 視為鍵盤自動重複，不算放開

# ---- 1-3 收音與語音辨識 ----
DING_SEC = 0.20                  # 「叮↑」長度：這段聲音不送進辨識，避免把提示音當成語音
REC_TAIL_SEC = 0.30              # 放開腳踏後再多收的尾音
REC_MAX_SEC = 6.0                # 腳踏卡住時的收音上限
REC_MIN_SEC = 0.25               # 太短的錄音直接判失敗
REC_MIN_DBFS = -50.0             # 錄音整體音量低於此值（dBFS）→ 視為沒說話
MIC_DEVICE_INDEX = None          # None = 系統預設麥克風；抓錯裝置時，用 --mic-test 看清單後填編號
WHISPER_MODEL = "small"          # tiny / base / small / medium；也可填本機模型資料夾
COMPUTE_DEVICE = "auto"          # "auto"：有 NVIDIA GPU 就用 GPU，沒有或失敗自動改 CPU；也可強制 "cuda" / "cpu"
WHISPER_BEAM_SIZE = 1
VOICE_LANGUAGE = "auto"          # "auto"：每句話自動判斷中文／英文，機器人跟著切換回覆語言；也可固定 "zh" 或 "en"
START_LANG = "zh"                # 一開始用中文
AUTO_LANGS = ("zh", "en")        # 自動判斷只在這兩種語言之間選（短口令讓 Whisper 自由猜，偶爾會猜成日文、粵語等）
LANG_SWITCH_MARGIN = 0.20        # 中英文機率差距小於此值 → 維持目前語言，避免一句話判斷不清就來回亂跳
LANG_NAME = {"zh": "中文", "en": "English"}
WHISPER_VAD_PARAMS = {"min_speech_duration_ms": 100, "speech_pad_ms": 300}
WHISPER_NO_SPEECH_MAX = 0.6      # 片段 no_speech_prob 高於此值 → 丟掉


@dataclass
class InstSpec:
    """器械定義：語音關鍵字 ↔ YOLO 類別 ↔ 是否銳器"""
    key: str
    zh: str
    keywords: tuple
    yolo: object = None           # best_s.pt 的類別名稱；None = 還沒訓練這個類別（說了也不會動作）
    sharp: bool = False           # 銳器 → 不手遞，直接放中立區
    en: str = ""                  # 英文名稱（機器人用英文回覆時使用）


# 只用完整名稱，不用單字（「剪」「刀」「鑷」「筆」容易誤判）
# 執行條件：語音說的器械 = 相機在「盤」中辨識到的器械，兩者都符合才動作
INSTRUMENTS = [
    InstSpec("scissors", "剪刀", ("手術剪", "剪刀", "scissors", "scissor"), "scissors", en="scissors"),
    InstSpec("pliers", "尖嘴鉗", ("尖嘴鉗", "needle nose pliers", "needle-nose pliers", "pliers", "plier"),
             "needle_nose_pliers", en="needle nose pliers"),
    InstSpec("needle_holder", "持針器", ("持針器", "needle holder", "needle driver"), None, en="needle holder"),
    InstSpec("marker", "麥克筆", ("麥克筆", "記號筆", "marker pen", "marker"), "marker_pen", en="marker pen"),
    InstSpec("scalpel", "手術刀", ("手術刀", "scalpel", "surgical knife"), None, True, en="scalpel"),
    InstSpec("hemostat", "止血鉗", ("止血鉗", "hemostat", "haemostat", "kelly"), None, en="hemostat"),
    InstSpec("forceps", "鑷子", ("鑷子", "forceps", "tweezers"), None, en="forceps"),
]
USER_ALIASES = {}                # 自訂別名，例如 {"小剪": "scissors"}
SPEC_BY_KEY = {s.key: s for s in INSTRUMENTS}
SPEC_BY_YOLO = {s.yolo: s for s in INSTRUMENTS if s.yolo}

CANCEL_WORDS = ("取消", "不要了", "停止", "停下", "cancel", "stop", "never mind")
NEG_WORDS = ("不是", "不對", "不要", "換成", "改拿", "改成", "instead", "change to", "switch to")   # 英文另有 no / not
TAKE_BACK_WORDS = ("拿走", "收走", "收回", "拿回", "take back", "take it", "take away", "take this")
ZH2EN = {s.zh: s.en for s in INSTRUMENTS}
ZH2EN["器械"] = "instrument"

# ---- 1-4 器械關鍵點（沿用程式 B）----
WEIGHT_FILE = "best_s.pt"
YOLO_CONF_DEFAULT = 0.5
YOLO_IMGSZ_DEFAULT = "1280"
KPT_VIS_TH = 0.5
INST_STALE_SEC = 1.5
INST_ZH = {"scissors": "剪刀", "needle_nose_pliers": "尖嘴鉗", "marker_pen": "麥克筆"}
INST_COLORS = {"scissors": (60, 180, 255), "needle_nose_pliers": (80, 220, 120), "marker_pen": (255, 120, 200)}
INST_TIP_KPT = {"scissors": None, "needle_nose_pliers": None, "marker_pen": None}   # 尖端點編號；None = PCA 無頭尾
INSTRUMENT_OFFSETS = {"scissors": 0.0, "needle_nose_pliers": 0.0, "marker_pen": 0.0}  # 目標角 = 手掌角 + 偏移
HANDLE_KPTS = {"scissors": None, "needle_nose_pliers": None, "marker_pen": None}     # 手把關鍵點編號（握住判定用）

# ---- 1-5 掌心（沿用程式 B）----
HUKOU_GAP_RATIO = 0.35
COVER_IDS = [3, 4, 8, 12, 16, 20]
MIN_PALM_LEN = 40
FLAT_RATIO = 0.40
ORTHO_TOL = 25.0
HUKOU_W = 0.5
STABLE_FRAMES = 15
POS_TOL_RATIO = 0.12
ANG_TOL = 8.0
PALM_POLY_IDS = [0, 1, 5, 9, 13, 17]
SMOOTH_DEFAULT = 0.6
TASK_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
                  "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
TASK_MODEL_PATH = os.path.join(HERE, "hand_landmarker.task")

# ---- 1-6 區域（影像正規化座標 x0, y0, x1, y1；俯視相機畫面）----
ZONES = {
    "盤": (0.00, 0.00, 0.25, 1.00),
    "遞交區": (0.25, 0.00, 0.75, 1.00),
    "中立區": (0.75, 0.00, 1.00, 0.50),
    "已使用區": (0.75, 0.50, 1.00, 1.00),
}
ZONE_COLORS = {"盤": (200, 160, 60), "遞交區": (80, 200, 80), "中立區": (60, 180, 230), "已使用區": (150, 150, 150)}  # BGR
HANDOVER_ZONE, TRAY_ZONE, NEUTRAL_ZONE = "遞交區", "盤", "中立區"

# ---- 1-7 影像 ↔ 桌面（手臂）座標：Homography 校正點 ----
# 實測：在桌面貼 4 個標記，記下它們在畫面中的正規化座標，再把手臂移到標記上記下手臂座標 (mm)
CALIB_IMG_NORM = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
CALIB_TABLE_MM = [(0.0, 0.0), (640.0, 0.0), (640.0, 360.0), (0.0, 360.0)]
WORKSPACE_MM = (0.0, 0.0, 640.0, 360.0)       # 手臂可到的 XY 範圍

# ---- 1-8 手臂位置、高度、速度（桌面座標 mm、角度 deg）----
ARM_HOME = (320.0, 20.0, 180.0, 0.0)          # x, y, z, yaw
PREP_POINT_MM = (220.0, 180.0)                # 預備點（遞交區邊緣）
NEUTRAL_DROP_MM = (560.0, 90.0)
USED_DROP_MM = (560.0, 270.0)
Z_SAFE, Z_PICK, Z_DROP = 150.0, 15.0, 25.0
Z_HANDOVER = 90.0                             # 2D 相機沒有深度：假設手掌高度（請保守設定）
Z_PREP = Z_HANDOVER + 50.0
APPROACH_DIR = (0.0, 0.0, -1.0)               # 送進手的方向（預設由上往下）
APPROACH_STANDOFF_MM = 50.0                   # 「最後約 5 cm」
RETREAT_MM = 60.0
TAKEBACK_LIFT_MM = 8.0                        # 拿走器械時上提 5–10 mm
V_FAST, V_PICK, V_SLOW, V_RETREAT = 250.0, 80.0, 25.0, 60.0   # mm/s
A_MAX = 600.0                                 # mm/s²
YAW_SPEED_DPS = 120.0                         # 腕部旋轉 deg/s
GRIPPER_TIME = 0.4                            # 夾爪開合時間 s

# ---- 1-9 流程判定門檻 ----
TRACK_RADIUS_PX = 220          # 追蹤同一隻手的搜尋半徑
REPLAN_MIN_SEC = 0.4           # 重新規劃最短間隔（避免一直改目標）
RETARGET_MM = 30.0             # 手移動超過此距離 → 重新規劃
HAND_LOST_SEC = 0.5            # 連續看不到手多久才算「手離開」
HAND_BACK_SEC = 0.3            # 手回來要連續看到多久
HAND_LOST_TIMEOUT = 5.0        # 手離開畫面 5 秒
GRIP_OVERLAP_MIN = 0.35        # 手凸包 ∩ 手把 / 手把面積（手在不在手把上）
GRIP_FEATURE_MIN = 0.60        # 「蓋住」比例：手把關鍵點被手指遮住，或 5 指尖中至少 3 指收進手把範圍
GRIP_TIP_IDS = (4, 8, 12, 16, 20)
GRIP_TIP_MARGIN_MM = 15.0      # 指尖判定用：手把四周外擴的距離
GRIP_HOLD_SEC = 0.5            # 握住需重疊 0.5 秒
GRIP_DROPOUT_SEC = 0.10        # 短暫失誤容許（偵測閃爍）
GRIP_REMIND_SEC = 8.0
GRIP_REQUIRE_FORCE = False     # True：另外要求夾爪負載（醫師拉一下）
GRIP_FORCE_MIN = 0.5
HANDLE_LEN_MM, HANDLE_W_MM = 80.0, 24.0       # 虛擬手把（夾在夾爪上的器械）尺寸
INSTR_LEN_MM = 140.0                          # 畫面上畫器械用
WAIT_HAND_REMIND_SEC = 10.0
FORCE_RELEASE_DELAY = 0.5      # 強制鬆手：「即將放手」後多久開爪（0 = 立即）
TAKEBACK_SEARCH_PX = 200       # 拿走器械：在手附近找器械的半徑
RELEASE_OVERLAP_MAX = 0.15     # 拿走器械：手與器械重疊低於此值 → 視為鬆手
RELEASE_HOLD_SEC = 0.3
TAKEBACK_RELEASE_TIMEOUT = 5.0
NEUTRAL_AUTO_COLLECT = True    # 空檔自動收中立區
NEUTRAL_STABLE_SEC = 2.0       # 器械在中立區靜止多久才算「放下」
NEUTRAL_STILL_PX = 12.0
NEUTRAL_HAND_CLEAR_PX = 150.0  # 手離器械至少這麼遠
NEUTRAL_MATCH_PX = 80.0
NEUTRAL_COOLDOWN_SEC = 10.0    # 收過的位置冷卻時間（模擬手臂無法真的移走器械時避免重複收）
OFFER_GRACE_SEC = 2.0          # 機器人剛放到中立區的器械，至少保護這麼久
OFFER_GONE_SEC = 1.5           # 該器械連續消失這麼久 → 視為醫師已拿走

# ---- 1-10 機器人說的話 ----
SAY = {
    "repeat": "{name}",
    "not_found": "盤中找不到{name}",
    "not_trained": "{name}尚未訓練影像辨識，無法拿取",
    "arrived": "已抵達，請手心朝上，將放置到您的手中",
    "remind_hand": "請手心朝上，伸到遞交區",
    "out_of_reach": "超出手臂範圍，請把手移近一點",
    "handed": "器械交給您",
    "remind_grip": "請握住器械手把，或按兩下空白鍵強制放手",
    "canceled": "已取消",
    "redirect": "已取消，改拿{name}",
    "nothing": "目前沒有進行中的動作",
    "hand_lost": f"未看到手，{int(HAND_LOST_TIMEOUT)}秒後將把器械放到中立區",
    "placed_neutral": "器械已放置於中立區",
    "sharp_placed": "{name}已放在中立區，請小心取用",
    "force": "即將放手",
    "taking": "正在拿走器械",
    "gripped": "已握緊，請鬆手",
    "retry": "請再試一次",
    "no_hand_tb": "看不到您手上的器械",
    "tb_lost": "看不到手，已停止拿取",
    "say_again": "請再說一次",
    "no_match": "未有符合器械，請再說一次",
    "busy": "目前正在處理{name}，要更換請說，不是，要某某",
    "wait_done": "請等目前動作完成",
    "queued": "好，接著拿{name}",
    "estop_holding": "手上仍有器械，將放到中立區",
}

SAY_EN = {
    "repeat": "{name}",
    "not_found": "I can't find the {name} on the tray",
    "not_trained": "The {name} is not trained for vision yet, so I can't pick it up",
    "arrived": "I'm here. Please hold your palm up, and I'll place it in your hand",
    "remind_hand": "Please hold your palm up in the handover zone",
    "out_of_reach": "Out of reach. Please move your hand closer",
    "handed": "Here you go",
    "remind_grip": "Please grip the handle, or double tap the space bar to release",
    "canceled": "Cancelled",
    "redirect": "Cancelled. Getting the {name} instead",
    "nothing": "Nothing to cancel",
    "hand_lost": f"I can't see your hand. I'll place it in the neutral zone in {int(HAND_LOST_TIMEOUT)} seconds",
    "placed_neutral": "The instrument is in the neutral zone",
    "sharp_placed": "The {name} is in the neutral zone. Please pick it up carefully",
    "force": "Releasing now",
    "taking": "Taking the instrument",
    "gripped": "Got it. Please let go",
    "retry": "Please try again",
    "no_hand_tb": "I can't see the instrument in your hand",
    "tb_lost": "I lost your hand. Stopped taking",
    "say_again": "Please say that again",
    "no_match": "No matching instrument. Please say that again",
    "busy": "I'm handling the {name}. To change, say: no, I want, and the instrument name",
    "wait_done": "Please wait until the current action is done",
    "queued": "OK, the {name} is next",
    "estop_holding": "Still holding an instrument. Placing it in the neutral zone",
}
SAY_BY_LANG = {"zh": SAY, "en": SAY_EN}

# ---- 1-10b 機器人講話方式（語音播報）----
TTS_ENGINE = "auto"          # auto：edge → espeak-ng → spd-say → pyttsx3；也可固定 "edge" / "espeak" / "pyttsx3"
# edge：微軟神經網路語音，台灣國語、自然。每句話第一次需要網路產生，之後存在 tts_cache/ 離線播放
EDGE_VOICE = "zh-TW-HsiaoChenNeural"   # 女聲：zh-TW-HsiaoChenNeural / zh-TW-HsiaoYuNeural；男聲：zh-TW-YunJheNeural
EDGE_VOICE_EN = "en-US-JennyNeural"     # 英文：女聲 en-US-JennyNeural / en-US-AriaNeural；男聲 en-US-GuyNeural
EDGE_RATE = "+10%"           # 語速：-50% ~ +50%（手術室建議稍快）
EDGE_PITCH = "+0Hz"          # 音高：-20Hz 較低沉 ~ +20Hz 較明亮
EDGE_VOLUME = "+0%"          # 音量：-50% ~ +50%
TTS_KEEP_CACHE = False       # False：每句播完就刪掉，不留任何語音檔（每次播報都要連網，約慢 0.5~1 秒）
                             # True ：存在 tts_cache/，同一句第二次起離線秒播
TTS_CACHE_DIR = os.path.join(HERE, "tts_cache")
EDGE_PREWARM_GAP_SEC = 1.5   # 背景預先產生台詞時，每句間隔（太密集容易被限流）
# espeak-ng（離線備援，聲音較機械）
ESPEAK_VOICE = "cmn+f3"      # cmn 普通話；+f1~f5 女聲、+m1~m7 男聲
ESPEAK_VOICE_EN = "en-us+f3"  # 英文
ESPEAK_SPEED = 165           # 每分鐘字數（預設 175）
ESPEAK_PITCH = 50            # 0~99

# ---- 1-11 介面配色 ----
BG, PANEL, FG, DIM, ACCENT = "#1e1e1e", "#252526", "#d4d4d4", "#808080", "#4fc3f7"
HAND_COLORS = {"Left": "#66bb6a", "Right": "#ffa726", "Mock": "#ef5350"}
FONT_FAMILY = "Microsoft JhengHei" if sys.platform == "win32" else "Noto Sans CJK TC"


# =============================================================================
# 2. 共用小工具
# =============================================================================
def wrap_deg(a):
    """角度包到 (-180, 180]"""
    a = (a + 180.0) % 360.0 - 180.0
    return 180.0 if a == -180.0 else a


def circ_mean_deg(angles):
    """圓形平均（避免 179° 與 -179° 平均成 0°）"""
    r = np.radians(angles)
    return math.degrees(math.atan2(np.sin(r).mean(), np.cos(r).mean()))


def zone_of(u, v):
    """正規化座標 (u, v) 屬於哪一區"""
    for name, (x0, y0, x1, y1) in ZONES.items():
        if x0 <= u < x1 and y0 <= v < y1:
            return name
    return "區外"


def in_workspace(x, y):
    x0, y0, x1, y1 = WORKSPACE_MM
    return x0 <= x <= x1 and y0 <= y <= y1


def hex_to_bgr(h):
    h = h.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


def normalize_text(text):
    """比對前統一成小寫、去頭尾空白（英文口令不分大小寫）"""
    return (text or "").lower().strip()


class Persistence:
    """
    「連續成立多久」計時器：條件成立就累計；短暫不成立（≤ grace 秒）不歸零，超過才歸零。
    用來做 0.5 秒握住、0.3 秒鬆手、0.3 秒手回來等時間判定，避免單幀誤判。
    """

    def __init__(self, grace=0.1):
        self.grace = grace
        self.t_start = None
        self.t_last = None

    def reset(self):
        self.t_start = self.t_last = None

    def update(self, cond, t):
        if cond:
            if self.t_start is None:
                self.t_start = t
            self.t_last = t
        elif self.t_start is not None and t - self.t_last > self.grace:
            self.t_start = self.t_last = None
        return 0.0 if self.t_start is None else self.t_last - self.t_start


# =============================================================================
# 3. 影像 ↔ 桌面座標：Homography
# =============================================================================
class TableMap:
    """
    桌面是一個平面 → 影像與桌面之間是 3×3 單應矩陣 H（8 個自由度，4 組對應點即可解）
        s·[x, y, 1]ᵀ = H·[u, v, 1]ᵀ      (u, v) = 正規化影像座標，(x, y) = 桌面 mm
    方向（角度）不能直接套 H，要用「點 + 微小位移」兩點映射後再算 atan2（等同用 H 的 Jacobian）。
    """

    def __init__(self, img_norm, table_mm):
        self.H = cv2.getPerspectiveTransform(np.float32(img_norm), np.float32(table_mm))
        self.Hinv = np.linalg.inv(self.H)

    @staticmethod
    def _apply(H, x, y):
        v = H @ np.array([x, y, 1.0])
        return float(v[0] / v[2]), float(v[1] / v[2])

    def px2mm(self, px, py, w, h):
        return self._apply(self.H, px / w, py / h)

    def mm2px(self, x, y, w, h):
        u, v = self._apply(self.Hinv, x, y)
        return u * w, v * h

    def img_angle_to_mm(self, px, py, ang_yup, w, h, eps=20.0):
        """影像角度（中心座標系：Y 向上、逆時針為正）→ 桌面座標角度 atan2(dy, dx)"""
        a = math.radians(ang_yup)
        x0, y0 = self.px2mm(px, py, w, h)
        x1, y1 = self.px2mm(px + eps * math.cos(a), py - eps * math.sin(a), w, h)
        return math.degrees(math.atan2(y1 - y0, x1 - x0))

    def mm_dir_to_px(self, x, y, yaw, w, h, eps=10.0):
        """桌面上的方向 yaw → 影像像素中的單位向量（y 向下）"""
        p0 = np.array(self.mm2px(x, y, w, h))
        p1 = np.array(self.mm2px(x + eps * math.cos(math.radians(yaw)),
                                 y + eps * math.sin(math.radians(yaw)), w, h))
        d = p1 - p0
        n = float(np.linalg.norm(d))
        return d / n if n > 1e-9 else np.array([1.0, 0.0])


# =============================================================================
# 4. 腳踏事件判定
# =============================================================================
class PedalDetector:
    """
    輸入：去除自動重複後的「按下 / 放開」時間；輸出事件：
      LONG_START：按住滿 PEDAL_LONG_SEC（開始收音）
      LONG_END  ：長按後放開（再收尾音）
      DOUBLE_TAP：兩次點踩（每次 ≤ TAP_MAX，間隔 ≤ DOUBLE_GAP）
    三種時間區間互不重疊：點踩 (0, 0.35]、無效 (0.35, 0.6)、長按 [0.6, ∞)
    """

    def __init__(self):
        self.down = False
        self.t_down = 0.0
        self.long_active = False
        self.last_tap_end = None

    def press(self, t):
        if self.down:
            return []
        self.down, self.t_down = True, t
        return []

    def release(self, t):
        if not self.down:
            return []
        self.down = False
        dur = t - self.t_down
        if self.long_active:
            self.long_active = False
            return [("LONG_END", t)]
        if dur <= PEDAL_TAP_MAX_SEC:
            if self.last_tap_end is not None and self.t_down - self.last_tap_end <= PEDAL_DOUBLE_GAP_SEC:
                self.last_tap_end = None
                return [("DOUBLE_TAP", t)]
            self.last_tap_end = t
            return []
        self.last_tap_end = None          # 0.35~0.6 秒：無效踩踏
        return [("INVALID", t)]

    def tick(self, t):
        if self.down and not self.long_active and t - self.t_down >= PEDAL_LONG_SEC:
            self.long_active = True
            self.last_tap_end = None
            return [("LONG_START", t)]
        return []


# =============================================================================
# 5. 語音口令解析（取消最優先，不經 LLM）
# =============================================================================
@dataclass
class Command:
    kind: str                       # redirect / cancel / take_back / instrument / ambiguous / none
    spec: object = None
    text: str = ""
    reason: str = ""

    def describe(self):
        if self.kind == "instrument":
            return f"器械：{self.spec.zh}"
        if self.kind == "redirect":
            return f"取消並改拿：{self.spec.zh}"
        return {"cancel": "取消", "take_back": "拿走器械"}.get(self.kind, f"無效（{self.reason}）")


def _keyword_table():
    table = []
    for s in INSTRUMENTS:
        for kw in s.keywords:
            table.append((normalize_text(kw), s))
    for kw, key in USER_ALIASES.items():
        if key in SPEC_BY_KEY:
            table.append((normalize_text(kw), SPEC_BY_KEY[key]))
    return table


def match_instruments(norm):
    """找出文字中所有器械關鍵字 → [(start, end, spec)]；被更長關鍵字包住的短關鍵字會被移除"""
    hits = []
    for kw, spec in _keyword_table():
        if not kw:
            continue
        i = norm.find(kw)
        while i >= 0:
            hits.append((i, i + len(kw), spec))
            i = norm.find(kw, i + 1)
    keep = [m for m in hits
            if not any(o[0] <= m[0] and m[1] <= o[1] and (o[1] - o[0]) > (m[1] - m[0]) for o in hits)]
    return sorted(keep, key=lambda m: m[0])


def parse_command(text):
    norm = normalize_text(text)
    if not norm:
        return Command("none", text=text, reason="沒有文字")
    hits = match_instruments(norm)
    specs = []
    for _, _, s in hits:
        if s not in specs:
            specs.append(s)
    if len(specs) >= 3:                               # Whisper 把提示詞整串吐出來的幻覺
        return Command("none", text=text, reason="出現太多器械，疑似辨識幻覺")
    neg = any(w in norm for w in NEG_WORDS) or re.search(r"\b(no|not)\b", norm) is not None
    if neg and specs:                                 # 「不是，要 XX」→ 取最後提到的器械
        last = max(hits, key=lambda m: m[0])[2]
        return Command("redirect", spec=last, text=text)
    if any(w in norm for w in CANCEL_WORDS):
        return Command("cancel", text=text)
    if any(w in norm for w in TAKE_BACK_WORDS):
        return Command("take_back", text=text)
    if len(specs) == 1:
        return Command("instrument", spec=specs[0], text=text)
    if len(specs) > 1:
        return Command("ambiguous", text=text, reason="同時聽到多種器械")
    return Command("none", text=text, reason="沒有對應的口令")


# =============================================================================
# 6. 聲音：提示音（叮↑ / 叮↓ / 嘟嘟）與語音播報 TTS
# =============================================================================
class SoundFX:
    """Windows 用 winsound.Beep；Linux/macOS 產生 wav 交給 aplay/paplay/afplay；都沒有就用終端機響鈴"""
    PATTERNS = {"up": [(880, 80), (1320, 110)],
                "down": [(1320, 80), (880, 110)],
                "error": [(440, 130), (0, 70), (440, 130)]}

    def __init__(self, log=print):
        self.log = log
        self.q = queue.Queue()
        self.player = None
        if not sys.platform.startswith("win"):
            for p in ("aplay", "paplay", "afplay"):
                if shutil.which(p):
                    self.player = p
                    break
        self.cache = {}
        threading.Thread(target=self._worker, daemon=True).start()

    def ding_up(self):
        self.q.put("up")

    def ding_down(self):
        self.q.put("down")

    def error(self):
        self.q.put("error")

    def stop(self):
        self.q.put(None)

    def _worker(self):
        while True:
            name = self.q.get()
            if name is None:
                break
            try:
                self._play(name)
            except Exception as e:  # noqa: BLE001
                self.log(f"提示音播放失敗：{e}", "warn")

    def _play(self, name):
        pat = self.PATTERNS[name]
        if sys.platform.startswith("win"):
            import winsound
            for f, ms in pat:
                if f > 0:
                    winsound.Beep(f, ms)
                else:
                    time.sleep(ms / 1000)
            return
        if self.player:
            path = self.cache.get(name) or self._make_wav(name, pat)
            subprocess.run([self.player, path], timeout=3,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        sys.stdout.write("\a")
        sys.stdout.flush()
        time.sleep(sum(ms for _, ms in pat) / 1000)

    def _make_wav(self, name, pat, sr=16000):
        chunks = []
        for f, ms in pat:
            n = int(sr * ms / 1000)
            t = np.arange(n) / sr
            if f > 0:
                fade = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.005)   # 前後 5 ms 淡入淡出，避免爆音
                chunks.append(0.4 * np.sin(2 * np.pi * f * t) * fade)
            else:
                chunks.append(np.zeros(n))
        data = (np.concatenate(chunks) * 32767).astype(np.int16)
        path = os.path.join(tempfile.gettempdir(), f"handover_{name}.wav")
        with wave.open(path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(data.tobytes())
        self.cache[name] = path
        return path


def _mp3_player():
    """找可以播 mp3 的程式（edge-tts 輸出 mp3）"""
    for cmd in (["mpg123", "-q"], ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"],
                ["mpv", "--no-video", "--really-quiet"], ["cvlc", "--play-and-exit", "--quiet"]):
        if shutil.which(cmd[0]):
            return cmd
    return None


class Speaker:
    """
    背景執行緒依序播報。引擎順序（TTS_ENGINE = "auto"）：
      edge-tts（台灣國語神經網路語音，有快取）→ espeak-ng → spd-say → pyttsx3 / PowerShell
    edge-tts 的每一句都存成 tts_cache/<雜湊>.mp3：同一句話只要產生一次，之後不連網也能播。
    程式啟動時會在背景先把固定台詞全部產生好，第一次講話就不會延遲。
    """
    VOICE_KEYS_ZH = ("zh-tw", "zh_tw", "zh-cn", "chinese", "hanhan", "yating", "zhiwei", "huihui", "cmn", "mandarin")

    def __init__(self, log=print, rate=170):
        self.log = log
        self.rate = rate
        self.busy = False
        self.engine = "未播報過"
        self.lang = "zh"
        self._warned = False
        self._edge_down_until = 0.0
        self._lock = threading.Lock()
        self.player = _mp3_player()
        try:
            import edge_tts  # noqa: F401
            self.edge_ok = True
        except ImportError:
            self.edge_ok = False
        if TTS_ENGINE in ("auto", "edge") and not (self.edge_ok and self.player):
            miss = [x for x, ok in (("pip install edge-tts", self.edge_ok),
                                    ("sudo apt install mpg123", self.player)) if not ok]
            self.log("想要更自然的台灣國語播報：" + "、".join(miss) + "（目前先用 espeak-ng）", "info")
        self._q = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()
        if TTS_KEEP_CACHE and self.edge_ok and self.player and TTS_ENGINE in ("auto", "edge"):
            threading.Thread(target=self._prewarm, daemon=True).start()

    def say(self, text, lang="zh"):
        self._q.put((text, lang))

    def stop(self):
        self._q.put(None)

    # ---------------- 引擎順序 ----------------
    def _engines(self):
        edge = [("edge-tts", self._edge)]
        if sys.platform.startswith("win"):
            rest = [("pyttsx3", self._pyttsx3), ("PowerShell", self._powershell)]
        elif sys.platform.startswith("linux"):
            rest = [("espeak-ng", self._espeak), ("spd-say", self._spd_say), ("pyttsx3", self._pyttsx3)]
        else:
            rest = [("pyttsx3", self._pyttsx3)]
        if TTS_ENGINE == "edge" or TTS_ENGINE == "auto":
            return edge + rest
        if TTS_ENGINE == "espeak":
            return [("espeak-ng", self._espeak), ("spd-say", self._spd_say), ("pyttsx3", self._pyttsx3)]
        if TTS_ENGINE == "pyttsx3":
            return [("pyttsx3", self._pyttsx3)] + [e for e in rest if e[0] != "pyttsx3"]
        return rest

    def _worker(self):
        if sys.platform.startswith("win"):
            try:                              # pyttsx3 (SAPI5) 在子執行緒中需先初始化 COM
                import pythoncom
                pythoncom.CoInitialize()
            except Exception:  # noqa: BLE001
                try:
                    import comtypes
                    comtypes.CoInitialize()
                except Exception:  # noqa: BLE001
                    pass
        while True:
            item = self._q.get()
            if item is None:
                break
            text, self.lang = item
            self.busy = True
            used = None
            for name, fn in self._engines():
                if fn(text):
                    used = name
                    break
            if used is None:
                self.engine = "無（沒有聲音）"
                print(f"[語音播報（無 TTS 引擎）] {text}")
                if not self._warned:
                    self._warned = True
                    hint = ("sudo apt install espeak-ng speech-dispatcher" if sys.platform.startswith("linux")
                            else "pip install pyttsx3")
                    self.log(f"機器人沒有語音：找不到可用的語音引擎 → 請執行 {hint}", "err")
            elif used != self.engine:
                self.engine = used
                self.log(f"語音播報引擎：{used}", "ok")
            self.busy = False

    # ---------------- edge-tts（快取 + 背景預先產生）----------------
    @staticmethod
    def _edge_voice(lang):
        return EDGE_VOICE_EN if lang == "en" else EDGE_VOICE

    @staticmethod
    def _cache_path(text, voice):
        import hashlib
        key = f"{voice}|{EDGE_RATE}|{EDGE_PITCH}|{EDGE_VOLUME}|{text}"
        return os.path.join(TTS_CACHE_DIR, hashlib.md5(key.encode("utf-8")).hexdigest() + ".mp3")

    def _edge_make(self, text, path, voice):
        """產生 mp3（需要網路）；先寫暫存檔再改名，避免播到寫一半的檔案"""
        if time.time() < self._edge_down_until:
            return False
        import asyncio
        import edge_tts
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + f".{threading.get_ident()}.tmp"
        try:
            kw = dict(rate=EDGE_RATE, pitch=EDGE_PITCH, volume=EDGE_VOLUME)
            try:                                  # 新版 edge-tts 有內建重試參數；舊版沒有就用預設
                comm = edge_tts.Communicate(text, voice, max_retries=4, retry_delay=2.0, **kw)
            except TypeError:
                comm = edge_tts.Communicate(text, voice, **kw)
            asyncio.run(asyncio.wait_for(comm.save(tmp), timeout=20))
            if os.path.getsize(tmp) < 500:
                raise RuntimeError("產生的音檔是空的")
            os.replace(tmp, path)
            return True
        except Exception as e:  # noqa: BLE001
            self._edge_down_until = time.time() + 60          # 連不上就 60 秒內不再嘗試，直接用備援
            self.log(f"edge-tts 產生語音失敗（可能沒網路），暫時改用備援引擎：{e}", "warn")
            try:
                os.remove(tmp)
            except OSError:
                pass
            return False

    def _edge(self, text):
        if not (self.edge_ok and self.player):
            return False
        voice = self._edge_voice(self.lang)
        if not TTS_KEEP_CACHE:                    # 不留檔：產生到系統暫存區 → 播放 → 立刻刪除
            import tempfile
            fd, path = tempfile.mkstemp(suffix=".mp3", prefix="handover_tts_")
            os.close(fd)
            try:
                if not self._edge_make(text, path, voice):
                    return False
                r = subprocess.run(self.player + [path], timeout=20,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return r.returncode == 0
            except Exception:  # noqa: BLE001
                return False
            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass
        path = self._cache_path(text, voice)
        if not os.path.exists(path):
            with self._lock:
                if not os.path.exists(path) and not self._edge_make(text, path, voice):
                    return False
        try:
            r = subprocess.run(self.player + [path], timeout=20,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return r.returncode == 0
        except Exception:  # noqa: BLE001
            return False

    def _prewarm(self):
        """把所有固定台詞先產生好（含每個器械名稱），之後播放不用等網路"""
        texts = set()
        for lang, table in SAY_BY_LANG.items():
            voice = self._edge_voice(lang)
            for tpl in table.values():
                if "{name}" in tpl:
                    texts.update((tpl.format(name=sp.en if lang == "en" else sp.zh), voice) for sp in INSTRUMENTS)
                else:
                    texts.add((tpl, voice))
        made = 0
        for t, voice in sorted(texts):
            path = self._cache_path(t, voice)
            if os.path.exists(path):
                continue
            with self._lock:
                if not os.path.exists(path):
                    if not self._edge_make(t, path, voice):
                        return
                    made += 1
            time.sleep(EDGE_PREWARM_GAP_SEC)      # 放慢預先產生的速度，避免被服務端當成大量請求而擋掉
        if made:
            self.log(f"edge-tts 已預先產生 {made} 句台詞（{EDGE_VOICE}／{EDGE_VOICE_EN}，語速 {EDGE_RATE}）", "ok")

    # ---------------- 其他引擎 ----------------
    def _pyttsx3(self, text):
        try:
            import pyttsx3
        except ImportError:
            return False
        try:
            engine = pyttsx3.init()
            keys = ("en-us", "en_us", "english", "zira", "david") if self.lang == "en" else self.VOICE_KEYS_ZH
            for v in engine.getProperty("voices"):
                tag = f"{v.id} {v.name} {getattr(v, 'languages', '')}".lower()
                if any(k in tag for k in keys):
                    engine.setProperty("voice", v.id)
                    break
            engine.setProperty("rate", self.rate)
            engine.say(text)
            engine.runAndWait()
            engine.stop()
            return True
        except Exception as e:  # noqa: BLE001
            self.log(f"pyttsx3 播報失敗：{e}", "warn")
            return False

    def _powershell(self, text):
        if not sys.platform.startswith("win"):
            return False
        import base64
        b64 = base64.b64encode(text.encode("utf-8")).decode("ascii")
        ps = ("Add-Type -AssemblyName System.Speech;"
              "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
              "try { $s.SelectVoiceByHints('NotSet','NotSet',0,[System.Globalization.CultureInfo]'" + ("en-US" if self.lang == "en" else "zh-TW") + "') } catch {};"
              f"$t = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{b64}'));"
              "$s.Speak($t)")
        try:
            subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, timeout=20,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            return True
        except Exception:  # noqa: BLE001
            return False

    def _espeak(self, text):
        exe = shutil.which("espeak-ng") or shutil.which("espeak")
        if not exe:
            return False
        voices = (ESPEAK_VOICE_EN, "en-us", "en") if self.lang == "en" else (ESPEAK_VOICE, "cmn", "zh")  # 新版叫 cmn，舊版叫 zh
        for voice in voices:
            try:
                r = subprocess.run([exe, "-v", voice, "-s", str(ESPEAK_SPEED), "-p", str(ESPEAK_PITCH), text],
                                   timeout=20, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                if r.returncode == 0 and b"not found" not in (r.stderr or b"").lower():
                    return True
            except Exception:  # noqa: BLE001
                return False
        return False

    def _spd_say(self, text):
        exe = shutil.which("spd-say")
        if not exe:
            return False
        try:
            r = subprocess.run([exe, "-w", "-l", "en" if self.lang == "en" else "zh", text], timeout=20,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return r.returncode == 0
        except Exception:  # noqa: BLE001
            return False


# =============================================================================
def pip_hint(pkgs):
    """給出「用目前這個 Python」安裝的指令，避免裝到別的環境"""
    return f'"{sys.executable}" -m pip install {pkgs}'


def import_error_text(name, err, pkgs):
    msg = str(err)
    if "aifc" in msg or "audioop" in msg:          # Python 3.13 移除了這兩個標準模組，舊版 SpeechRecognition 會匯入失敗
        return (f"{name} 版本太舊，不支援 Python {sys.version_info.major}.{sys.version_info.minor}（{msg}）"
                f"→ 執行：{pip_hint('-U SpeechRecognition standard-aifc audioop-lts')}")
    return f"{name} 匯入失敗（{msg}）→ 執行：{pip_hint(pkgs)}"


def open_microphone(sr):
    """開啟麥克風：先試 16 kHz，不支援就用裝置預設取樣率 → (src, mic, 錯誤)"""
    last_err = None
    for rate in (16000, None):
        try:
            kw = {"device_index": MIC_DEVICE_INDEX}
            if rate:
                kw["sample_rate"] = rate
            mic = sr.Microphone(**kw)
            return mic.__enter__(), mic, None
        except AttributeError as e:          # SpeechRecognition 找不到 PyAudio 時會丟 AttributeError
            return None, None, f"找不到 PyAudio → Ubuntu 先 sudo apt install portaudio19-dev，再 {pip_hint('pyaudio')}"
        except Exception as e:  # noqa: BLE001
            last_err = e
    return None, None, last_err


def describe_mic(sr, index):
    try:
        names = sr.Microphone.list_microphone_names()
        if index is not None and 0 <= index < len(names):
            return f"#{index} {names[index]}"
    except Exception:  # noqa: BLE001
        pass
    return "系統預設麥克風"


def run_mic_test():
    """python handover_flow_gui.py --mic-test：列出麥克風 → 錄 3 秒 → 顯示音量 → 用 Whisper 辨識"""
    print("== 1. 套件 ==")
    print(f"  目前 Python：{sys.executable}（{sys.version.split()[0]}）")
    try:
        import speech_recognition as sr
        print("  SpeechRecognition OK")
    except Exception as e:  # noqa: BLE001
        print("  [失敗] " + import_error_text("SpeechRecognition", e, "SpeechRecognition"))
        return False
    try:
        import pyaudio  # noqa: F401
        print("  PyAudio OK")
    except Exception as e:  # noqa: BLE001
        print(f"  [失敗] PyAudio 匯入失敗（{e}）→ Ubuntu 先 sudo apt install portaudio19-dev，再 {pip_hint('pyaudio')}")
        return False
    print("== 2. 麥克風清單（填入 MIC_DEVICE_INDEX 可指定）==")
    try:
        for i, n in enumerate(sr.Microphone.list_microphone_names()):
            print(f"  [{i}] {n}")
    except Exception as e:  # noqa: BLE001
        print(f"  無法列出：{e}")
    print(f"  目前使用：{describe_mic(sr, MIC_DEVICE_INDEX)}")
    src, mic, err = open_microphone(sr)
    if src is None:
        print(f"  [失敗] 麥克風無法開啟：{err}")
        return False
    print("== 3. 錄音 3 秒，請說「剪刀」==")
    frames, t0 = [], time.time()
    while time.time() - t0 < 3.0:
        frames.append(src.stream.read(src.CHUNK))
    mic.__exit__(None, None, None)
    raw = b"".join(frames)
    pcm = sr.AudioData(raw, src.SAMPLE_RATE, src.SAMPLE_WIDTH).get_raw_data(convert_rate=16000, convert_width=2)
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    peak = float(np.abs(x).max()) if x.size else 0.0
    rms_db = 20 * math.log10(float(np.sqrt(np.mean(x * x))) + 1e-12)
    print(f"  整體音量 {rms_db:.1f} dBFS（門檻 {REC_MIN_DBFS}）、峰值 {peak:.3f}")
    if peak < 0.01:
        print("  [失敗] 幾乎沒有聲音：檢查系統設定的輸入裝置／麥克風是否靜音，或改 MIC_DEVICE_INDEX")
    print("== 4. Whisper 辨識 ==")
    logs = []
    vw = VoiceWorker(post=lambda f, *a: f(*a), on_result=lambda r: None, log=lambda m, t=None: logs.append(m))
    vw.model = vw._load_whisper()
    for m in logs:
        print("  " + m)
    if vw.model is None:
        print(f"  [失敗] {vw.status_msg}")
        return False
    vw.rate, vw.width = src.SAMPLE_RATE, src.SAMPLE_WIDTH
    res = vw._recognize(raw, sr)
    print(f"  {vw.device_desc}｜語言：{LANG_NAME.get(res.get('lang'), '—')}｜結果：{res}")
    if res.get("ok"):
        print(f"  口令解析：{parse_command(res['text']).describe()}")
    return True


class VoiceWorker(threading.Thread):
    """
    麥克風一直開著讀取（避免每次開關裝置的延遲），只有「收音中」才把音訊放進緩衝。
    放開腳踏後再收 REC_TAIL_SEC 秒才封口，交給另一條執行緒做 Whisper，收音不會被辨識卡住。
    失敗（沒裝 faster-whisper / 沒有麥克風）→ status = "fail"，GUI 用紅字顯示原因，不提供手動輸入。
    """

    def __init__(self, post, on_result, log=print):
        super().__init__(daemon=True)
        self.post, self.on_result, self.log = post, on_result, log
        self.running = True
        self.status = "loading"
        self.status_msg = "語音模型載入中…"
        self.lock = threading.Lock()
        self._rec = False
        self._buf = []
        self._t0 = 0.0
        self._skip_until = 0.0
        self._stop_at = None
        self.jobs = queue.Queue()
        self.model = None
        self.mic_ok = False
        self.level_dbfs = -120.0          # 即時麥克風音量（給 GUI 音量條，確認麥克風真的有收到聲音）
        self.mic_name = ""
        self.device_desc = "Whisper：未載入"
        self.rate, self.width = 16000, 2
        self.cur_lang = START_LANG if VOICE_LANGUAGE == "auto" else VOICE_LANGUAGE

    def ready(self):
        return self.status == "ready"

    def start_recording(self, skip_sec=0.0):
        with self.lock:
            now = time.time()
            self._buf, self._rec, self._stop_at = [], True, None
            self._t0, self._skip_until = now, now + skip_sec

    def stop_recording(self, tail):
        with self.lock:
            if self._rec and self._stop_at is None:
                self._stop_at = time.time() + tail

    def stop(self):
        self.running = False
        self.jobs.put(None)

    def _to_mock(self, why):
        """語音無法使用（保留函式名稱，內容改為「失敗」狀態）"""
        self.status = "mock"
        self.status = "fail"
        self.status_msg = f"語音無法使用：{why}"
        self.log(f"語音無法使用：{why}", "err")

    def _load_whisper(self):
        try:
            from faster_whisper import WhisperModel
        except Exception as e:  # noqa: BLE001
            self._to_mock(import_error_text("faster-whisper", e, "faster-whisper"))
            return None
        # 自動選擇：有 GPU 先試 cuda + float16，任何一步失敗（缺 cuBLAS/cuDNN 等）就退回 cpu + int8
        if COMPUTE_DEVICE == "cpu":
            plans = [("cpu", "int8")]
        elif COMPUTE_DEVICE == "cuda" or ct2_cuda_count() > 0:
            plans = [("cuda", "float16"), ("cpu", "int8")]
            loaded, missing = preload_cuda_libs_for_whisper()
            if missing:
                hint = pip_hint('nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"')
                self.log("Whisper GPU 缺少函式庫：" + "、".join(missing[:3]) + " → " + hint, "warn")
            elif loaded:
                self.log(f"已載入 Whisper GPU 函式庫：{'、'.join(loaded)}", "info")
        else:
            plans = [("cpu", "int8")]
        last_err = None
        for device, compute in plans:
            try:
                model = self._load_model(WhisperModel, device, compute)
                # 先用 0.5 秒靜音試跑一次：GPU 函式庫缺少時，錯誤常常到第一次辨識才出現
                segs, _ = model.transcribe(np.zeros(8000, dtype=np.float32), language="zh", beam_size=1)
                list(segs)
                self.device_desc = f"Whisper：{device.upper()}（{compute}）"
                self.log(f"Whisper 使用 {device.upper()}（{compute}）", "ok")
                return model
            except Exception as e:  # noqa: BLE001
                last_err = e
                if device == "cuda":
                    self.log(f"Whisper 用 GPU 失敗，自動改用 CPU：{e}", "warn")
        self._to_mock(f"Whisper 載入失敗：{last_err}")
        return None

    def _load_model(self, WhisperModel, device, compute):
        self.status_msg = f"載入 Whisper「{WHISPER_MODEL}」（{device.upper()}）中…"
        try:
            return WhisperModel(WHISPER_MODEL, device=device, compute_type=compute, local_files_only=True)
        except Exception:  # noqa: BLE001
            self.status_msg = f"本機沒有 Whisper「{WHISPER_MODEL}」，下載中（只需一次）…"
            return WhisperModel(WHISPER_MODEL, device=device, compute_type=compute)

    def run(self):
        try:
            import speech_recognition as sr
        except Exception as e:  # noqa: BLE001
            self._to_mock(import_error_text("SpeechRecognition", e, "SpeechRecognition"))
            return
        src, mic, err = open_microphone(sr)
        if src is None:
            self._to_mock(f"麥克風無法開啟：{err}")
            return
        self.mic_ok = True
        self.mic_name = describe_mic(sr, MIC_DEVICE_INDEX)
        self.rate, self.width, chunk = src.SAMPLE_RATE, src.SAMPLE_WIDTH, src.CHUNK
        self.log(f"麥克風已開啟：{self.mic_name}（{self.rate} Hz）", "ok")

        def load():                        # Whisper 在背景載入，載入期間麥克風音量條照常更新
            self.model = self._load_whisper()
            if self.model is not None:
                threading.Thread(target=self._transcribe_loop, args=(sr,), daemon=True).start()
                self.status = "ready"
                self.status_msg = f"麥克風待命：{self.mic_name}｜{self.device_desc}｜{self.rate} Hz"
        threading.Thread(target=load, daemon=True).start()
        try:
            while self.running:
                data = src.stream.read(chunk)
                now = time.time()
                x = np.frombuffer(data, dtype=np.int16 if self.width == 2 else np.int32).astype(np.float32)
                x /= 32768.0 if self.width == 2 else 2147483648.0
                lv = 20.0 * math.log10(float(np.sqrt(np.mean(x * x))) + 1e-9) if x.size else -120.0
                self.level_dbfs = max(lv, self.level_dbfs - 3.0)     # 峰值保持、緩慢下降，比較好讀
                with self.lock:
                    if self._rec and now >= self._skip_until:
                        self._buf.append(data)
                    if self._rec and self._stop_at is None and now - self._t0 > REC_MAX_SEC:
                        self._stop_at = now
                        self.log("超過最長收音時間，自動結束收音", "warn")
                    if self._rec and self._stop_at is not None and now >= self._stop_at:
                        self.jobs.put(b"".join(self._buf))
                        self._buf, self._rec, self._stop_at = [], False, None
        except Exception as e:  # noqa: BLE001
            if self.running:
                self._to_mock(f"麥克風讀取失敗：{e}")
        finally:
            self.mic_ok = False
            try:
                mic.__exit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass

    def _transcribe_loop(self, sr):
        while self.running:
            raw = self.jobs.get()
            if raw is None:
                break
            try:
                res = self._recognize(raw, sr)
            except Exception as e:  # noqa: BLE001
                res = dict(ok=False, text="", conf=0.0, reason=f"辨識例外：{e}")
            self.post(self.on_result, res)

    def _recognize(self, raw, sr):
        dur = len(raw) / float(self.rate * self.width)
        if dur < REC_MIN_SEC:
            return dict(ok=False, text="", conf=0.0, reason=f"收音太短（{dur:.2f} 秒）", dur=dur)
        pcm = sr.AudioData(raw, self.rate, self.width).get_raw_data(convert_rate=16000, convert_width=2)
        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
        dbfs = 20.0 * math.log10(rms + 1e-12)
        if dbfs < REC_MIN_DBFS:
            return dict(ok=False, text="", conf=0.0, reason=f"音量太小（{dbfs:.0f} dBFS）", dbfs=dbfs, dur=dur)
        lang, p_zh = self._pick_lang(x)
        if lang == "en":
            prompt = "Surgical commands: " + ", ".join(s.en for s in INSTRUMENTS) + ", cancel, no I want, take back."
        else:
            prompt = "手術室口令：" + "、".join(s.zh for s in INSTRUMENTS) + "、取消、不是，要、拿走器械。"
        segments, _ = self.model.transcribe(
            x, language=lang, beam_size=WHISPER_BEAM_SIZE,
            initial_prompt=prompt, vad_filter=True, vad_parameters=WHISPER_VAD_PARAMS,
            condition_on_previous_text=False)
        texts, logprobs = [], []
        for seg in segments:
            if seg.no_speech_prob > WHISPER_NO_SPEECH_MAX:
                continue
            texts.append(seg.text)
            logprobs.append(seg.avg_logprob)
        text = "".join(texts).strip()
        if not text:
            return dict(ok=False, text="", conf=0.0, reason="沒有辨識到語音", dbfs=dbfs, dur=dur)
        conf = math.exp(sum(logprobs) / len(logprobs))      # 平均 log 機率 → 幾何平均機率
        self.cur_lang = lang
        return dict(ok=True, text=text, conf=conf, dbfs=dbfs, dur=dur, lang=lang, p_zh=p_zh)

    def _pick_lang(self, x):
        """
        判斷這句話是中文還是英文 → (語言, 中文所佔比例)
        只取 Whisper 對 zh、en 的機率重新正規化：p_zh' = p_zh / (p_zh + p_en)
        |p_zh' - p_en'| < LANG_SWITCH_MARGIN → 判斷不清，維持目前語言（遲滯，避免來回跳）
        transcribe 回傳的 info 在讀取片段前就算好了，不讀片段 → 只多跑一次語言偵測
        """
        if VOICE_LANGUAGE != "auto":
            return VOICE_LANGUAGE, None
        try:
            _, info = self.model.transcribe(x, language=None, beam_size=1, vad_filter=True,
                                            vad_parameters=WHISPER_VAD_PARAMS)
            probs = dict(getattr(info, "all_language_probs", None) or [])
            if not probs:
                probs = {info.language: info.language_probability}
        except Exception as e:  # noqa: BLE001
            self.log(f"語言判斷失敗，沿用{LANG_NAME[self.cur_lang]}：{e}", "warn")
            return self.cur_lang, None
        pz = probs.get("zh", 0.0) + probs.get("yue", 0.0)     # 粵語也算中文
        pe = probs.get("en", 0.0)
        tot = pz + pe
        if tot < 1e-6:
            return self.cur_lang, None
        pz /= tot
        new = "zh" if pz >= 0.5 else "en"
        if new != self.cur_lang and abs(2 * pz - 1) < LANG_SWITCH_MARGIN:
            return self.cur_lang, pz
        return new, pz


# =============================================================================
# 8. 掌心演算法（沿用程式 B）
# =============================================================================
def to_center(px, py, w, h):
    """影像像素座標 → 中心座標系 (X 右正、Y 上正) 與正規化座標"""
    cx, cy = w / 2.0, h / 2.0
    x, y = px - cx, cy - py
    return x, y, x / cx, y / cy


def palm_center_polygon(pts):
    """掌心多邊形面積中心（鞋帶公式）；手側立面積趨近 0 時退回平均"""
    poly = np.array([pts[i] for i in PALM_POLY_IDS], dtype=float)
    x, y = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y1 - x1 * y
    area = cross.sum() / 2.0
    if abs(area) < 1e-3:
        return poly.mean(axis=0)
    return np.array([((x + x1) * cross).sum() / (6 * area), ((y + y1) * cross).sum() / (6 * area)])


def check_hukou(p, palm_len):
    """虎口是否張開、掌心是否被手指蓋住 → (可放置, 原因)"""
    gap = float(np.linalg.norm(p[4] - p[5])) / (palm_len + 1e-6)
    if gap < HUKOU_GAP_RATIO:
        return False, "虎口閉合"
    poly = p[PALM_POLY_IDS].reshape(-1, 1, 2).astype(np.float32)
    for i in COVER_IDS:
        if cv2.pointPolygonTest(poly, (float(p[i][0]), float(p[i][1])), False) > 0:
            return False, "手指蓋住掌心"
    return True, "OK"


def analyze_palm(pts, label, mirror, flip_side=False, check_side=True, center=None):
    """手掌姿態：放置向量（掌心→虎口）、角度、各項檢查（沿用程式 B）"""
    p = np.asarray(pts, dtype=float)
    wrist = p[0]
    main_img = p[[5, 9, 13, 17]].mean(axis=0) - wrist
    vec_img = p[5] - p[17]
    palm_len = float(np.linalg.norm(main_img))
    width = float(np.linalg.norm(vec_img))
    main = np.array([main_img[0], -main_img[1]])
    vec = np.array([vec_img[0], -vec_img[1]])
    hukou = (1.0 - HUKOU_W) * p[2] + HUKOU_W * p[5]
    dir_img = hukou - (np.asarray(center, dtype=float) if center is not None else p[[0, 5, 9, 13, 17]].mean(axis=0))
    dvec = np.array([dir_img[0], -dir_img[1]])
    dn = float(np.linalg.norm(dvec))
    unit = dvec / dn if dn > 1e-6 else np.array([1.0, 0.0])
    cos_a = float(np.dot(main, vec) / (palm_len * width + 1e-6))
    ortho_dev = abs(math.degrees(math.acos(np.clip(cos_a, -1.0, 1.0))) - 90.0)
    ratio = width / (palm_len + 1e-6)
    open_ok, open_reason = check_hukou(p, palm_len)
    a, b = p[5] - wrist, p[17] - wrist
    cross = a[0] * b[1] - a[1] * b[0]
    expected = -1.0 if label == "Right" else 1.0
    if mirror:
        expected = -expected
    if flip_side:
        expected = -expected
    palm_side = (cross * expected > 0) if check_side else True
    checks = {"size": palm_len >= MIN_PALM_LEN, "open": open_ok, "palm_side": bool(palm_side),
              "flat": ratio >= FLAT_RATIO, "ortho": ortho_dev <= ORTHO_TOL}
    return dict(unit=unit, palm_len=palm_len, checks=checks, open_reason=open_reason,
                hukou=(float(hukou[0]), float(hukou[1])))


class OneEuro:
    """One Euro Filter：靜止時平滑、快速移動時低延遲（沿用程式 B）"""

    def __init__(self, min_cutoff=1.0, beta=0.01, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev, self.dx_prev, self.t_prev = None, 0.0, None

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
        a = self._alpha(self.min_cutoff + self.beta * abs(dx_hat), dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


class PointFilter:
    def __init__(self, min_cutoff):
        self.fx, self.fy = OneEuro(min_cutoff), OneEuro(min_cutoff)

    def set_cutoff(self, c):
        self.fx.min_cutoff = self.fy.min_cutoff = c

    def __call__(self, p, t):
        return np.array([self.fx(p[0], t), self.fy(p[1], t)])


class PalmStabilizer:
    """最近 STABLE_FRAMES 幀的位置與角度都在容許範圍內 → stable（沿用程式 B）"""

    def __init__(self):
        self.hist = deque(maxlen=STABLE_FRAMES)

    def update(self, center, angle, palm_len, valid):
        if not valid:
            self.hist.clear()
            return 0.0, False
        self.hist.append((float(center[0]), float(center[1]), float(angle)))
        arr = np.array(self.hist)
        pos_dev = np.linalg.norm(arr[:, :2] - arr[:, :2].mean(axis=0), axis=1).max()
        mean_ang = circ_mean_deg(arr[:, 2])
        ang_dev = max(abs(wrap_deg(a - mean_ang)) for a in arr[:, 2])
        if pos_dev > max(POS_TOL_RATIO * palm_len, 3.0) or ang_dev > ANG_TOL:
            last = self.hist[-1]
            self.hist.clear()
            self.hist.append(last)
        n = len(self.hist)
        return n / STABLE_FRAMES, n == STABLE_FRAMES


def _angle3(a, b, c):
    """以 b 為頂點的 3D 夾角（度）"""
    ba, bc = a - b, c - b
    m = np.linalg.norm(ba) * np.linalg.norm(bc)
    if m < 1e-6:
        return 0.0
    return math.degrees(math.acos(float(np.clip(np.dot(ba, bc) / m, -1.0, 1.0))))


def classify_grip_gesture(p3):
    """
    握拳 / 張開（沿用程式 A 的四指彎曲判斷）
    p3：21×3 像素尺度座標 (x·W, y·H, z·W)。至少 3 指彎曲 → "fist"；至少 3 指伸直 → "open"
    """
    wrist = p3[0]
    scale = max(float(np.linalg.norm((p3[9] - wrist)[:2])), 1e-4)
    extended = curled = 0
    for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
        ang = _angle3(p3[mcp], p3[pip], p3[tip])
        d_tip = float(np.linalg.norm((p3[tip] - wrist)[:2])) / scale
        d_pip = float(np.linalg.norm((p3[pip] - wrist)[:2])) / scale
        if ang > 150 and d_tip > d_pip * 1.15:
            extended += 1
        if ang < 120 or d_tip < d_pip * 1.05:
            curled += 1
    if curled >= 3:
        return "fist"
    if extended >= 3:
        return "open"
    return None


# =============================================================================
# 9. 器械關鍵點（沿用程式 B）
# =============================================================================
def analyze_instrument(det, w, h):
    """器械中心（可見關鍵點平均）與方向（PCA 主軸，或中心→尖端）"""
    kpts, kconf = det["kpts"], det["kconf"]
    vis = kconf > KPT_VIS_TH
    good = kpts[vis] if len(kpts) else np.zeros((0, 2))
    det["n_vis"] = int(vis.sum()) if len(kpts) else 0
    dir_img = None
    if len(good) >= 2:
        c_img = good.mean(axis=0)
        _, _, vt = np.linalg.svd(good - c_img)
        dir_img = vt[0]
    else:
        x1, y1, x2, y2 = det["box"]
        c_img = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])
    det["has_head"] = False
    tip = INST_TIP_KPT.get(det["name"])
    if tip is not None and tip < len(kpts) and kconf[tip] > KPT_VIS_TH:
        v = kpts[tip] - c_img
        n = float(np.linalg.norm(v))
        if n > 1.0:
            dir_img, det["has_head"] = v / n, True
    det["center_img"] = c_img
    det["dir_img"] = dir_img
    det["angle"] = None if dir_img is None else math.degrees(math.atan2(-dir_img[1], dir_img[0]))
    return det


class RealModel:
    """YOLO 權重；裝置自動選擇：PyTorch 看得到 GPU → cuda:0，推論失敗就永久改回 CPU"""

    def __init__(self, path, log=print):
        self.model = YOLO(path)
        self.names = self.model.names
        self.task = getattr(self.model, "task", "?")
        self.log = log
        ok, info = torch_cuda_info()
        use_gpu = COMPUTE_DEVICE != "cpu" and ok
        self.device = 0 if use_gpu else "cpu"
        self.device_desc = f"YOLO：GPU（{info}）" if use_gpu else "YOLO：CPU"
        if COMPUTE_DEVICE != "cpu" and not ok:
            self.log(f"YOLO 使用 CPU：{info}", "info")

    def run(self, frame, conf, imgsz):
        try:
            res = self.model.predict(frame, imgsz=imgsz, conf=conf, verbose=False, device=self.device)[0]
        except Exception as e:  # noqa: BLE001
            if self.device == "cpu":
                raise
            self.log(f"YOLO 用 GPU 推論失敗，自動改用 CPU：{e}", "warn")
            self.device, self.device_desc = "cpu", "YOLO：CPU（GPU 失敗後改用）"
            res = self.model.predict(frame, imgsz=imgsz, conf=conf, verbose=False, device="cpu")[0]
        dets = []
        n = 0 if res.boxes is None else len(res.boxes)
        if n:
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            if res.keypoints is not None:
                kxy = res.keypoints.xy.cpu().numpy()
                kc = res.keypoints.conf
                kc = kc.cpu().numpy() if kc is not None else np.ones(kxy.shape[:2])
            else:
                kxy, kc = np.zeros((n, 0, 2)), np.zeros((n, 0))
            for i in range(n):
                dets.append({"name": self.names[int(clss[i])], "conf": float(confs[i]),
                             "box": boxes[i].tolist(), "kpts": kxy[i], "kconf": kc[i]})
        return dets, dict(res.speed)


class MockModel:
    """沒有 ultralytics 或權重時：在「盤」裡產生一把慢慢旋轉的假剪刀（只用來確認流程）"""
    task = "pose(mock)"
    names = {0: "scissors"}

    def run(self, frame, conf, imgsz):
        time.sleep(0.05)
        h, w = frame.shape[:2]
        cx, cy = w * 0.12, h * 0.45
        ang = (time.time() * 0.3) % math.pi
        d = np.array([math.cos(ang), math.sin(ang)])
        pts = np.array([[cx, cy] + d * (i - 4.5) * 14 for i in range(10)])
        det = {"name": "scissors", "conf": 0.95, "box": [cx - 75, cy - 75, cx + 75, cy + 75],
               "kpts": pts, "kconf": np.ones(10) * 0.9}
        return [det], {"preprocess": 0.0, "inference": 50.0, "postprocess": 0.0}


class HandDetector:
    """MediaPipe 手部 21 點（solutions / Tasks API 自動切換）；回傳 (左右手, 21 個 (x, y, z) 正規化座標)"""

    def __init__(self):
        import mediapipe as mp
        self.mp = mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self.hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=MAX_HANDS,
                                                  model_complexity=1, min_detection_confidence=0.8,
                                                  min_tracking_confidence=0.7)
            self.mode = "solutions"
            return
        if not os.path.exists(TASK_MODEL_PATH):
            print("下載 hand_landmarker.task 模型中 ...")
            urllib.request.urlretrieve(TASK_MODEL_URL, TASK_MODEL_PATH)
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        with open(TASK_MODEL_PATH, "rb") as f:
            buf = f.read()
        opts = vision.HandLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_buffer=buf),
                                            running_mode=vision.RunningMode.VIDEO, num_hands=MAX_HANDS,
                                            min_hand_detection_confidence=0.6, min_tracking_confidence=0.5)
        self.landmarker = vision.HandLandmarker.create_from_options(opts)
        self.t0, self.last_ts, self.mode = time.time(), -1, "tasks"

    def detect(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        out = []
        if self.mode == "solutions":
            res = self.hands.process(rgb)
            if res.multi_hand_landmarks:
                for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                    out.append((hd.classification[0].label, [(p.x, p.y, p.z) for p in lm.landmark]))
        else:
            ts = max(int((time.time() - self.t0) * 1000), self.last_ts + 1)
            self.last_ts = ts
            res = self.landmarker.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ts)
            for lm, hd in zip(res.hand_landmarks, res.handedness):
                out.append((hd[0].category_name, [(p.x, p.y, p.z) for p in lm]))
        return out

    def close(self):
        try:
            (self.hands if self.mode == "solutions" else self.landmarker).close()
        except Exception:  # noqa: BLE001
            pass


class CaptureWorker(threading.Thread):
    """背景執行緒 1：讀攝影機 → 鏡像 → MediaPipe（沿用程式 B）"""

    def __init__(self, source=CAMERA_INDEX):
        super().__init__(daemon=True)
        self.source = source
        self.running = True
        self.mirror = MIRROR_DEFAULT
        self.status, self.error, self.hand_error, self.mode = "starting", "", "", ""
        self.lock = threading.Lock()
        self.latest = None
        self.yolo_frame = None
        self.cap = None
        self.detector = None

    def run(self):
        try:
            backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
            self.cap = cv2.VideoCapture(self.source, backend)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
            if not (self.cap.isOpened() and self.cap.read()[0]):
                raise RuntimeError("無法開啟攝影機")
        except Exception as e:  # noqa: BLE001
            self.error, self.status = str(e), "fail"
            self._release()
            return
        try:
            self.detector = HandDetector()
            self.mode = self.detector.mode
        except Exception as e:  # noqa: BLE001
            self.detector, self.mode, self.hand_error = None, "無（手部偵測關閉）", str(e)
        self.status = "ok"
        fail = 0
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                fail += 1
                if fail > 60:
                    self.error, self.status = "影像連續讀取失敗", "fail"
                    break
                time.sleep(0.02)
                continue
            fail = 0
            mirror = self.mirror
            if mirror:
                frame = cv2.flip(frame, 1)
            hands = self.detector.detect(frame) if self.detector is not None else []
            if mirror:      # 鏡像後 MediaPipe 的左右手會相反 → 對調標籤（程式 B 實測）
                swap = {"Left": "Right", "Right": "Left"}
                hands = [(swap.get(l, l), pts) for l, pts in hands]
            now = time.time()
            with self.lock:
                self.yolo_frame = (frame.copy(), now, mirror)
                self.latest = (frame, hands, now)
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


class InstrumentWorker(threading.Thread):
    """背景執行緒 2：YOLO 只處理最新一幀，跟不上就跳幀（沿用程式 B）"""

    def __init__(self, frame_source, log):
        super().__init__(daemon=True)
        self.frame_source, self.log = frame_source, log
        self.running, self.enabled = True, True
        self.model, self.is_mock = None, False
        self.conf, self.imgsz = YOLO_CONF_DEFAULT, int(YOLO_IMGSZ_DEFAULT)
        self.lock = threading.Lock()
        self.latest = None

    def set_model(self, model, is_mock):
        with self.lock:
            self.model, self.is_mock, self.latest = model, is_mock, None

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
            with self.lock:
                if model is self.model:
                    self.latest = dict(dets=dets, ts=ts, mirror=mirror, speed=speed,
                                       total_ms=(time.time() - t0) * 1000, done=time.time(), mock=self.is_mock)

    def get(self):
        with self.lock:
            return self.latest

    def stop(self):
        self.running = False


# =============================================================================
# 10. 感知快照：每一幀把「手」與「器械」整理成流程控制看得懂的資料
# =============================================================================
@dataclass
class HandObs:
    label: str
    center_px: np.ndarray            # 平滑後掌心（影像像素）
    pts_px: object                   # 21×2 或 None（Mock）
    hull_px: object                  # 手的凸包 N×2（float32）
    palm_len: float
    angle: float                     # 掌心→虎口 角度（中心座標系：Y 向上，逆時針為正）
    checks: dict
    open_reason: str
    stable: bool
    progress: float
    ready: bool                      # 檢查全過且穩定
    gesture: object                  # "fist" / "open" / None
    zone: str
    hukou_px: object = None

    @property
    def state_text(self):
        c = self.checks
        if not c.get("size", True):
            return "手太遠"
        if not c.get("open", True):
            return "請張開虎口" if self.open_reason == "虎口閉合" else "手指蓋住掌心"
        if not c.get("palm_side", True):
            return "看到手背，請手心朝上"
        if not c.get("flat", True):
            return "手掌側立"
        if not c.get("ortho", True):
            return "偵測不穩"
        if not self.stable:
            return f"穩定中 {int(self.progress * 100)}%"
        return "可放置"


@dataclass
class InstObs:
    name: str                        # YOLO 類別
    spec: object                     # InstSpec 或 None
    conf: float
    center_px: np.ndarray
    angle: object                    # 中心座標系角度（Y 向上）或 None
    has_head: bool
    kpts: np.ndarray
    kconf: np.ndarray
    box: list
    zone: str
    n_vis: int = 0


@dataclass
class Perception:
    t: float
    w: int
    h: int
    hands: list = field(default_factory=list)
    insts: list = field(default_factory=list)
    inst_mock: bool = False
    hand_mock: bool = False

    @classmethod
    def empty(cls, t, w=FRAME_W, h=FRAME_H):
        return cls(t=t, w=w, h=h)

    def blind(self, t):
        """影像停住時：保留尺寸，手與器械清空"""
        return Perception(t=t, w=self.w, h=self.h, inst_mock=self.inst_mock, hand_mock=self.hand_mock)


def inst_obs_from_det(d, w, h):
    c = np.asarray(d["center_img"], dtype=float)
    return InstObs(name=d["name"], spec=SPEC_BY_YOLO.get(d["name"]), conf=float(d["conf"]), center_px=c,
                   angle=d["angle"], has_head=bool(d["has_head"]), kpts=np.asarray(d["kpts"]),
                   kconf=np.asarray(d["kconf"]), box=list(d["box"]), zone=zone_of(c[0] / w, c[1] / h),
                   n_vis=int(d.get("n_vis", 0)))


def circle_poly(c, r, n=24):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], axis=1).astype(np.float32)


class PerceptionBuilder:
    """每隻手各自保留 One Euro 濾波與穩定判定（手消失就重置）"""

    def __init__(self):
        self.filters, self.ang_filters, self.stabs = {}, {}, {}

    def _forget_missing(self, labels):
        for d in (self.filters, self.ang_filters, self.stabs):
            for k in list(d):
                if k not in labels:
                    d.pop(k)

    def build(self, t, w, h, hands_raw, dets, mirror, flip_side=False, check_side=True,
              smooth=SMOOTH_DEFAULT, inst_mock=False):
        cutoff = 5.0 - 4.7 * smooth
        self._forget_missing({l for l, _ in hands_raw})
        hands = []
        for label, lms in hands_raw:
            pts = [(x * w, y * h) for x, y, _ in lms]
            p3 = np.array([(x * w, y * h, z * w) for x, y, z in lms], dtype=float)
            raw_c = palm_center_polygon(pts)
            f = self.filters.setdefault(label, PointFilter(cutoff))
            f.set_cutoff(cutoff)
            c = f(raw_c, t)
            pa = analyze_palm(pts, label, mirror, flip_side, check_side, center=raw_c)
            af = self.ang_filters.setdefault(label, PointFilter(cutoff))
            af.set_cutoff(cutoff)
            u = af(pa["unit"], t)                 # 濾 (cos, sin)，避免 ±180° 跳動
            n = float(np.linalg.norm(u))
            u = u / n if n > 1e-6 else pa["unit"]
            angle = math.degrees(math.atan2(u[1], u[0]))
            valid = all(pa["checks"].values())
            progress, stable = self.stabs.setdefault(label, PalmStabilizer()).update(c, angle, pa["palm_len"], valid)
            hull = cv2.convexHull(np.float32(pts)).reshape(-1, 2)
            hands.append(HandObs(label=label, center_px=np.asarray(c, dtype=float), pts_px=np.asarray(pts),
                                 hull_px=hull, palm_len=pa["palm_len"], angle=angle, checks=pa["checks"],
                                 open_reason=pa["open_reason"], stable=stable, progress=progress,
                                 ready=bool(valid and stable), gesture=classify_grip_gesture(p3),
                                 zone=zone_of(c[0] / w, c[1] / h), hukou_px=pa["hukou"]))
        insts = [inst_obs_from_det(d, w, h) for d in dets]
        return Perception(t=t, w=w, h=h, hands=hands, insts=insts, inst_mock=inst_mock)

    def build_mock(self, t, w, h, mouse_px, pressed, angle, dets, inst_mock=False):
        """攝影機打不開：滑鼠 = 掌心；按住左鍵 = 手握住（凸包變大、手勢 fist）"""
        hands = []
        if mouse_px is None:
            self._forget_missing(set())
        else:
            c = np.asarray(mouse_px, dtype=float)
            progress, stable = self.stabs.setdefault("Mock", PalmStabilizer()).update(c, angle, 120.0, True)
            checks = {k: True for k in ("size", "open", "palm_side", "flat", "ortho")}
            hands.append(HandObs(label="Mock", center_px=c, pts_px=None,
                                 hull_px=circle_poly(c, 80.0 if pressed else 18.0), palm_len=120.0, angle=angle,
                                 checks=checks, open_reason="OK", stable=stable, progress=progress,
                                 ready=stable, gesture="fist" if pressed else "open", zone=zone_of(c[0] / w, c[1] / h)))
        insts = [inst_obs_from_det(d, w, h) for d in dets]
        return Perception(t=t, w=w, h=h, hands=hands, insts=insts, inst_mock=inst_mock, hand_mock=True)


# =============================================================================
# 11. 手臂：介面 ArmBase + 模擬手臂 SimArm（梯形速度曲線）
# =============================================================================
def trapezoid_time(L, v, a):
    """距離 L、最高速 v、加速度 a 的梯形（或三角形）速度曲線總時間"""
    if L <= 1e-9:
        return 0.0
    if L >= v * v / a:                 # 能加速到 v：加速 v/a + 等速 + 減速 v/a
        return L / v + v / a
    return 2.0 * math.sqrt(L / a)      # 三角形：還沒到 v 就要減速


def trapezoid_dist(t, L, v, a):
    """梯形速度曲線在時間 t 走過的距離"""
    if L <= 1e-9:
        return 0.0
    if L < v * v / a:                  # 三角形
        ta = math.sqrt(L / a)
        if t <= ta:
            return 0.5 * a * t * t
        t2 = min(t, 2 * ta) - ta
        return 0.5 * a * ta * ta + a * ta * t2 - 0.5 * a * t2 * t2
    ta = v / a
    tc = L / v - v / a
    da = 0.5 * a * ta * ta
    if t <= ta:
        return 0.5 * a * t * t
    if t <= ta + tc:
        return da + v * (t - ta)
    t3 = min(t, 2 * ta + tc) - ta - tc
    return da + v * tc + v * t3 - 0.5 * a * t3 * t3


class ArmBase:
    """
    手臂介面（流程只呼叫這些方法）。所有動作都是「排進佇列、非阻塞」，
    流程用 is_idle() 判斷一串動作是否做完。接 TM 手臂時繼承這個類別實作即可。
    """
    holding = None               # 夾爪上的器械名稱（夾爪真的關上後才設定）
    gripper_closed = False

    def move_to(self, x, y, z, yaw=None, speed=V_FAST):
        raise NotImplementedError

    def set_gripper(self, close, obj=None):
        raise NotImplementedError

    def wait(self, sec):
        raise NotImplementedError

    def stop(self):
        """清空佇列並停下（也會解除 pause）"""
        raise NotImplementedError

    def pause(self):
        raise NotImplementedError

    def resume(self):
        raise NotImplementedError

    def is_idle(self):
        raise NotImplementedError

    def pose(self):
        """回傳 (x, y, z, yaw)：桌面座標 mm、deg"""
        raise NotImplementedError

    def gripper_load(self):
        """夾爪負載 0~1；沒有感測器回傳 None"""
        return None

    def update(self, dt):
        """GUI 每幀呼叫；實體手臂若有自己的執行緒可以不做事"""


class SimArm(ArmBase):
    """模擬手臂：直線插補 + 梯形速度；腕部 yaw 同步轉動；pause 立即凍結（實體手臂會減速停止）"""

    def __init__(self, home=ARM_HOME):
        self.x, self.y, self.z, self.yaw = home
        self.queue = deque()
        self.cur = None
        self.paused = False
        self.gripper_closed = False
        self.holding = None
        self.sim_load = 0.0
        self._last_yaw = self.yaw

    def move_to(self, x, y, z, yaw=None, speed=V_FAST):
        self.queue.append({"kind": "move", "target": (float(x), float(y), float(z), yaw), "speed": float(speed)})

    def set_gripper(self, close, obj=None):
        self.queue.append({"kind": "grip", "close": bool(close), "obj": obj, "dur": GRIPPER_TIME})

    def wait(self, sec):
        self.queue.append({"kind": "wait", "dur": float(sec)})

    def stop(self):
        self.queue.clear()
        self.cur = None
        self.paused = False

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def is_idle(self):
        return self.cur is None and not self.queue

    def pose(self):
        return self.x, self.y, self.z, self.yaw

    def gripper_load(self):
        return self.sim_load if self.holding else 0.0

    def _begin(self, item):
        if item["kind"] == "move":
            x, y, z, yaw = item["target"]
            if yaw is None:
                yaw = self.yaw
            p0 = np.array([self.x, self.y, self.z])
            p1 = np.array([x, y, z])
            L = float(np.linalg.norm(p1 - p0))
            dyaw = wrap_deg(yaw - self.yaw)
            t_lin = trapezoid_time(L, item["speed"], A_MAX)
            t_yaw = abs(dyaw) / YAW_SPEED_DPS
            item.update(p0=p0, p1=p1, L=L, yaw0=self.yaw, dyaw=dyaw, t_lin=t_lin, T=max(t_lin, t_yaw, 1e-3))
        item["elapsed"] = 0.0
        return item

    def update(self, dt):
        if self.paused:
            return
        budget = dt
        while budget > 1e-9:
            if self.cur is None:
                if not self.queue:
                    return
                self.cur = self._begin(self.queue.popleft())
            it = self.cur
            T = it["T"] if it["kind"] == "move" else it["dur"]
            step = min(budget, T - it["elapsed"])
            it["elapsed"] += step
            budget -= step
            done = it["elapsed"] >= T - 1e-9
            if it["kind"] == "move":
                # 時間縮放：yaw 比較慢時把整段拉長，平移仍保持梯形曲線的形狀
                tau = it["elapsed"] * (it["t_lin"] / it["T"])
                s = 1.0 if done else (trapezoid_dist(tau, it["L"], it["speed"], A_MAX) / it["L"]
                                      if it["L"] > 1e-9 else it["elapsed"] / it["T"])
                p = it["p0"] + s * (it["p1"] - it["p0"])
                self.x, self.y, self.z = float(p[0]), float(p[1]), float(p[2])
                self.yaw = wrap_deg(it["yaw0"] + s * it["dyaw"])
            elif it["kind"] == "grip" and done:
                self.gripper_closed = it["close"]
                self.holding = it["obj"] if it["close"] else None
            if done:
                self.cur = None
            else:
                break


# =============================================================================
# 12. 幾何：夾在夾爪上的器械手把（握住判定用）
# =============================================================================
def handle_corners_mm(x, y, yaw, margin=0.0):
    """手把矩形四角（桌面 mm）：中心 = 夾爪 TCP，長軸方向 = yaw；margin = 四周外擴"""
    u = np.array([math.cos(math.radians(yaw)), math.sin(math.radians(yaw))])
    n = np.array([-u[1], u[0]])
    c = np.array([x, y])
    a, b = HANDLE_LEN_MM / 2.0 + margin, HANDLE_W_MM / 2.0 + margin
    return [c + a * u + b * n, c - a * u + b * n, c - a * u - b * n, c + a * u - b * n]


def poly_area(poly):
    p = np.asarray(poly, dtype=float)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def convex_overlap_ratio(hull, poly):
    """|hull ∩ poly| / |poly|（兩個都是凸多邊形 → cv2.intersectConvexConvex）"""
    if hull is None or len(hull) < 3:
        return 0.0
    a = poly_area(poly)
    if a < 1e-6:
        return 0.0
    try:
        inter, _ = cv2.intersectConvexConvex(np.asarray(hull, dtype=np.float32), np.asarray(poly, dtype=np.float32))
    except cv2.error:
        return 0.0
    return float(max(0.0, inter)) / a


def point_in_hull(hull, pt):
    if hull is None or len(hull) < 3:
        return False
    return cv2.pointPolygonTest(np.asarray(hull, dtype=np.float32).reshape(-1, 1, 2),
                                (float(pt[0]), float(pt[1])), False) >= 0


# =============================================================================
# 13. 中立區監看：放下且靜止、手已離開、不是機器人剛放的 → 可以收
# =============================================================================
class NeutralMonitor:
    def __init__(self):
        self.tracks = []          # {"name", "hist": deque[(t, x, y)], "t0", "last", "det"}
        self.offers = []          # 機器人放到中立區、等醫師拿的器械
        self.cooldowns = []

    def offer(self, name, px, t):
        self.offers.append({"name": name, "px": np.asarray(px, dtype=float), "t0": t, "seen": t})

    def cooldown(self, name, px, t):
        self.cooldowns.append({"name": name, "px": np.asarray(px, dtype=float), "until": t + NEUTRAL_COOLDOWN_SEC})

    @staticmethod
    def _near(items, name, px, r=NEUTRAL_MATCH_PX):
        return any(o["name"] == name and float(np.linalg.norm(o["px"] - px)) < r for o in items)

    def update(self, perc, t):
        dets = [d for d in perc.insts if d.zone == NEUTRAL_ZONE]
        for o in self.offers:
            if any(d.name == o["name"] and float(np.linalg.norm(d.center_px - o["px"])) < NEUTRAL_MATCH_PX
                   for d in dets):
                o["seen"] = t
        self.offers = [o for o in self.offers if t - max(o["seen"], o["t0"] + OFFER_GRACE_SEC) < OFFER_GONE_SEC]
        self.cooldowns = [c for c in self.cooldowns if c["until"] > t]
        for d in dets:
            best, bd = None, NEUTRAL_MATCH_PX
            for tr in self.tracks:
                if tr["name"] != d.name:
                    continue
                dist = float(np.linalg.norm(np.array(tr["hist"][-1][1:]) - d.center_px))
                if dist < bd:
                    best, bd = tr, dist
            if best is None:
                best = {"name": d.name, "hist": deque(), "t0": t}
                self.tracks.append(best)
            best["hist"].append((t, float(d.center_px[0]), float(d.center_px[1])))
            best["last"], best["det"] = t, d
            while best["hist"] and best["hist"][0][0] < t - NEUTRAL_STABLE_SEC - 0.5:
                best["hist"].popleft()
        self.tracks = [tr for tr in self.tracks if t - tr["last"] <= 0.5]

    def candidate(self, perc, t):
        for tr in self.tracks:
            if t - tr["t0"] < NEUTRAL_STABLE_SEC:
                continue
            pts = np.array([(x, y) for tt, x, y in tr["hist"] if tt >= t - NEUTRAL_STABLE_SEC])
            if len(pts) < 3:
                continue
            if float(np.linalg.norm(pts - pts.mean(axis=0), axis=1).max()) > NEUTRAL_STILL_PX:
                continue
            c = tr["det"].center_px
            if any(float(np.linalg.norm(hd.center_px - c)) < NEUTRAL_HAND_CLEAR_PX or point_in_hull(hd.hull_px, c)
                   for hd in perc.hands):
                continue
            if self._near(self.offers, tr["name"], c) or self._near(self.cooldowns, tr["name"], c):
                continue
            return tr["det"]
        return None


# =============================================================================
# 14. 流程狀態機（不依賴 tkinter，可用 --selftest 單獨測試）
# =============================================================================
class S:
    IDLE = "IDLE"
    FETCH = "FETCH"
    SHARP = "SHARP"
    WAIT_HAND = "WAIT_HAND"
    APPROACH = "APPROACH"
    INSERT = "INSERT"
    CONFIRM = "CONFIRM_GRIP"
    HANDOFF = "HANDOFF"
    HAND_LOST = "HAND_LOST"
    DROP_NEUTRAL = "DROP_NEUTRAL"
    CANCELING = "CANCELING"
    FORCE = "FORCE_RELEASE"
    TB_MOVE = "TB_MOVE"
    TB_WAIT = "TB_WAIT_RELEASE"
    TB_TO_USED = "TB_TO_USED"
    TB_ABORT = "TB_ABORT"
    COLLECT = "COLLECT"
    HOMING = "HOMING"
    ESTOP = "ESTOP"


STATE_ZH = {
    S.IDLE: "待命", S.FETCH: "夾取器械", S.SHARP: "銳器放中立區", S.WAIT_HAND: "等待醫師伸手",
    S.APPROACH: "移到手上方", S.INSERT: "低速送入手中", S.CONFIRM: "確認握住",
    S.HANDOFF: "交付、放手", S.HAND_LOST: "手離開畫面（暫停）", S.DROP_NEUTRAL: "放到中立區",
    S.CANCELING: "取消，放回原位", S.FORCE: "強制鬆手", S.TB_MOVE: "移動夾住器械",
    S.TB_WAIT: "等待醫師鬆手", S.TB_TO_USED: "送到已使用區", S.TB_ABORT: "放棄、鬆爪",
    S.COLLECT: "收中立區器械", S.HOMING: "回待命位置", S.ESTOP: "軟體急停",
}
CANCELABLE = {S.FETCH, S.SHARP, S.WAIT_HAND, S.APPROACH, S.INSERT, S.CONFIRM, S.HAND_LOST,
              S.TB_MOVE, S.TB_WAIT, S.COLLECT}
FORCEABLE = {S.APPROACH, S.INSERT, S.CONFIRM, S.HAND_LOST, S.TB_MOVE, S.TB_WAIT}
QUEUEABLE = {S.HANDOFF, S.HOMING, S.COLLECT, S.TB_TO_USED, S.TB_ABORT, S.DROP_NEUTRAL, S.CANCELING, S.FORCE}
HOME_STEP = ("move",) + tuple(ARM_HOME) + (V_FAST,)


class FlowController:
    """
    事件：on_voice(語音結果)、on_double_tap(踩兩下)、estop/reset_estop
    每幀：tick(now, perception) → 依目前狀態推進；手臂一串動作做完後呼叫 _on_done
    優先順序：急停 > 強制鬆手 > 取消 > 手離開 > 一般流程
    """

    def __init__(self, arm, speaker, sound, geo, log=print):
        self.arm, self.speaker, self.sound, self.geo = arm, speaker, sound, geo
        self.log = log
        self.neutral = NeutralMonitor()
        self.neutral_auto = NEUTRAL_AUTO_COLLECT
        self.now = time.time()
        self.perc = Perception.empty(self.now)
        self.state, self.t_state, self.detail = S.IDLE, self.now, ""
        self._on_done = None
        self.cur_spec = None
        self.pending_spec = None
        self.pick = None                      # (x, y, yaw) 夾取位置，取消時放回
        self.held_has_head = True
        self.plan = None                      # (x, y, z, yaw) 遞交目標
        self.target_px = None
        self.t_seen = 0.0
        self.track_hand = None
        self.t_replan = 0.0
        self.lost_t0 = 0.0
        self.back_persist = Persistence(0.1)
        self.grip_persist = Persistence(GRIP_DROPOUT_SEC)
        self.release_persist = Persistence(0.1)
        self.grip_progress = 0.0
        self.grip_vis = None
        self.t_remind = 0.0
        self.stats = dict(handed=0, canceled=0, neutral=0, forced=0, returned=0, collected=0)
        self.last_say = ""
        self.last_cmd = None
        self.lang = START_LANG if VOICE_LANGUAGE == "auto" else VOICE_LANGUAGE

    # ------------------------------------------------------------------ 小工具
    def _say(self, key, **kw):
        if self.lang == "en" and "name" in kw:               # 器械名稱換成英文
            kw["name"] = ZH2EN.get(kw["name"], kw["name"])
        text = SAY_BY_LANG[self.lang][key].format(**kw)
        self.last_say = text
        self.speaker.say(text, self.lang)
        self.log(f"機器人：{text}", "say")

    def _set_state(self, st, detail=""):
        if st != self.state:
            self.log(f"狀態：{STATE_ZH[self.state]} → {STATE_ZH[st]}", "state")
        self.state, self.t_state, self.detail = st, self.now, detail

    def _enqueue(self, step):
        k = step[0]
        if k == "move":
            _, x, y, z, yaw, v = step
            self.arm.move_to(x, y, z, yaw, v)
        elif k == "grip":
            self.arm.set_gripper(step[1], step[2] if len(step) > 2 else None)
        elif k == "wait":
            self.arm.wait(step[1])

    def _run(self, st, steps, on_done, detail=""):
        self._set_state(st, detail)
        for s in steps:
            self._enqueue(s)
        self._on_done = on_done

    def _up_steps(self, speed=V_PICK):
        """目前位置低於安全高度 → 先垂直上升"""
        x, y, z, _ = self.arm.pose()
        return [("move", x, y, Z_SAFE, None, speed)] if z < Z_SAFE - 1.0 else []

    def _retreat_point(self):
        x, y, z, _ = self.arm.pose()
        u = np.asarray(APPROACH_DIR, dtype=float)
        u = u / (np.linalg.norm(u) + 1e-9)
        return x - RETREAT_MM * u[0], y - RETREAT_MM * u[1], z - RETREAT_MM * u[2]

    def _px2mm(self, p):
        return self.geo.px2mm(float(p[0]), float(p[1]), self.perc.w, self.perc.h)

    def _mm2px(self, x, y):
        return np.array(self.geo.mm2px(x, y, self.perc.w, self.perc.h))

    def _nearest_hand(self, px, radius=None, hands=None):
        hands = self.perc.hands if hands is None else hands
        if not hands:
            return None
        if px is None:
            return hands[0]
        best = min(hands, key=lambda h: float(np.linalg.norm(h.center_px - px)))
        if radius is not None and float(np.linalg.norm(best.center_px - px)) > radius:
            return None
        return best

    def _track(self):
        """持續追蹤同一隻手（離上一次位置最近、且在半徑內）"""
        h = self._nearest_hand(self.target_px, TRACK_RADIUS_PX) if self.target_px is not None else None
        if h is not None:
            self.target_px = h.center_px.copy()
            self.t_seen = self.now
        self.track_hand = h
        return h

    def _inst_name(self):
        if self.cur_spec is None:
            return "器械"
        return self.cur_spec.yolo or self.cur_spec.key

    # ------------------------------------------------------------------ 對外事件
    def on_voice(self, res):
        if self.state == S.ESTOP:
            self.log("急停中，忽略語音", "warn")
            return
        lang = res.get("lang")
        if lang in SAY_BY_LANG and lang != self.lang:
            self.log(f"語言切換：{LANG_NAME[self.lang]} → {LANG_NAME[lang]}", "info")
            self.lang = lang
        if not res.get("ok"):
            self._voice_fail(res.get("reason", "辨識失敗"))
            return
        cmd = parse_command(res.get("text", ""))
        self.last_cmd = cmd
        self.log(f"語音「{res.get('text', '')}」→ {cmd.describe()}", "voice")
        k, st = cmd.kind, self.state
        if k == "redirect":
            if st in CANCELABLE:
                self._cancel(redirect=cmd.spec)
            elif st == S.IDLE:
                self._start_fetch(cmd.spec)
            else:
                self.pending_spec = cmd.spec
                self._say("queued", name=cmd.spec.zh)
            return
        if k == "cancel":
            if st in CANCELABLE:
                self._cancel()
            elif self.pending_spec is not None:
                self.pending_spec = None
                self._say("canceled")
            else:
                self._say("nothing")
            return
        if k == "take_back":
            if st == S.IDLE:
                self._start_takeback()
            else:
                self._say("wait_done")
            return
        if k == "instrument":
            if st == S.IDLE:
                self._start_fetch(cmd.spec)
            elif st in QUEUEABLE:
                self.pending_spec = cmd.spec
                self._say("queued", name=cmd.spec.zh)
            else:
                self._say("busy", name=self.cur_spec.zh if self.cur_spec else "器械")
            return
        self._voice_fail(cmd.reason, no_match=True)

    def _voice_fail(self, reason, no_match=False):
        self.log(f"{'未有符合器械' if no_match else '語音失敗'}：{reason}", "warn")
        self.sound.error()
        self._say("no_match" if no_match else "say_again")

    def on_double_tap(self):
        if self.state in FORCEABLE and (self.arm.holding or self.arm.gripper_closed):
            self.stats["forced"] += 1
            self._say("force")
            self.arm.stop()
            rx, ry, rz = self._retreat_point()
            self._run(S.FORCE, [("wait", FORCE_RELEASE_DELAY), ("grip", False),
                                ("move", rx, ry, rz, None, V_RETREAT), HOME_STEP], self._enter_idle)
        else:
            self.log(f"按兩下：{STATE_ZH[self.state]} 不需要強制鬆手", "info")

    def estop(self):
        if self.state == S.ESTOP:
            return
        self.arm.stop()
        self._on_done = None
        self.pending_spec = None
        self._set_state(S.ESTOP, "按「解除急停」恢復")
        self.sound.error()
        self.log(" 軟體急停：手臂已停止", "err")

    def reset_estop(self):
        if self.state != S.ESTOP:
            return
        self.log("解除急停", "info")
        if self.arm.holding:
            self._say("estop_holding")
            self._drop_neutral()
        else:
            self._go_home()

    # ------------------------------------------------------------------ 每幀
    def tick(self, now, perc):
        self.now, self.perc = now, perc
        self.neutral.update(perc, now)
        if self.state == S.ESTOP:
            return
        if self._on_done is not None and self.arm.is_idle():
            cb, self._on_done = self._on_done, None
            cb()
        fn = getattr(self, "_tick_" + self.state.lower(), None)
        if fn is not None:
            fn()

    # ------------------------------------------------------------------ 共用流程
    def _enter_idle(self):
        self._set_state(S.IDLE)
        self.cur_spec = self.plan = self.target_px = None
        self.grip_vis = None
        self.grip_progress = 0.0
        if self.pending_spec is not None:
            spec, self.pending_spec = self.pending_spec, None
            self._start_fetch(spec)

    def _go_home(self):
        self.arm.stop()
        self._run(S.HOMING, self._up_steps() + [HOME_STEP], self._enter_idle)

    # ------------------------------------------------------------------ 叫器械
    def _find_in_zone(self, spec, zone):
        cands = [d for d in self.perc.insts if d.spec is spec and d.zone == zone]
        return max(cands, key=lambda d: d.conf) if cands else None

    def _start_fetch(self, spec):
        # 雙重確認：(1) 語音解析出的器械 (2) 相機在「盤」中看到同一種器械 → 兩者都符合才動作
        if spec.yolo is None:
            self.log(f"語音符合「{spec.zh}」，但影像模型沒有這個類別 → 不動作", "warn")
            self._say("not_trained", name=spec.zh)
            return
        det = self._find_in_zone(spec, TRAY_ZONE)
        if det is None:
            self.log(f"語音符合「{spec.zh}」，但相機在盤中沒看到 → 不動作", "warn")
            self._say("not_found", name=spec.zh)
            return
        self.cur_spec = spec
        self._say("repeat", name=spec.zh)
        x, y = self._px2mm(det.center_px)
        yaw = 0.0 if det.angle is None else self.geo.img_angle_to_mm(
            det.center_px[0], det.center_px[1], det.angle, self.perc.w, self.perc.h)
        has_head = det.has_head
        self.log(f"語音＋影像皆符合「{spec.zh}」（信心 {det.conf:.2f}）：位置 ({x:.0f}, {y:.0f}) mm，"
                 f"yaw {yaw:+.0f}°", "ok")
        self.pick, self.held_has_head = (x, y, yaw), has_head
        steps = [("move", x, y, Z_SAFE, yaw, V_FAST), ("move", x, y, Z_PICK, yaw, V_PICK),
                 ("grip", True, spec.yolo or spec.key), ("move", x, y, Z_SAFE, yaw, V_PICK)]
        if spec.sharp:
            nx, ny = NEUTRAL_DROP_MM
            steps += [("move", nx, ny, Z_SAFE, None, V_FAST), ("move", nx, ny, Z_DROP, None, V_PICK),
                      ("grip", False), ("move", nx, ny, Z_SAFE, None, V_PICK)]
            self._run(S.SHARP, steps, self._sharp_done, f"{spec.zh}（銳器）")
        else:
            px, py = PREP_POINT_MM
            steps.append(("move", px, py, Z_PREP, yaw, V_FAST))
            self._run(S.FETCH, steps, self._arrive_prep, spec.zh)

    def _sharp_done(self):
        self._say("sharp_placed", name=self.cur_spec.zh)
        self.neutral.offer(self._inst_name(), self._mm2px(*NEUTRAL_DROP_MM), self.now)
        self._run(S.HOMING, [HOME_STEP], self._enter_idle)

    def _arrive_prep(self):
        self._say("arrived")
        self._set_state(S.WAIT_HAND, self.cur_spec.zh if self.cur_spec else "")
        self.t_remind = self.now

    # ------------------------------------------------------------------ 接器械
    def _wait_hand_hint(self):
        if not self.perc.hands:
            return "看不到手：請把手伸進遞交區"
        h = min(self.perc.hands, key=lambda hd: 0 if hd.zone == HANDOVER_ZONE else 1)
        where = "" if h.zone == HANDOVER_ZONE else f"（手在{h.zone}，請移到遞交區）"
        return f"{h.state_text}{where}"

    def _tick_wait_hand(self):
        cands = [h for h in self.perc.hands if h.zone == HANDOVER_ZONE and h.ready]
        if cands:
            prep = self._mm2px(*PREP_POINT_MM)
            hand = min(cands, key=lambda h: float(np.linalg.norm(h.center_px - prep)))
            self.target_px, self.t_seen = hand.center_px.copy(), self.now
            if self._plan_approach(hand):
                self.grip_persist.reset()
                return
            if self.now - self.t_remind > 3.0:
                self._say("out_of_reach")
                self.t_remind = self.now
        elif self.now - self.t_remind > WAIT_HAND_REMIND_SEC:
            self._say("remind_hand")
            self.t_remind = self.now
        self.detail = self._wait_hand_hint()

    def _plan_approach(self, hand):
        """目標 = 掌心（Homography → mm），yaw = 掌心→虎口 + 器械偏移；先到上方 5 cm 的待命點"""
        w, h = self.perc.w, self.perc.h
        x, y = self._px2mm(hand.center_px)
        if not in_workspace(x, y):
            return False
        offset = INSTRUMENT_OFFSETS.get(self.cur_spec.yolo, 0.0) if (self.cur_spec and self.cur_spec.yolo) else 0.0
        yaw = self.geo.img_angle_to_mm(hand.center_px[0], hand.center_px[1], wrap_deg(hand.angle + offset), w, h)
        if not self.held_has_head:            # 無頭尾：yaw 與 yaw+180° 等價 → 選轉動較少的
            cur = self.arm.pose()[3]
            alt = wrap_deg(yaw + 180.0)
            if abs(wrap_deg(alt - cur)) < abs(wrap_deg(yaw - cur)):
                yaw = alt
        z = Z_HANDOVER
        u = np.asarray(APPROACH_DIR, dtype=float)
        u = u / (np.linalg.norm(u) + 1e-9)
        d = APPROACH_STANDOFF_MM
        self.arm.stop()
        self._set_state(S.APPROACH, f"目標 ({x:.0f}, {y:.0f}) mm，yaw {yaw:+.0f}°")
        self.arm.move_to(x - d * u[0], y - d * u[1], z - d * u[2], yaw, V_FAST)
        self.plan = (x, y, z, yaw)
        self.t_replan = self.now
        self._on_done = self._approach_done
        return True

    def _approach_done(self):
        x, y, z, yaw = self.plan
        self._set_state(S.INSERT, "低速送入最後 5 cm")
        self.arm.move_to(x, y, z, yaw, V_SLOW)
        self._on_done = self._insert_done

    def _insert_done(self):
        self._set_state(S.CONFIRM, "請握住器械手把")
        self.t_remind = self.now

    def _hand_lost_check(self):
        if self.now - self.t_seen > HAND_LOST_SEC:
            self.arm.pause()
            self.lost_prev = self.state
            self._set_state(S.HAND_LOST, "原地暫停，繼續夾著器械")
            self.lost_t0 = self.now
            self.back_persist.reset()
            self._say("hand_lost")
            return True
        return False

    def _tick_approach(self):
        h = self._track()
        if self._hand_lost_check():
            return
        if h is not None and self.plan is not None and self.now - self.t_replan > REPLAN_MIN_SEC:
            x, y = self._px2mm(h.center_px)
            if math.hypot(x - self.plan[0], y - self.plan[1]) > RETARGET_MM:
                self.log("手移動超過門檻，重新規劃", "info")
                if not self._plan_approach(h):
                    self.arm.stop()
                    self._on_done = None
                    self._set_state(S.WAIT_HAND)
                    self._say("out_of_reach")
                    self.t_remind = self.now

    def _tick_insert(self):
        h = self._track()
        if self._hand_lost_check():
            return
        if self._grip_check(h):
            self._handoff()

    def _tick_confirm_grip(self):
        h = self._track()
        if self._hand_lost_check():
            return
        if self._grip_check(h):
            self._handoff()
            return
        if self.now - self.t_remind > GRIP_REMIND_SEC:
            self._say("remind_grip")
            self.t_remind = self.now

    def _grip_metrics(self, hand):
        """
        回傳 (重疊比例, 蓋住比例)，並把畫圖資料存在 self.grip_vis
        重疊：手凸包 ∩ 手把 / 手把面積（俯視時手臂一到掌心上方就會重疊，所以只代表「手在手把位置」）
        蓋住（真正區分「攤手」與「握住」）：
          a. 有器械關鍵點且設定 HANDLE_KPTS → 手把關鍵點被手指遮住（可信度掉到門檻以下）的比例
          b. 只有 MediaPipe → 5 個指尖中有幾個收進（外擴後的）手把範圍；攤開手掌時指尖在手把外
          c. Mock 手 → 按住滑鼠左鍵（gesture = fist）
        """
        x, y, _, yaw = self.arm.pose()
        poly_px = np.array([self._mm2px(*c) for c in handle_corners_mm(x, y, yaw)], dtype=np.float32)
        hull = hand.hull_px if hand is not None else None
        overlap = convex_overlap_ratio(hull, poly_px)
        name = self._inst_name()
        kidx = HANDLE_KPTS.get(name)
        det = None
        if kidx and hand is not None:
            ee = self._mm2px(x, y)
            near = [d for d in self.perc.insts if d.name == name and float(np.linalg.norm(d.center_px - ee)) < 120]
            det = min(near, key=lambda d: float(np.linalg.norm(d.center_px - ee))) if near else None
        if det is not None:
            idx = [i for i in kidx if i < len(det.kpts)]
            feats_px = [det.kpts[i] for i in idx]
            covered = [bool(det.kconf[i] < KPT_VIS_TH) for i in idx]
            mode = "手把關鍵點被遮住"
        elif hand is not None and hand.pts_px is not None:
            big = np.array([self._mm2px(*c) for c in handle_corners_mm(x, y, yaw, GRIP_TIP_MARGIN_MM)],
                           dtype=np.float32)
            feats_px = [hand.pts_px[i] for i in GRIP_TIP_IDS]
            covered = [point_in_hull(big, p) for p in feats_px]
            mode = "指尖收進手把"
        elif hand is not None:
            feats_px, covered, mode = [hand.center_px], [hand.gesture == "fist"], "模擬握住（左鍵）"
        else:
            feats_px, covered, mode = [], [], "看不到手"
        cover = (sum(covered) / len(covered)) if covered else 0.0
        self.grip_vis = dict(poly=poly_px, feats=feats_px, covered=covered, overlap=overlap, cover=cover, mode=mode)
        return overlap, cover

    def _grip_check(self, hand):
        overlap, cover = self._grip_metrics(hand)
        cond = hand is not None and overlap >= GRIP_OVERLAP_MIN and cover >= GRIP_FEATURE_MIN
        if GRIP_REQUIRE_FORCE:
            load = self.arm.gripper_load()
            if load is not None:
                cond = cond and load >= GRIP_FORCE_MIN
        d = self.grip_persist.update(cond, self.now)
        self.grip_progress = min(1.0, d / GRIP_HOLD_SEC)
        return d >= GRIP_HOLD_SEC

    def _handoff(self):
        self.stats["handed"] += 1
        self.arm.stop()
        self._say("handed")
        rx, ry, rz = self._retreat_point()
        self._run(S.HANDOFF, [("grip", False), ("move", rx, ry, rz, None, V_RETREAT), HOME_STEP],
                  self._enter_idle, self.cur_spec.zh if self.cur_spec else "")

    # ------------------------------------------------------------------ 手離開畫面
    def _tick_hand_lost(self):
        h = self._nearest_hand(self.target_px)
        d = self.back_persist.update(h is not None, self.now)
        remain = HAND_LOST_TIMEOUT - (self.now - self.lost_t0)
        self.detail = f"倒數 {max(0.0, remain):.1f} 秒；手回來就繼續遞交"
        if h is not None and d >= HAND_BACK_SEC:
            self.log("手回到畫面，繼續遞交", "info")
            self.target_px, self.t_seen = h.center_px.copy(), self.now
            self.grip_persist.reset()
            if not self._plan_approach(h):
                self.arm.stop()
                self._on_done = None
                self._set_state(S.WAIT_HAND)
                self._say("out_of_reach")
                self.t_remind = self.now
            return
        if remain <= 0:
            self._drop_neutral()

    def _drop_neutral(self):
        self.arm.stop()
        nx, ny = NEUTRAL_DROP_MM
        steps = self._up_steps() + [("move", nx, ny, Z_SAFE, None, V_FAST), ("move", nx, ny, Z_DROP, None, V_PICK),
                                    ("grip", False), ("move", nx, ny, Z_SAFE, None, V_PICK)]
        self._run(S.DROP_NEUTRAL, steps, self._dropped_neutral)

    def _dropped_neutral(self):
        self.stats["neutral"] += 1
        self._say("placed_neutral")
        self.neutral.offer(self._inst_name(), self._mm2px(*NEUTRAL_DROP_MM), self.now)
        self._run(S.HOMING, [HOME_STEP], self._enter_idle)

    # ------------------------------------------------------------------ 取消
    def _cancel(self, redirect=None):
        self.stats["canceled"] += 1
        self.pending_spec = redirect
        if redirect is not None:
            self._say("redirect", name=redirect.zh)
        else:
            self._say("canceled")
        st = self.state
        self.arm.stop()
        self._on_done = None
        steps = []
        if st in (S.TB_MOVE, S.TB_WAIT):           # 醫師手上的器械：鬆爪後退開
            if self.arm.gripper_closed:
                steps.append(("grip", False))
            rx, ry, rz = self._retreat_point()
            steps.append(("move", rx, ry, rz, None, V_RETREAT))
        elif self.arm.holding and self.pick is not None:   # 夾著盤上（或中立區）的器械：放回原位
            px, py, pyaw = self.pick
            steps += self._up_steps() + [("move", px, py, Z_SAFE, pyaw, V_FAST), ("move", px, py, Z_PICK, pyaw, V_PICK),
                                         ("grip", False), ("move", px, py, Z_SAFE, pyaw, V_PICK)]
        else:
            steps += self._up_steps()
        steps.append(HOME_STEP)
        self._run(S.CANCELING, steps, self._enter_idle)

    # ------------------------------------------------------------------ 拿走醫師手上的器械
    def _start_takeback(self):
        hands = self.perc.hands
        if not hands:
            self._say("no_hand_tb")
            return
        fists = [h for h in hands if h.gesture == "fist"]
        zone_c = np.array([(ZONES[HANDOVER_ZONE][0] + ZONES[HANDOVER_ZONE][2]) / 2 * self.perc.w,
                           (ZONES[HANDOVER_ZONE][1] + ZONES[HANDOVER_ZONE][3]) / 2 * self.perc.h])
        hand = min(fists or hands, key=lambda h: float(np.linalg.norm(h.center_px - zone_c)))
        near = [d for d in self.perc.insts if float(np.linalg.norm(d.center_px - hand.center_px)) < TAKEBACK_SEARCH_PX]
        if near:
            det = min(near, key=lambda d: float(np.linalg.norm(d.center_px - hand.center_px)))
            gp, ang, name = det.center_px, (det.angle if det.angle is not None else hand.angle), det.name
        else:
            gp, ang, name = hand.center_px, hand.angle, "器械"
        x, y = self._px2mm(gp)
        if not in_workspace(x, y):
            self._say("out_of_reach")
            return
        yaw = self.geo.img_angle_to_mm(gp[0], gp[1], ang, self.perc.w, self.perc.h)
        self._say("taking")
        self.target_px, self.t_seen = hand.center_px.copy(), self.now
        self.cur_spec = SPEC_BY_YOLO.get(name)
        self.plan = (x, y, Z_HANDOVER, yaw)
        steps = self._up_steps(V_FAST) + [
            ("move", x, y, Z_HANDOVER + APPROACH_STANDOFF_MM, yaw, V_FAST),
            ("move", x, y, Z_HANDOVER, yaw, V_SLOW), ("grip", True, name)]
        self._run(S.TB_MOVE, steps, self._tb_gripped, f"夾住{INST_ZH.get(name, name)}中間區")

    def _tick_tb_move(self):
        self._track()
        if self.now - self.t_seen > HAND_LOST_SEC:
            self._tb_abort("tb_lost")

    def _tb_gripped(self):
        self._say("gripped")
        x, y, z, _ = self.arm.pose()
        self.arm.move_to(x, y, z + TAKEBACK_LIFT_MM, None, V_SLOW)     # 上提給手感回饋
        self._set_state(S.TB_WAIT, "請鬆手")
        self.release_persist.reset()

    def _tick_tb_wait_release(self):
        h = self._track()
        if h is None:
            released = True
        else:
            overlap, _ = self._grip_metrics(h)
            released = overlap < RELEASE_OVERLAP_MAX or h.gesture == "open"
        d = self.release_persist.update(released, self.now)
        remain = TAKEBACK_RELEASE_TIMEOUT - (self.now - self.t_state)
        self.detail = f"請鬆手（{max(0.0, remain):.1f} 秒）"
        if d >= RELEASE_HOLD_SEC:
            self.stats["returned"] += 1
            ux, uy = USED_DROP_MM
            steps = self._up_steps() + [("move", ux, uy, Z_SAFE, None, V_FAST), ("move", ux, uy, Z_DROP, None, V_PICK),
                                        ("grip", False), ("move", ux, uy, Z_SAFE, None, V_PICK), HOME_STEP]
            self._run(S.TB_TO_USED, steps, self._enter_idle)
        elif remain <= 0:
            self._tb_abort("retry")

    def _tb_abort(self, say_key):
        self._say(say_key)
        self.arm.stop()
        steps = [("grip", False)] if self.arm.gripper_closed else []
        rx, ry, rz = self._retreat_point()
        steps += [("move", rx, ry, rz, None, V_RETREAT), HOME_STEP]
        self._run(S.TB_ABORT, steps, self._enter_idle)

    # ------------------------------------------------------------------ 空檔收中立區
    def _tick_idle(self):
        if not self.neutral_auto or self.now - self.t_state < 1.0:
            return
        det = self.neutral.candidate(self.perc, self.now)
        if det is not None:
            self._start_collect(det)

    def _start_collect(self, det):
        x, y = self._px2mm(det.center_px)
        if not in_workspace(x, y):
            return
        yaw = 0.0 if det.angle is None else self.geo.img_angle_to_mm(
            det.center_px[0], det.center_px[1], det.angle, self.perc.w, self.perc.h)
        self.neutral.cooldown(det.name, det.center_px, self.now)
        self.pick = (x, y, yaw)
        self.cur_spec = det.spec
        ux, uy = USED_DROP_MM
        self.log(f"中立區有放下的{INST_ZH.get(det.name, det.name)}，空檔收到已使用區", "info")
        steps = self._up_steps(V_FAST) + [
            ("move", x, y, Z_SAFE, yaw, V_FAST), ("move", x, y, Z_PICK, yaw, V_PICK), ("grip", True, det.name),
            ("move", x, y, Z_SAFE, yaw, V_PICK), ("move", ux, uy, Z_SAFE, None, V_FAST),
            ("move", ux, uy, Z_DROP, None, V_PICK), ("grip", False), ("move", ux, uy, Z_SAFE, None, V_PICK), HOME_STEP]

        def done():
            self.stats["collected"] += 1
            self.neutral.cooldown(det.name, det.center_px, self.now)     # 冷卻從收完開始算
            self._enter_idle()
        self._run(S.COLLECT, steps, done, INST_ZH.get(det.name, det.name))

    # ------------------------------------------------------------------ 給 GUI 的狀態摘要
    def status(self):
        st = self.state
        info = dict(state=st, zh=STATE_ZH[st], detail=self.detail, progress=0.0, big=None)
        if st in (S.INSERT, S.CONFIRM):
            info["progress"] = self.grip_progress
            gv = self.grip_vis or {}
            info["detail"] = (f"{self.detail}｜重疊 {gv.get('overlap', 0) * 100:.0f}%（≥{GRIP_OVERLAP_MIN * 100:.0f}%）"
                              f"、{gv.get('mode', '蓋住')} {gv.get('cover', 0) * 100:.0f}%（≥{GRIP_FEATURE_MIN * 100:.0f}%）"
                              f"｜握住 {self.grip_progress * 100:.0f}%")
        elif st == S.HAND_LOST:
            remain = max(0.0, HAND_LOST_TIMEOUT - (self.now - self.lost_t0))
            info["progress"] = remain / HAND_LOST_TIMEOUT
            info["big"] = f"{remain:.1f}"
        elif st == S.TB_WAIT:
            info["progress"] = max(0.0, 1.0 - (self.now - self.t_state) / TAKEBACK_RELEASE_TIMEOUT)
        elif st == S.WAIT_HAND and self.perc.hands:
            info["progress"] = max(h.progress for h in self.perc.hands)
        return info


# =============================================================================
# 15. 自我測試：python handover_flow_gui.py --selftest（不需要攝影機、麥克風、tkinter）
# =============================================================================
class _FakeSpeaker:
    def __init__(self):
        self.said, self.busy = [], False

    def say(self, text, lang="zh"):
        self.said.append(text)


class _FakeSound:
    def __init__(self):
        self.errors = 0

    def ding_up(self):
        pass

    def ding_down(self):
        pass

    def error(self):
        self.errors += 1


def _mk_hand(px, angle=90.0, ready=True, fist=False, label="Right"):
    c = np.array(px, dtype=float)
    return HandObs(label=label, center_px=c, pts_px=None, hull_px=circle_poly(c, 80.0 if fist else 18.0),
                   palm_len=120.0, angle=angle, checks={k: True for k in ("size", "open", "palm_side", "flat", "ortho")},
                   open_reason="OK", stable=ready, progress=1.0 if ready else 0.3, ready=ready,
                   gesture="fist" if fist else "open", zone=zone_of(c[0] / FRAME_W, c[1] / FRAME_H))


def _mk_inst(name, px, angle=0.0):
    c = np.array(px, dtype=float)
    return InstObs(name=name, spec=SPEC_BY_YOLO.get(name), conf=0.9, center_px=c, angle=angle, has_head=False,
                   kpts=np.zeros((10, 2)), kconf=np.ones(10), box=[c[0] - 60, c[1] - 20, c[0] + 60, c[1] + 20],
                   zone=zone_of(c[0] / FRAME_W, c[1] / FRAME_H))


class _Sim:
    """用模擬時間（每步 1/30 秒）推進 SimArm 與 FlowController"""

    def __init__(self, auto_collect=False):
        self.t = 1000.0
        self.arm = SimArm(ARM_HOME)
        self.sp, self.snd = _FakeSpeaker(), _FakeSound()
        self.logs = []
        self.flow = FlowController(self.arm, self.sp, self.snd, TableMap(CALIB_IMG_NORM, CALIB_TABLE_MM),
                                   log=lambda m, tag=None: self.logs.append(m))
        self.flow.neutral_auto = auto_collect
        self.flow.now = self.flow.t_state = self.t   # 對齊模擬時鐘
        self.hands, self.insts, self.inst_mock = [], [], False

    def perc(self):
        return Perception(self.t, FRAME_W, FRAME_H, list(self.hands), list(self.insts), inst_mock=self.inst_mock)

    def step(self, sec, until=None):
        for _ in range(int(round(sec * 30))):
            self.t += 1.0 / 30
            self.arm.update(1.0 / 30)
            self.flow.tick(self.t, self.perc())
            if until is not None and until():
                return True
        return until() if until is not None else True

    def until_state(self, st, timeout=20.0):
        return self.step(timeout, lambda: self.flow.state == st)

    def voice(self, text, lang=None):
        self.flow.perc = self.perc()            # GUI 中語音結果到達前一定已有最新影像
        res = {"ok": True, "text": text, "conf": 0.9}
        if lang:
            res["lang"] = lang
        self.flow.on_voice(res)


def run_selftest():
    results = []

    def check(name, cond):
        results.append((name, bool(cond)))
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    print("== 1. 腳踏事件判定 ==")
    p = PedalDetector()
    p.press(0.0)
    ev = p.tick(0.59) + p.tick(0.61)
    check("按住 0.6 秒 → LONG_START", [e[0] for e in ev] == ["LONG_START"])
    check("長按後放開 → LONG_END", [e[0] for e in p.release(1.5)] == ["LONG_END"])
    p = PedalDetector()
    p.press(0.0)
    p.release(0.12)
    p.press(0.35)
    check("點踩兩下（間隔 0.23 秒）→ DOUBLE_TAP", [e[0] for e in p.release(0.45)] == ["DOUBLE_TAP"])
    p = PedalDetector()
    p.press(0.0)
    p.release(0.1)
    p.press(0.8)
    check("兩次點踩間隔 0.7 秒 → 不算踩兩下", p.release(0.9) == [])
    p = PedalDetector()
    p.press(0.0)
    check("踩 0.5 秒（介於點踩與長按）→ INVALID", [e[0] for e in p.release(0.5)] == ["INVALID"])

    print("== 2. 口令解析 ==")
    cases = [("剪刀", "instrument", "scissors"), ("取消", "cancel", None), ("不是，要鑷子", "redirect", "forceps"),
             ("不是剪刀要鑷子", "redirect", "forceps"), ("拿走器械", "take_back", None),
             ("尖嘴鉗", "instrument", "pliers"), ("持針器", "instrument", "needle_holder"),
             ("手術刀", "instrument", "scalpel"), ("剪", "none", None), ("刀", "none", None),
             ("刀片", "none", None), ("鑷", "none", None), ("筆", "none", None),
             ("止血鉗", "instrument", "hemostat"), ("剪刀和鑷子", "ambiguous", None),
             ("手術刀、剪刀、鑷子、止血鉗", "none", None), ("你好", "none", None), ("Scalpel", "instrument", "scalpel")]
    for text, kind, key in cases:
        c = parse_command(text)
        check(f"「{text}」→ {kind}{'/' + key if key else ''}",
              c.kind == kind and (key is None or (c.spec is not None and c.spec.key == key)))

    print("== 3. 幾何與手臂 ==")
    g = TableMap(CALIB_IMG_NORM, CALIB_TABLE_MM)
    x, y = g.px2mm(640, 360, FRAME_W, FRAME_H)
    check("Homography：畫面中心 → (320, 180) mm", abs(x - 320) < 1e-6 and abs(y - 180) < 1e-6)
    check("影像角 90°（向上）→ 桌面 yaw -90°", abs(g.img_angle_to_mm(640, 360, 90.0, FRAME_W, FRAME_H) + 90) < 1e-6)
    arm = SimArm((0.0, 0.0, 0.0, 0.0))
    arm.move_to(100.0, 0.0, 0.0, None, 250.0)
    tt = 0.0
    while not arm.is_idle() and tt < 5:
        arm.update(1.0 / 300)
        tt += 1.0 / 300
    check(f"梯形（三角形）速度：100 mm 用時 {tt:.3f} s ≈ 2√(L/a) = {2 * math.sqrt(100 / A_MAX):.3f} s",
          abs(tt - 2 * math.sqrt(100 / A_MAX)) < 0.01 and abs(arm.x - 100) < 1e-6)

    print("== 4. 叫器械 → 接器械 ==")
    s = _Sim()
    s.insts = [_mk_inst("scissors", (150, 300))]
    s.voice("剪刀")
    check("複誦「剪刀」並進入夾取", s.flow.state == S.FETCH and s.sp.said[-1] == "剪刀")
    check("到預備點 → 等待伸手", s.until_state(S.WAIT_HAND) and "已抵達" in s.sp.said[-1])
    s.hands = [_mk_hand((640, 360), ready=False)]
    s.step(1.0)
    check("手還沒穩定 → 不出發", s.flow.state == S.WAIT_HAND)
    s.hands = [_mk_hand((640, 360))]
    check("手心朝上且穩定 → 移到手上方", s.until_state(S.APPROACH, 1.0))
    check("低速送入", s.until_state(S.INSERT, 10))
    check("送到位 → 等待握住", s.until_state(S.CONFIRM, 10))
    s.step(2.0)
    check("只是攤開手掌（沒握）→ 不放手", s.flow.state == S.CONFIRM and s.arm.holding == "scissors")
    s.hands = [_mk_hand((640, 360), fist=True)]
    check("握住 0.5 秒 → 器械交給您", s.until_state(S.HANDOFF, 2.0) and s.sp.said[-1] == "器械交給您")
    check("開爪、退回待命", s.until_state(S.IDLE, 10) and s.arm.holding is None and s.flow.stats["handed"] == 1)

    print("== 5. 取消 / 不是，要 XX ==")
    s = _Sim()
    s.insts = [_mk_inst("scissors", (150, 300))]
    s.voice("剪刀")
    s.until_state(S.WAIT_HAND)
    s.hands = [_mk_hand((640, 360))]
    s.until_state(S.APPROACH, 1.0)
    s.step(0.3)
    s.voice("取消")
    check("說取消 →「已取消」", s.flow.state == S.CANCELING and s.sp.said[-1] == "已取消")
    ok = s.until_state(S.IDLE, 15)
    hx, hy, hz, _ = s.arm.pose()
    check("器械放回原位、手臂回待命", ok and s.arm.holding is None and abs(hx - ARM_HOME[0]) < 1 and abs(hz - ARM_HOME[2]) < 1)
    s.hands = []
    s.insts = [_mk_inst("scissors", (150, 300)), _mk_inst("marker_pen", (150, 500))]
    s.voice("剪刀")
    s.until_state(S.WAIT_HAND)
    s.voice("不是，要麥克筆")
    check("「不是，要麥克筆」→ 已取消，改拿麥克筆", s.flow.state == S.CANCELING and "改拿麥克筆" in s.sp.said[-1])
    check("取消後直接改拿麥克筆（相機有看到）",
          s.step(15, lambda: s.flow.state == S.FETCH and s.flow.cur_spec is not None and s.flow.cur_spec.key == "marker"))
    s.until_state(S.WAIT_HAND)
    s.voice("剪刀")
    check("遞交途中叫別的器械 → 提示要說「不是，要…」", s.flow.state == S.WAIT_HAND and "不是" in s.sp.said[-1])

    print("== 6. 手離開畫面 ==")
    s = _Sim()
    s.insts = [_mk_inst("scissors", (150, 300))]
    s.voice("剪刀")
    s.until_state(S.WAIT_HAND)
    s.hands = [_mk_hand((640, 360))]
    s.until_state(S.INSERT, 10)
    s.hands = []
    check("手不見 0.5 秒 → 原地暫停", s.until_state(S.HAND_LOST, 1.0) and s.arm.paused and s.arm.holding)
    s.step(1.0)
    s.hands = [_mk_hand((660, 370))]
    check("5 秒內手回來 → 繼續遞交", s.until_state(S.APPROACH, 1.0))
    s.until_state(S.INSERT, 10)
    s.hands = []
    s.until_state(S.HAND_LOST, 1.0)
    check("超過 5 秒 → 放到中立區", s.until_state(S.DROP_NEUTRAL, 6.0))
    check("「器械已放置於中立區」→ 待命",
          s.until_state(S.IDLE, 15) and "器械已放置於中立區" in s.sp.said and s.flow.stats["neutral"] == 1)

    print("== 7. 強制鬆手 ==")
    s = _Sim()
    s.insts = [_mk_inst("scissors", (150, 300))]
    s.voice("剪刀")
    s.until_state(S.WAIT_HAND)
    s.flow.on_double_tap()
    check("等待伸手時踩兩下 → 不動作", s.flow.state == S.WAIT_HAND)
    s.hands = [_mk_hand((640, 360))]
    s.until_state(S.CONFIRM, 15)
    s.flow.on_double_tap()
    check("確認握住時踩兩下 →「即將放手」", s.flow.state == S.FORCE and s.sp.said[-1] == "即將放手")
    check("鬆開夾爪 → 待命", s.until_state(S.IDLE, 10) and s.arm.holding is None and s.flow.stats["forced"] == 1)

    print("== 8. 拿走醫師手上的器械 ==")
    s = _Sim()
    s.hands = [_mk_hand((640, 360), fist=True)]
    s.insts = [_mk_inst("scissors", (650, 365))]
    s.voice("拿走器械")
    check("「正在拿走器械」", s.flow.state == S.TB_MOVE and s.sp.said[-1] == "正在拿走器械")
    check("夾住 →「已握緊，請鬆手」", s.until_state(S.TB_WAIT, 10) and s.sp.said[-1] == "已握緊，請鬆手")
    s.step(1.0)
    check("醫師還握著 → 等待", s.flow.state == S.TB_WAIT)
    s.hands = [_mk_hand((640, 360), fist=False)]
    check("醫師鬆手 → 送到已使用區", s.until_state(S.TB_TO_USED, 1.0))
    check("回待命", s.until_state(S.IDLE, 15) and s.flow.stats["returned"] == 1 and s.arm.holding is None)
    s.hands = [_mk_hand((640, 360), fist=True)]
    s.voice("拿走器械")
    s.until_state(S.TB_WAIT, 10)
    check("5 秒沒鬆手 → 鬆爪「請再試一次」", s.until_state(S.TB_ABORT, 6.0) and s.sp.said[-1] == "請再試一次")
    check("回待命", s.until_state(S.IDLE, 10) and s.arm.holding is None)

    print("== 9. 空檔收中立區 / 銳器 ==")
    s = _Sim(auto_collect=True)
    s.insts = [_mk_inst("scissors", (1100, 150))]
    s.hands = [_mk_hand((1080, 160), fist=True)]
    s.step(3.0)
    check("手還在器械旁 → 不收", s.flow.state == S.IDLE)
    s.hands = []
    check("手離開、器械靜止 2 秒 → 自動收", s.until_state(S.COLLECT, 4.0))
    check("送到已使用區後回待命", s.until_state(S.IDLE, 20) and s.flow.stats["collected"] == 1)
    s.step(3.0)
    check("冷卻時間內不重複收同一位置", s.flow.state == S.IDLE)
    s = _Sim(auto_collect=True)
    s.voice("手術刀")
    check("手術刀尚未訓練 → 不動作、說明原因", s.flow.state == S.IDLE and "尚未訓練" in s.sp.said[-1])
    scalpel = SPEC_BY_KEY["scalpel"]
    scalpel.yolo, SPEC_BY_YOLO["scalpel"] = "scalpel", scalpel       # 模擬：之後訓練了手術刀類別
    s.insts = [_mk_inst("scalpel", (150, 400))]
    s.voice("手術刀")
    check("銳器（語音＋影像都符合）→ 直接放中立區", s.flow.state == S.SHARP)
    check("「手術刀已放在中立區」→ 待命", s.until_state(S.IDLE, 20) and "手術刀已放在中立區" in s.sp.said[-1])
    s.insts = [_mk_inst("scalpel", s.flow._mm2px(*NEUTRAL_DROP_MM))]
    s.step(4.0)
    check("機器人放的銳器（等醫師拿）→ 不會被收走", s.flow.state == S.IDLE)
    s.insts = []
    s.step(2.0)
    s.insts = [_mk_inst("scalpel", s.flow._mm2px(*NEUTRAL_DROP_MM))]
    check("醫師拿走後又放回 → 收到已使用區", s.until_state(S.COLLECT, 4.0))
    scalpel.yolo = None                                               # 還原
    SPEC_BY_YOLO.pop("scalpel", None)

    print("== 10. 語音失敗、找不到器械、急停 ==")
    s = _Sim()
    s.flow.on_voice({"ok": False, "reason": "音量太小"})
    check("辨識失敗 → 嘟嘟 +「請再說一次」", s.snd.errors == 1 and s.sp.said[-1] == "請再說一次")
    s.voice("你好")
    check("沒有對應口令 → 嘟嘟 +「未有符合器械，請再說一次」", s.snd.errors == 2 and s.sp.said[-1] == "未有符合器械，請再說一次")
    s.voice("剪刀")
    check("語音符合但盤中沒看到剪刀 → 不動作「盤中找不到剪刀」",
          s.flow.state == S.IDLE and s.sp.said[-1] == "盤中找不到剪刀")
    s.insts = [_mk_inst("marker_pen", (150, 300))]
    s.voice("剪刀")
    check("盤中只有麥克筆、說剪刀 → 器具不符，不動作", s.flow.state == S.IDLE and s.sp.said[-1] == "盤中找不到剪刀")
    s.voice("持針器")
    check("持針器（獨立器械，尚未訓練）→ 不動作", s.flow.state == S.IDLE and "持針器尚未訓練" in s.sp.said[-1])
    s.insts = [_mk_inst("scissors", (150, 300))]
    s.voice("剪刀")
    s.until_state(S.WAIT_HAND)
    s.hands = [_mk_hand((640, 360))]
    s.until_state(S.APPROACH, 1.0)
    s.flow.estop()
    pose0 = s.arm.pose()
    s.step(1.0)
    check("軟體急停 → 手臂不再移動、忽略語音", s.arm.pose() == pose0 and s.flow.state == S.ESTOP)
    s.flow.reset_estop()
    check("解除急停（手上有器械）→ 放到中立區", s.flow.state == S.DROP_NEUTRAL)
    check("回待命", s.until_state(S.IDLE, 20))

    print("== 11. 中英文自動切換 ==")
    for text, kind, key in [("scissors", "instrument", "scissors"), ("cancel", "cancel", None),
                            ("no, I want the marker", "redirect", "marker"), ("take back the instrument", "take_back", None),
                            ("needle nose pliers", "instrument", "pliers"), ("hello", "none", None)]:
        c = parse_command(text)
        check(f"「{text}」→ {kind}{'/' + key if key else ''}",
              c.kind == kind and (key is None or (c.spec is not None and c.spec.key == key)))
    s = _Sim()
    check("一開始用中文", s.flow.lang == "zh")
    s.insts = [_mk_inst("scissors", (150, 300))]
    s.voice("scissors", "en")
    check("聽到英文 → 切換成英文，用英文複誦「scissors」", s.flow.lang == "en" and s.sp.said[-1] == "scissors")
    s.voice("取消", "zh")
    check("又聽到中文 → 切回中文「已取消」", s.flow.lang == "zh" and s.sp.said[-1] == "已取消")
    s.until_state(S.IDLE, 15)
    s.voice("hello", "en")
    check("英文沒有對應口令 → 英文「No matching instrument…」", s.sp.said[-1].startswith("No matching instrument"))
    s.insts = []
    s.voice("marker pen", "en")
    check("英文器械名稱代入句子 →「I can't find the marker pen on the tray」",
          s.sp.said[-1] == "I can't find the marker pen on the tray")
    s.flow.on_voice({"ok": False, "reason": "音量太小"})
    check("辨識失敗時維持目前語言（英文）", s.flow.lang == "en" and s.sp.said[-1] == "Please say that again")

    n_ok = sum(1 for _, ok in results if ok)
    print(f"\n結果：{n_ok}/{len(results)} 通過")
    return n_ok == len(results)


# =============================================================================
# 16. GUI 主程式（暗色 Tkinter）
# =============================================================================
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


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
            return ImageFont.truetype(c, size)
        except Exception:  # noqa: BLE001
            continue
    return ImageFont.load_default()


def bgr2rgb(c):
    return c[2], c[1], c[0]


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
        if sys.platform == "win32":
            try:
                self.state("zoomed")
            except tk.TclError:
                pass
        self.fullscreen = False

        self.log_q, self.ui_q = queue.Queue(), queue.Queue()
        self.geo = TableMap(CALIB_IMG_NORM, CALIB_TABLE_MM)
        self.builder = PerceptionBuilder()
        self.frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        self.perc = Perception.empty(time.time())
        self.mock_cam = False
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
        self.flow = FlowController(self.arm, self.speaker, self.sound, self.geo, log=self.log)
        self.pedal = PedalDetector()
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
        s.map("TCheckbutton", background=[("active", BG)])
        s.configure("TButton", background="#3c3c3c", foreground=FG, borderwidth=0)
        s.map("TButton", background=[("active", "#505050")])
        s.configure("TCombobox", fieldbackground="#3c3c3c", background="#3c3c3c", foreground=FG, arrowcolor=FG)
        s.configure("Horizontal.TScale", background=BG, troughcolor="#3c3c3c")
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
        self.video.bind("<ButtonRelease-1>", lambda e: setattr(self, "mouse_down", False))

        c1 = ttk.Frame(left, padding=(0, 6))
        c1.grid(row=1, column=0, sticky="ew")
        self.mirror_var = tk.BooleanVar(value=MIRROR_DEFAULT)
        self.side_var = tk.BooleanVar(value=True)
        self.flip_var = tk.BooleanVar(value=False)
        self.smooth_var = tk.DoubleVar(value=SMOOTH_DEFAULT)
        for text, var in (("鏡像", self.mirror_var), ("檢查掌心朝向", self.side_var), ("掌心/手背反轉", self.flip_var)):
            ttk.Checkbutton(c1, text=text, variable=var, takefocus=0).pack(side="left", padx=(0, 8))
        ttk.Label(c1, text="平滑").pack(side="left")
        ttk.Scale(c1, from_=0.0, to=1.0, variable=self.smooth_var, length=100, takefocus=0).pack(side="left", padx=(4, 12))
        self.inst_on = tk.BooleanVar(value=True)
        ttk.Checkbutton(c1, text="器械辨識", variable=self.inst_on, takefocus=0).pack(side="left")
        ttk.Label(c1, text="conf").pack(side="left", padx=(8, 2))
        self.inst_conf = tk.DoubleVar(value=YOLO_CONF_DEFAULT)
        ttk.Scale(c1, from_=0.05, to=0.95, variable=self.inst_conf, length=80, takefocus=0).pack(side="left")
        ttk.Label(c1, text="imgsz").pack(side="left", padx=(8, 2))
        self.inst_imgsz = tk.StringVar(value=YOLO_IMGSZ_DEFAULT)
        ttk.Combobox(c1, textvariable=self.inst_imgsz, values=["640", "960", "1280"], state="readonly",
                     width=5, takefocus=0).pack(side="left")
        ttk.Button(c1, text="選擇權重", command=self.choose_weight, takefocus=0).pack(side="left", padx=8)
        ttk.Button(c1, text="全螢幕 (F11)", command=self.toggle_fullscreen, takefocus=0).pack(side="left")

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
        self._label(f, self.info_var, 9, DIM, lines=3)

        f = self._card(right, "空白鍵 / 語音", "#29b6f6")
        row = tk.Frame(f, bg=PANEL)
        row.pack(fill="x")
        self.pedal_var = tk.StringVar(value="空白鍵：待命")
        self.pedal_lbl = tk.Label(row, textvariable=self.pedal_var, bg="#333", fg="white", width=16,
                                  font=(FONT_FAMILY, self.fs(12), "bold"), pady=4)
        self.pedal_lbl.pack(side="left")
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
                      "Mock 掌心：滑鼠＝掌心、按住左鍵＝握住、Q/E 旋轉").pack(fill="x")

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
        return isinstance(w, tk.Entry)

    def _video_press(self, e):
        self.focus_set()                       # 把焦點從輸入框移走，空白鍵才會觸發說話
        self.mouse_down = True

    def _rotate_mock(self, d):
        if self.mock_cam:
            self.mock_angle = wrap_deg(self.mock_angle + d)

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        self.attributes("-fullscreen", self.fullscreen)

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
        for ev in self.pedal.press(t):
            self._on_pedal(ev)

    def _pedal_release(self, t):
        for ev in self.pedal.release(t):
            self._on_pedal(ev)

    def _on_pedal(self, ev):
        kind, _ = ev
        if kind == "LONG_START":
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
        self.rec_phase = "待命"
        self.last_voice = res
        if res.get("ok"):
            lang = LANG_NAME.get(res.get("lang"), "")
            self.voice_text_var.set(f"{'[' + lang + '] ' if lang else ''}「{res['text']}」 信心 {res.get('conf', 0) * 100:.0f}%")
        else:
            self.voice_text_var.set(f"辨識失敗：{res.get('reason', '')}")
        self.flow.last_cmd = None
        self.flow.on_voice(res)
        cmd = self.flow.last_cmd
        if not res.get("ok"):
            self.cmd_var.set("未辨識到語音，請再說一次")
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
            self.log(f"無法匯入 ultralytics：{ULTRA_ERR} → 器械改用 Mock", "warn")
            self._use_inst_mock()
            return
        path = os.path.join(HERE, WEIGHT_FILE)
        if os.path.exists(path):
            self.load_weight(path)
        else:
            self.log(f"找不到 {WEIGHT_FILE} → 器械改用 Mock（可按「選擇權重」）", "warn")
            self._use_inst_mock()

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
                self.log(f"器械模型載入失敗：{e} → 改用 Mock", "err")
                self._use_inst_mock()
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
        if st == "fail" and not self.mock_cam:
            self.mock_cam = True
            self.log(f"{self.cap.error} → Mock 掌心：滑鼠移動＝掌心、按住左鍵＝握住、Q/E 旋轉", "warn")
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
        self.inst_worker.conf = float(self.inst_conf.get())
        self.inst_worker.imgsz = int(self.inst_imgsz.get())
        self.flow.neutral_auto = self.auto_collect_var.get()

        new = False
        if self.mock_cam:
            if now - self.t_mock_frame >= 1.0 / 30:
                self.t_mock_frame = now
                frame = np.full((FRAME_H, FRAME_W, 3), 40, dtype=np.uint8)
                self.mock_yolo_frame = (frame.copy(), now, False)
                dets, raw = self._current_instruments()
                mp_px = None if self.mouse is None else (self.mouse[0] / self.disp_scale, self.mouse[1] / self.disp_scale)
                self.perc = self.builder.build_mock(now, FRAME_W, FRAME_H, mp_px, self.mouse_down, self.mock_angle,
                                                    dets, inst_mock=bool(raw and raw.get("mock")))
                self.frame, new = frame, True
        else:
            data = self.cap.get()
            if data is not None:
                frame, hands, t = data
                h, w = frame.shape[:2]
                dets, raw = self._current_instruments()
                self.perc = self.builder.build(t, w, h, hands, dets, self.cap.mirror, self.flip_var.get(),
                                               self.side_var.get(), self.smooth_var.get(),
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
        frame = cv2.addWeighted(ov, 0.10, frame, 0.90, 0)
        for name, (x0, y0, x1, y1) in ZONES.items():
            cv2.rectangle(frame, (int(x0 * w), int(y0 * h)), (int(x1 * w) - 1, int(y1 * h) - 1), ZONE_COLORS[name], 2)
            texts.append((int(x0 * w) + 8, int(y0 * h) + 6, name, bgr2rgb(ZONE_COLORS[name]), 22))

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

        # 手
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
                          f"收回 {s['returned']}、自動收 {s['collected']}")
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
        src = "Mock 掌心（滑鼠）" if self.mock_cam else f"攝影機 {CAMERA_INDEX}"
        self._setv(self.status_var, f"影像：{src}｜手 {len(self.perc.hands)} 隻｜器械 {len(self.perc.insts)} 個｜"
                            f"{self.weight_status}｜{self._device_text()}｜語言：{LANG_NAME[self.flow.lang]}｜語音播報：{self.speaker.engine}")

    def _device_text(self):
        m = self.inst_worker.model
        yolo = getattr(m, "device_desc", "YOLO：Mock") if m is not None else "YOLO：未載入"
        return f"{yolo}｜{self.voice.device_desc}"

    # ---------------------------------------------------------------- 關閉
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


# =============================================================================
# 17. 進入點
# =============================================================================
def main():
    if "--mic-test" in sys.argv:
        sys.exit(0 if run_mic_test() else 1)
    if "--selftest" in sys.argv:
        sys.exit(0 if run_selftest() else 1)
    if not TK_OK:
        print(f"[錯誤] 無法匯入 tkinter：{TK_ERR}（Ubuntu 請執行 sudo apt install python3-tk）")
        sys.exit(1)
    App().mainloop()


if __name__ == "__main__":
    main()