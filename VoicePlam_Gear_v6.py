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
  清點：說「準備手術」（REQUIRE_PREP=True 時，沒說就不能叫器械／拿走）→ 掃描盤、記下每種器械的數量（基準）→ 手術中記錄每把器械在哪裡（盤／醫師手上／中立區／已使用區）
              → 說「縫合」→ 再掃描盤與中立區核對 → 有器械未收回或盤中少了 →「嘟嘟」＋說出是哪一把
              ※ 只是輔助提醒，不能取代人工清點；只涵蓋影像模型認得的器械（看不到紗布、縫針）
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
    pip install faster-whisper SpeechRecognition pyaudio pyttsx3 edge-tts huggingface_hub
  語音模型：預設用聯發科 Breeze-ASR-25（台灣華語、直接輸出繁體），第一次執行自動下載到 models/breeze-asr-25（約 1.5 GB）
    沒網路時可在別台電腦手動下載後，把整個 models 資料夾複製過來：
    hf download shdennlin/breeze-asr-25-ct2 --include "int8_float16/*" --local-dir models/breeze-asr-25
  機器人語音（Ubuntu）：sudo apt install mpg123 espeak-ng speech-dispatcher

Linux（Ubuntu）修改（v5.2）：
  * 攝影機改用 V4L2 + MJPG（CAP_ANY 開 1280×720 常常只剩 5～10 fps）；V4L2 打不開會自動改回 CAP_ANY
  * 畫面文字：Noto Sans CJK 的 .ttc 自動挑「繁中 TC」字形（預設第 0 個是日文字形，部分字寫法不同）
  * 視窗啟動時最大化（Windows 用 zoomed，Linux 用 -zoomed）
  * .venv 不能從 Windows 複製，要在 Ubuntu 重建；models/、best_s.pt、hand_landmarker.task、sop/、zone_presets/ 可直接複製
  * Linux 檔名分大小寫：best_s.pt、sop/*.md 的大小寫要和程式一致

GPU / CPU：COMPUTE_DEVICE = "auto" 時自動偵測；YOLO 看 PyTorch、Whisper 看 CTranslate2，
           有 GPU 先用 GPU（半精度），載入或推論失敗會自動改回 CPU，狀態列會顯示目前用哪一個。

執行：
    python handover_flow_gui.py              # 開啟 GUI
    python handover_flow_gui.py --selftest   # 不開攝影機／麥克風，只用模擬資料測試整個流程狀態機
    python handover_flow_gui.py --mic-test   # 只測麥克風與 Whisper：列裝置、錄 3 秒、顯示音量與辨識結果
    python handover_flow_gui.py --mock       # 測試流程用：攝影機打不開 → 滑鼠當掌心；沒有權重 → 盤裡一把假剪刀
                                             # 也可只開一種：--mock-hand（滑鼠掌心）／--mock-inst（假器械）
                                             # 沒加這些參數時，攝影機或權重有問題只會顯示紅字錯誤，不會換成假資料；
                                             # 執行中攝影機斷線 → 軟體急停

操作：
    空白鍵 = 腳踏（目前還沒有實體踏板，先用空白鍵代替；之後接 USB 踏板改 PEDAL_KEYSYM 即可）
             按住 0.6 秒 → 開始收音；放開 → 結束；快速按兩下 → 強制鬆手
    ESC = 軟體急停；「解除急停」按鈕恢復
    語音問答（v5，RAG）：問句（怎麼、如何、為什麼、哪裡… / how, what, why…）不動手臂，改成回答問題
             做法類 → 查 sop/*.md（surgical_rag.py）→ 本機 Ollama 一兩句話回答（沒開 Ollama 就直接唸 SOP 原文）
             清點類（還缺哪把、剪刀回來了嗎）→ 查即時清點紀錄；取消／準備手術／縫合 一律比問句優先
             一般對話（v5.1）：不是口令、SOP 也查不到（你好、今天天氣好嗎）→ Ollama 正常聊天（RAG_CHAT）
             串流（v5.1）：LLM 每產生一句就先唸，不等整段寫完；記錄檔會寫「第一句 xxx ms」
             插隊（v5.2）：流程提示會切斷聊天先唸，唸完再接著聊；說「取消」「停止」→ 聊天也停
             暫停（v5.3）：一踩腳踏聊天就暫停（不會被麥克風錄進去），口令辨識、回覆完再接著聊；流程提示不受影響
    結束程式：控制列「⏻ 結束程式」按一下就關閉（先軟體急停再關）（v4 新增）
    全螢幕：F11 或「全螢幕」按鈕；全螢幕時影像右上角有「✕ 結束全螢幕」按鈕（v4 新增）
    器械信心：控制列「器械信心」欄位直接輸入 0.05～0.95 後按 Enter（v4 由滑桿改成輸入欄位），滑鼠移到 ⓘ 看說明
    區域（術前校正）：按「編輯區域」→ 在畫面上拖曳邊／角調整大小、拖曳中間移動 →「完成編輯」→「儲存」
             設定檔都放在 zone_presets/ 資料夾，「另存新設定…」可自己取名（例如 王醫師、3號手術室）
             下拉選單直接切換；下次啟動自動載入上次用的那一個
    播報語速：右側「播報語速」下拉選單（很慢 -30% ～ 很快 +30%），選完自動播一次；「▶ 語音測試」可重播
             語速會跟區域一起存進設定檔，每位醫師各自記住
             只能在待命時編輯；說過「準備手術」後鎖定（術中不能改）
    F（按住）= 模擬醫師拉動器械（夾爪負載；GRIP_REQUIRE_FORCE=True 時才會用到）
    Mock 掌心（要加 --mock 或 --mock-hand，攝影機打不開時才會切換）：滑鼠移動 = 掌心；按住左鍵 = 手握住／握拳；Q/E 旋轉掌心角度
    語言：自動判斷每句話是中文或英文，機器人用同一種語言回覆（一開始中文；VOICE_LANGUAGE 可固定 "zh" / "en"）
    語音：只接受麥克風說的話（沒有手動輸入）；沒裝 faster-whisper / PyAudio 或麥克風打不開時，
          畫面會用紅字寫出原因，按空白鍵只會「嘟嘟」提示。說的話沒有對應口令 → 顯示「未有符合器械」

手臂：
    目前用 SimArm（模擬手臂，畫在影像上），運動採梯形速度曲線。
    接實體手臂（例如 TM 手臂）時，繼承 ArmBase 實作同樣的方法即可，流程程式不用改。
-----------------------------------------------------------------
"""

# =============================================================================
# 0. 匯入（選用套件失敗時不讓整支程式掛掉；要不要用 Mock 由命令列參數決定）
# =============================================================================
import csv
import json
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
from collections import Counter, deque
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
    from tkinter import filedialog, messagebox, simpledialog, ttk
    from PIL import ImageTk
    TK_OK, TK_ERR = True, ""
except Exception as _e:  # noqa: BLE001  （--selftest 不需要 tkinter）
    tk = ttk = filedialog = messagebox = simpledialog = ImageTk = None
    TK_OK, TK_ERR = False, str(_e)

try:
    from ultralytics import YOLO
    ULTRA_OK, ULTRA_ERR = True, ""
except Exception as _e:  # noqa: BLE001
    YOLO = None
    ULTRA_OK, ULTRA_ERR = False, str(_e)

HERE = os.path.dirname(os.path.abspath(__file__))

try:                                   # v5：語音問答（RAG）。沒有這個檔案時問句照舊回「沒有這個口令」
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    import surgical_rag
    RAG_OK, RAG_ERR = True, ""
except Exception as _e:  # noqa: BLE001
    surgical_rag = None
    RAG_OK, RAG_ERR = False, str(_e)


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
# 模擬資料（Mock）只在命令列明確要求時才使用，main() 依參數設定：
#   --mock-hand：攝影機打不開時，改用滑鼠當掌心
#   --mock-inst：找不到 YOLO 權重時，改用盤裡一把假剪刀
#   --mock     ：兩個都開
# 沒加參數時，攝影機／權重有問題 → 紅字錯誤、不動作，絕不偷偷換成假資料（接實體手臂時假資料會讓手臂真的動）
MOCK_HAND = False
MOCK_INST = False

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
WHISPER_MODEL = "breeze"         # "breeze"：聯發科 Breeze-ASR-25（台灣華語、直接輸出繁體、中英混用較準；建議用 GPU）
                                 # 也可填 tiny / base / small / medium（OpenAI 原版，輸出常是簡體）或本機模型資料夾
BREEZE_REPO = "shdennlin/breeze-asr-25-ct2"     # Breeze-ASR-25 轉成 faster-whisper 格式的版本（Hugging Face）
BREEZE_VARIANT = "int8_float16"  # int8_float16：GPU 建議（約 1.5 GB）；float16：VRAM 充足（約 2.9 GB）；int8：純 CPU
BREEZE_DIR = os.path.join(HERE, "models", "breeze-asr-25")   # 第一次執行自動下載到這裡，之後離線使用
TRADITIONAL_CONVERT = False      # False：顯示模型直接輸出的文字（Breeze 本身就是繁體）；True：另外做簡轉繁（保險用）
COMPUTE_DEVICE = "auto"          # "auto"：有 NVIDIA GPU 就用 GPU，沒有或失敗自動改 CPU；也可強制 "cuda" / "cpu"
WHISPER_BEAM_SIZE = 1
VOICE_LANGUAGE = "auto"          # "auto"：每句話自動判斷中文／英文，機器人跟著切換回覆語言；也可固定 "zh" 或 "en"
START_LANG = "zh"                # 一開始用中文
AUTO_LANGS = ("zh", "en")        # 自動判斷只在這兩種語言之間選（短口令讓 Whisper 自由猜，偶爾會猜成日文、粵語等）
LANG_SWITCH_MARGIN = 0.20        # 中英文機率差距小於此值 → 維持目前語言，避免一句話判斷不清就來回亂跳
LANG_NAME = {"zh": "中文", "en": "English"}
WHISPER_VAD_PARAMS = {"min_speech_duration_ms": 100, "speech_pad_ms": 300}
WHISPER_NO_SPEECH_MAX = 0.6      # 片段 no_speech_prob 高於此值 → 丟掉
# 語音信心門檻（畫面上顯示的「信心 %」= Whisper 每段平均 log 機率換算成機率）
# 低於門檻的「叫器械／改拿／拿走／準備手術」→ 嘟嘟＋「請再說一次」，不執行
# 取消、停止、不要 XX、縫合 不受限制：往安全方向的指令，寧可多執行也不能漏掉
#   （「不是，要 XX」信心太低 → 只做取消，不去拿 XX）
# 0.4 是起始值：用 logs/voice_*.csv 看自己講對的口令信心大多多少，再回來調整
VOICE_CONF_MIN = 0.40
VOICE_CONF_GATED = ("instrument", "redirect", "take_back", "prep", "question", "count_q", "chat")
# ---- 語音問答（RAG，v5）----
RAG_ENABLED = True               # False：關掉問答，問句照舊回「沒有這個口令」
RAG_USE_LLM = True               # True：有開 Ollama 就用 LLM 整理答案；沒開會自動改唸 SOP 原文
                                 # False：一律直接唸 SOP 最相關那段（最快、不用裝 Ollama）
RAG_CHAT = True                  # True：不是口令、SOP 也查不到的話 → 交給 Ollama 一般聊天（要 RAG_USE_LLM）
                                 # False：照舊回「沒有這個口令」
CHAT_HOLD_MAX_SEC = 30.0         # 踩腳踏後聊天最多暫停這麼久；正常會在辨識完就恢復，這只是避免卡住的保險
CHAT_MIN_CHARS = 2               # 太短的雜訊（「嗯」「啊」）不聊天，照舊請醫師再說一次
CHAT_IGNORE = ("謝謝觀看", "謝謝收看", "字幕", "訂閱", "點贊", "點讚", "請不吝", "thank you for watching",
               "subscribe")      # Whisper 在安靜或雜音時常見的「幻聽」句子，不要拿去聊天
LANG_RETRY_CHAT_MAX = 8          # 聊天句很長時不用換語言重聽（省一次辨識的時間）；短句才可能是口音被判錯的口令
SAFE_BEFORE_QUESTION = ("prep", "close", "cancel")   # 這些口令比問句優先（往安全方向）
VOICE_LOG_DIR = os.path.join(HERE, "logs")   # 每次啟動一個新檔 voice_年月日_時分秒.csv；每句語音一列，用 Excel 開啟即可排序、篩選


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
    # 英文另外列出 Whisper 常見的拼法／聽錯（sizzors、needlenose、scalpal…），比對前會去掉標點、連字號
    InstSpec("scissors", "剪刀", ("手術剪", "剪刀", "scissors", "scissor", "sizzors", "scissers"), "scissors",
             en="scissors"),
    InstSpec("pliers", "尖嘴鉗", ("尖嘴鉗", "needle nose pliers", "needlenose pliers", "needle nose", "needlenose",
                                 "pliers", "plier", "plyers"),
             "needle_nose_pliers", en="needle nose pliers"),
    InstSpec("needle_holder", "持針器", ("持針器", "needle holder", "needle driver"), None, en="needle holder"),
    InstSpec("marker", "麥克筆", ("麥克筆", "記號筆", "marker pen", "marker", "skin marker"), "marker_pen",
             en="marker pen"),
    InstSpec("scalpel", "手術刀", ("手術刀", "scalpel", "scalpal", "scalple", "surgical knife"), None, True,
             en="scalpel"),
    InstSpec("hemostat", "止血鉗", ("止血鉗", "hemostat", "haemostat", "hemo stat", "kelly"), None, en="hemostat"),
    InstSpec("forceps", "鑷子", ("鑷子", "forceps", "forcep", "tweezers", "tweezer"), None, en="forceps"),
]
USER_ALIASES = {}                # 自訂別名，例如 {"小剪": "scissors"}
SPEC_BY_KEY = {s.key: s for s in INSTRUMENTS}
SPEC_BY_YOLO = {s.yolo: s for s in INSTRUMENTS if s.yolo}

CANCEL_WORDS = ("取消", "不要了", "停止", "停下",
                "cancel", "stop", "never mind", "nevermind", "forget it", "abort")
# 否定（「不是」「no」）：句子裡有否定 + 器械 → 改拿
REJECT_WORDS = ("不是", "不對", "不要", "no", "not", "nope", "wrong", "don't", "dont", "do not")
# 換成（「換成」「instead」）：一定是改拿，不會被當成「不要這個器械」
SWITCH_WORDS = ("換成", "改拿", "改成", "instead", "change to", "switch to", "actually")
NEG_WORDS = REJECT_WORDS + SWITCH_WORDS
# 「不要 XX」「I don't want XX」：否定詞緊接著唯一的器械 → 是拒絕 XX（只取消目前拿的 XX），不是改拿 XX
# 「不是 XX」「No XX」「No, XX」→ 一律改拿 XX（短口令習慣，不靠 Whisper 有沒有加逗號）
REJECT_NOUN_RE = re.compile(
    r"(?:不要|不想要|(?<![a-z'])(?:don't want|dont want|do not want|don't need|do not need|don't give me))"
    r" ?(?:the |a |an |that |this |那個|那把|這個|這把)?$")
TAKE_BACK_WORDS = ("拿走", "收走", "收回", "拿回",
                   "take back", "take it", "take away", "take this", "take that",
                   "remove it", "remove this", "remove the instrument", "i'm done with", "done with this")
LANG_RETRY = True                # 自動判斷語言時：聽不懂（沒有口令）就換另一種語言再辨識一次（台灣口音的短英文常被判成中文）
# 器械清點：「準備手術」掃描盤建立基準 → 手術中記錄每把器械的位置 →「縫合」再掃描一次，確認都收回
PREP_WORDS = ("準備手術", "開始手術", "start case", "start surgery")
CLOSE_WORDS = ("縫合", "逢合", "縫和", "closing", "close up", "start closing", "clothing")   # 逢合／縫和：同音聽錯；clothing：closing 常見聽錯
COUNT_SCAN_SEC = 1.5             # 掃描需要「手不在盤／中立區上方」的有效時間
COUNT_TIMEOUT_SEC = 6.0          # 最長等待；時間到仍沒有足夠有效畫面 → 請醫師把手移開
REQUIRE_PREP = True              # True：沒說「準備手術」（還沒有清點基準）→ 叫器械、拿走、自動收中立區都不動作
                                 #       避免基準建立前拿走的器械不被清點、縫合時誤報「數量相符」
                                 # False：測試用，跟以前一樣隨時都能叫器械（清點只記錄準備手術之後的動作）
ZH2EN = {s.zh: s.en for s in INSTRUMENTS}
ZH2EN["器械"] = "instrument"

# ---- 1-4 器械關鍵點（沿用程式 B）----
WEIGHT_FILE = "best_s.pt"
YOLO_CONF_DEFAULT = 0.5
INST_CONF_MIN, INST_CONF_MAX = 0.05, 0.95   # 介面「器械信心」欄位可輸入的範圍
INST_CONF_HELP = (
    "器械信心門檻（YOLO conf）\n"
    "影像模型看到一把器械時，會給一個 0～1 的把握程度。\n"
    "低於這個門檻 → 當作沒看到（不畫框、不算進盤中、不能叫）。\n\n"
    "調高（例如 0.7）：比較不會把別的東西認成器械，但光線差、被遮住時容易漏掉。\n"
    "調低（例如 0.3）：比較抓得到，但比較容易認錯。\n\n"
    f"預設 {YOLO_CONF_DEFAULT:.2f}。可直接輸入數字按 Enter，或用上下箭頭每次 ±0.05。\n"
    "※ 這是影像辨識的門檻，和語音的「信心 %」無關。")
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
SMOOTH_HELP = (
    "掌心平滑（0.0～1.0）\n"
    "MediaPipe 每一幀算出的掌心位置、角度會微微抖動，這裡用 One Euro 濾波把它穩下來。\n\n"
    "調高（例如 0.8）：掌心點、方向箭頭比較穩，比較快達到「穩定」，但手移動時會慢半拍跟上。\n"
    "調低（例如 0.3）：反應快、跟得緊，但點會抖，比較難連續 15 幀判定穩定。\n"
    "0 = 幾乎不平滑；1 = 最平滑。\n\n"
    f"預設 {SMOOTH_DEFAULT:.1f}。直接輸入數字按 Enter，或用上下箭頭每次 ±0.1。")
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
DEFAULT_ZONES = dict(ZONES)      # 預設值（「還原預設」用）；實際使用的 ZONES 啟動時會被 zones.json 覆蓋
ZONES_DIR = os.path.join(HERE, "zone_presets")  # 區域設定檔專用資料夾：每位醫師／每間手術室一個 .json，檔名自己取
ZONES_FILE = os.path.join(ZONES_DIR, "預設.json")  # 沒有「上次使用」紀錄時，啟動載入這個檔
ZONES_LAST = os.path.join(ZONES_DIR, ".last")     # 記住上次使用的設定檔名稱（隱藏檔），下次啟動自動載入
ZONE_MIN_SIZE = 0.05             # 每一區的最小寬、高（正規化座標，0.05 = 畫面的 5%）
ZONE_GRAB_PX = 14                # 編輯區域時，滑鼠離邊／角多近（螢幕像素）算抓到
ZONE_LOCK_AFTER_PREP = True      # True：說過「準備手術」後就鎖定區域，術中不能再改（避免清點、遞交判斷錯亂）
ZONE_COLORS = {"盤": (200, 160, 60), "遞交區": (80, 200, 80), "中立區": (40, 40, 235), "已使用區": (150, 150, 150)}  # BGR（中立區＝紅色）
ZONE_LINE_W = 6                  # 區域框線粗細（像素，1280×720 畫面上）
ZONE_FILL_ALPHA = 0.10           # 區域底色透明度（0 = 不上色）
ZONE_LABELS = {"盤": "盤 tray", "遞交區": "遞交區 handover", "中立區": "中立區 neutral", "已使用區": "已使用區 used"}  # 畫面上顯示的名稱
HANDOVER_ZONE, TRAY_ZONE, NEUTRAL_ZONE = "遞交區", "盤", "中立區"
# 只有掌心在這些區域的手才會參與流程判斷、畫在畫面上（遞交、握住、拿走都在遞交區）
# 其他區域的手不畫、不拿來遞交，但「中立區自動收」仍會檢查所有手，手還在器械旁就不收（安全）
HAND_ZONES = (HANDOVER_ZONE,)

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
TAKEBACK_LEAVE_MIN_SEC = 0.15  # 拿走器械：最後看到手時已「鬆開」至少這麼久，手才離開畫面 → 算「鬆手後抽手」
                               # （只閃一幀「張開」就不見 → 不算；避免偵測閃爍被當成鬆手）
TAKEBACK_HIDDEN_REMIND_SEC = 4.0   # 拿走器械：看不到手、無法確認鬆手時，多久提醒一次
NEUTRAL_AUTO_COLLECT = True    # 空檔自動收中立區
NEUTRAL_STABLE_SEC = 2.0       # 器械在中立區靜止多久才算「放下」
NEUTRAL_STILL_PX = 12.0
NEUTRAL_HAND_CLEAR_PX = 150.0  # 手離器械至少這麼遠
NEUTRAL_MATCH_PX = 80.0
NEUTRAL_COOLDOWN_SEC = 10.0    # 收過的位置冷卻時間（模擬手臂無法真的移走器械時避免重複收）
OFFER_GRACE_SEC = 2.0          # 機器人剛放到中立區的器械，至少保護這麼久
OFFER_GONE_SEC = 1.5           # 該器械連續消失這麼久 → 視為醫師已拿走

# ---- 1-10 機器人說的話（短句：像刷手護理師一樣回，常用的 2～4 個字；舊的長句見版本紀錄）----
SAY = {
    "repeat": "{name}",
    "not_found": "盤中沒有{name}",
    "not_trained": "{name}未訓練",
    "arrived": "請手心朝上",
    "remind_hand": "請伸手到遞交區",
    "out_of_reach": "太遠，請靠近",
    "handed": "交給您",
    "remind_grip": "請握住手把",
    "canceled": "已取消",
    "redirect": "改拿{name}",
    "nothing": "沒有可取消的",
    "not_current": "目前是{name}",
    "nothing_named": "沒有在拿{other}",
    "hand_lost": f"看不到手，{int(HAND_LOST_TIMEOUT)}秒後放中立區",
    "placed_neutral": "已放中立區",
    "sharp_placed": "{name}在中立區，小心",
    "force": "放手",
    "taking": "拿走中",
    "gripped": "請鬆手",
    "retry": "請再試一次",
    "no_hand_tb": "看不到器械",
    "tb_lost": "看不到手，停止",
    "tb_hidden": "看不到手，請把手留在畫面中",
    "say_again": "請再說一次",
    "no_match": "沒有這個口令",
    "busy": "正在拿{name}",
    "wait_done": "請稍等",
    "queued": "下一個{name}",
    "estop_holding": "放到中立區",
    "count_base": "清點基準：{items}",
    "count_empty": "盤中沒有器械",
    "count_blocked": "請把手移開盤",
    "count_ok": "清點完成，數量相符",
    "count_bad": "清點不符：{items}",
    "count_no_base": "請先說準備手術",
}

SAY_EN = {
    "repeat": "{name}",
    "not_found": "No {name} on tray",
    "not_trained": "{name} not trained",
    "arrived": "Palm up, please",
    "remind_hand": "Hand in the zone, please",
    "out_of_reach": "Too far. Move closer",
    "handed": "Here you go",
    "remind_grip": "Grip the handle",
    "canceled": "Cancelled",
    "redirect": "{name} instead",
    "nothing": "Nothing to cancel",
    "not_current": "Still {name}",
    "nothing_named": "Not getting {other}",
    "hand_lost": f"Hand lost. Neutral zone in {int(HAND_LOST_TIMEOUT)}",
    "placed_neutral": "In the neutral zone",
    "sharp_placed": "{name} in neutral zone. Careful",
    "force": "Releasing",
    "taking": "Taking it",
    "gripped": "Release, please",
    "retry": "Try again",
    "no_hand_tb": "Can't see it",
    "tb_lost": "Hand lost. Stopped",
    "tb_hidden": "Can't see your hand. Keep it in view",
    "say_again": "Say again",
    "no_match": "Unknown command",
    "busy": "Busy with {name}",
    "wait_done": "Please wait",
    "queued": "{name} next",
    "estop_holding": "To the neutral zone",
    "count_base": "Baseline: {items}",
    "count_empty": "No instruments on tray",
    "count_blocked": "Hands off the tray, please",
    "count_ok": "Count correct",
    "count_bad": "Count mismatch: {items}",
    "count_no_base": "Say start case first",
}
SAY_BY_LANG = {"zh": SAY, "en": SAY_EN}

# ---- 1-10b 機器人講話方式（語音播報）----
TTS_ENGINE = "auto"          # auto：edge → espeak-ng → spd-say → pyttsx3；也可固定 "edge" / "espeak" / "pyttsx3"
# edge：微軟神經網路語音，台灣國語、自然。每句話第一次需要網路產生，之後存在 tts_cache/ 離線播放
EDGE_VOICE = "zh-TW-HsiaoChenNeural"   # 女聲：zh-TW-HsiaoChenNeural / zh-TW-HsiaoYuNeural；男聲：zh-TW-YunJheNeural
EDGE_VOICE_EN = "en-US-JennyNeural"     # 英文：女聲 en-US-JennyNeural / en-US-AriaNeural；男聲 en-US-GuyNeural
EDGE_RATE = "+10%"           # 預設語速：-50% ~ +50%（手術室建議稍快）；執行中可在 GUI「播報語速」下拉選單調整
# 下拉選單的選項（名稱, 百分比）：每 10% 一級，人耳聽得出差別、也不會選到不合理的值
VOICE_RATE_OPTIONS = [("很慢", -30), ("慢", -20), ("稍慢", -10), ("正常", 0), ("稍快", 10), ("快", 20), ("很快", 30)]
VOICE_TEST_TEXT = {"zh": "語音測試。剪刀，請手心朝上，交給您。",
                   "en": "Voice test. Scissors. Palm up, please. Here you go."}
EDGE_PITCH = "+0Hz"          # 音高：-20Hz 較低沉 ~ +20Hz 較明亮
EDGE_VOLUME = "+0%"          # 音量：-50% ~ +50%
TTS_KEEP_CACHE = False       # False：每句播完就刪掉，不留任何語音檔（每次播報都要連網，約慢 0.5~1 秒）
                             # True ：存在 tts_cache/，同一句第二次起離線秒播
TTS_CACHE_DIR = os.path.join(HERE, "tts_cache")
EDGE_PREWARM_GAP_SEC = 1.5   # 背景預先產生台詞時，每句間隔（太密集容易被限流）
# espeak-ng（離線備援，聲音較機械）
ESPEAK_VOICE = "cmn+f3"      # cmn 普通話；+f1~f5 女聲、+m1~m7 男聲
ESPEAK_VOICE_EN = "en-us+f3"  # 英文
ESPEAK_SPEED = 150           # 「正常」語速時每分鐘字數；其他語速按百分比換算（+10% → 165）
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


def parse_mock_flags(argv):
    """命令列 → (MOCK_HAND, MOCK_INST)"""
    both = "--mock" in argv
    return both or "--mock-hand" in argv, both or "--mock-inst" in argv


def in_workspace(x, y, tol=0.0):
    x0, y0, x1, y1 = WORKSPACE_MM
    return x0 - tol <= x <= x1 + tol and y0 - tol <= y <= y1 + tol


# ---- 區域設定檔（JSON）：讀、寫、檢查 ----
def zones_to_json(zones, voice_rate=None):
    """zones → 要寫進 JSON 的內容（座標取到小數第 4 位）；voice_rate：這位醫師的播報語速（百分比）"""
    data = {"version": 1, "zones": {k: [round(float(c), 4) for c in v] for k, v in zones.items()}}
    if voice_rate is not None:
        data["voice_rate"] = rate_str(voice_rate)
    return data


def parse_zones(data):
    """JSON 內容 → zones dict；四個區都要有，每區 [x0, y0, x1, y1]；格式錯誤丟 ValueError"""
    raw = data.get("zones", data) if isinstance(data, dict) else None
    if not isinstance(raw, dict):
        raise ValueError("格式錯誤：找不到 zones")
    out = {}
    for name in DEFAULT_ZONES:
        v = raw.get(name)
        if not (isinstance(v, (list, tuple)) and len(v) == 4):
            raise ValueError(f"缺少「{name}」或格式不是 [x0, y0, x1, y1]")
        out[name] = tuple(float(c) for c in v)
    return out


def zone_problems(zones, geo=None):
    """
    檢查區域設定是否合理 → 問題清單（空的 = 沒問題）
      1. 每區都在畫面內、左上角 < 右下角
      2. 每區寬高至少 ZONE_MIN_SIZE
      3. 任兩區不能重疊（重疊時 zone_of 只會算到第一區，器械位置會判錯）
      4. 有 geo（Homography）時：遞交區四個角都要在手臂可到的範圍 WORKSPACE_MM 內
    """
    probs = []
    for name, (x0, y0, x1, y1) in zones.items():
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            probs.append(f"{name}超出畫面")
        elif x1 - x0 < ZONE_MIN_SIZE - 1e-6 or y1 - y0 < ZONE_MIN_SIZE - 1e-6:
            probs.append(f"{name}太小")
    names = list(zones)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ax0, ay0, ax1, ay1 = zones[a]
            bx0, by0, bx1, by1 = zones[b]
            ow = min(ax1, bx1) - max(ax0, bx0)
            oh = min(ay1, by1) - max(ay0, by0)
            if ow > 1e-4 and oh > 1e-4:
                probs.append(f"{a}與{b}重疊")
    if geo is not None and HANDOVER_ZONE in zones:
        x0, y0, x1, y1 = zones[HANDOVER_ZONE]
        if not all(in_workspace(*geo.px2mm(u, v, 1.0, 1.0), tol=1.0)
                   for u, v in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))):
            probs.append("遞交區超出手臂可到範圍")
    return probs


def load_zones_file(path, geo=None):
    """讀 JSON 區域設定檔 → zones；檔案壞掉或設定不合理丟 ValueError（不會改到目前的 ZONES）"""
    with open(path, "r", encoding="utf-8") as f:
        zones = parse_zones(json.load(f))
    probs = zone_problems(zones, geo)
    if probs:
        raise ValueError("；".join(probs))
    return zones


def save_zones_file(path, zones, voice_rate=None):
    """先寫暫存檔再改名：寫到一半當機也不會留下壞掉的設定檔"""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(zones_to_json(zones, voice_rate), f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def rate_pct(text, default=10):
    """"+10%" / "-20%" / 10 → 10；格式不對回傳 default"""
    if isinstance(text, (int, float)):
        return int(text)
    m = re.fullmatch(r"\s*([+-]?\d+)\s*%?\s*", str(text or ""))
    return int(m.group(1)) if m else default


def rate_str(pct):
    """10 → "+10%"（edge-tts 的格式）"""
    return f"{int(pct):+d}%"


def rate_label(pct):
    """10 → "稍快 (+10%)"：下拉選單顯示用；不在選項裡的值（設定檔手動改過）也照樣顯示"""
    for name, p in VOICE_RATE_OPTIONS:
        if p == int(pct):
            return f"{name} ({rate_str(p)})"
    return f"自訂 ({rate_str(pct)})"


def read_voice_rate(path):
    """設定檔裡的語速；舊版設定檔沒有這一欄 → None（維持目前語速）"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            v = json.load(f).get("voice_rate")
    except Exception:  # noqa: BLE001
        return None
    if v is None:
        return None
    p = rate_pct(v, None)
    return None if p is None else max(-50, min(50, p))


def zone_preset_name(text):
    """
    使用者輸入的名稱 → 安全的檔名（不含 .json）：
    去掉 Windows / Linux 不能用在檔名的字元 \\ / : * ? " < > |，前後空白與點；空的回傳 ""
    例：「王醫師 / 3號房」→「王醫師 _ 3號房」
    """
    name = re.sub(r'[\\/:*?"<>|\r\n\t]', "_", (text or "").strip())
    name = name.strip(" .")
    if name.lower().endswith(".json"):
        name = name[:-5].strip(" .")
    return name


def list_zone_presets(folder=None):
    """資料夾裡所有區域設定檔的名稱（不含 .json），依名稱排序"""
    folder = folder or ZONES_DIR
    if not os.path.isdir(folder):
        return []
    return sorted(f[:-5] for f in os.listdir(folder)
                  if f.lower().endswith(".json") and not f.startswith("."))


def preset_path(name, folder=None):
    return os.path.join(folder or ZONES_DIR, name + ".json")


def read_last_preset(folder=None):
    """上次使用的設定檔完整路徑；沒有紀錄或檔案已刪除回傳 None"""
    last = os.path.join(folder or ZONES_DIR, ".last")
    try:
        with open(last, "r", encoding="utf-8") as f:
            p = f.read().strip()
    except OSError:
        return None
    if p and not os.path.isabs(p):              # 資料夾內的檔案只記檔名，整個專案搬到別台電腦也能用
        p = os.path.join(folder or ZONES_DIR, p)
    return p if p and os.path.exists(p) else None


def write_last_preset(path, folder=None):
    folder = folder or ZONES_DIR
    os.makedirs(folder, exist_ok=True)
    p = os.path.abspath(path)
    if os.path.dirname(p) == os.path.abspath(folder):
        p = os.path.basename(p)
    with open(os.path.join(folder, ".last"), "w", encoding="utf-8") as f:
        f.write(p)


def hex_to_bgr(h):
    h = h.lstrip("#")
    return int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16)


# Whisper 中文常輸出簡體字（缝合、镊子、准备手术）→ 比對前轉成繁體。只列口令裡用到、簡繁不同的字，不需要額外套件
S2T = str.maketrans("个准号备对开换术笔缝记这针钳镊麦", "個準號備對開換術筆縫記這針鉗鑷麥")
_OPENCC = None


def to_traditional(text):
    """
    整句轉成台灣繁體（畫面顯示、紀錄都用繁體）：
      有裝 OpenCC（pip install opencc-python-reimplemented）→ s2twp 整句轉換，連用詞一起轉成台灣用法
      沒裝 → 只用上面的 S2T 表轉口令會用到的字（比對口令不受影響，但其他字可能還是簡體）
    """
    global _OPENCC
    if not text:
        return text
    if _OPENCC is None:
        _OPENCC = False
        try:
            from opencc import OpenCC
            for cfg in ("s2twp", "s2twp.json"):        # opencc-python-reimplemented 用 s2twp；官方 opencc 套件用 s2twp.json
                try:
                    _OPENCC = OpenCC(cfg)
                    break
                except Exception:  # noqa: BLE001
                    continue
        except Exception:  # noqa: BLE001
            pass
    if _OPENCC:
        try:
            return _OPENCC.convert(text)
        except Exception:  # noqa: BLE001
            pass
    return text.translate(S2T)


def traditional_engine():
    to_traditional("测")
    return "OpenCC（台灣繁體）" if _OPENCC else "內建簡繁表（只含口令用字；完整轉換請 pip install opencc-python-reimplemented）"


def normalize_text(text):
    """
    比對前的統一格式（中英文都適用）：
      小寫；彎引號 ’ → '；句讀（，。,.!?、；：）一律變成「,」（保留停頓，用來分辨「No, scissors」與「No scissors」）；
      其他符號（連字號 needle-nose、括號、引號）→ 空白；多個空白合併
    """
    t = (text or "").lower().replace("’", "'").replace("‘", "'").translate(S2T)
    t = re.sub(r"\s*[，。,.!?！？、；;：:…]+\s*", ",", t)
    t = re.sub(r"[^\w',]+", " ", t)
    t = re.sub(r" +", " ", t)
    return t.strip(" ,")


_CJK_RE = re.compile(r"[㐀-鿿豈-﫿]")
_LATIN_RE = re.compile(r"[A-Za-z]")


def text_lang(text):
    """
    辨識出來的文字是中文還是英文 → "zh" / "en" / None（沒有文字）
    有任何中文字 → 中文（「我要 scissors」是用中文在講）；只有英文字母 → 英文
    比 Whisper 的語言偵測可靠：Breeze 中英混用模型對英文也常判「中文 99%」，
    但它會把英文直接寫成英文字母（scissors），看文字就知道說的是哪種語言
    """
    if _CJK_RE.search(text or ""):
        return "zh"
    if _LATIN_RE.search(text or ""):
        return "en"
    return None


def _is_ascii_word(w):
    return bool(w) and all(ord(c) < 128 for c in w)


def has_word(norm, w):
    """
    norm 中有沒有 w。中文：一般子字串；英文：前後不能接英文字母
    （避免 no ⊂ nose、not ⊂ note、stop ⊂ nonstop 這類誤判）
    """
    w = normalize_text(w)
    if not _is_ascii_word(w):
        return w in norm
    return re.search(r"(?<![a-z'])" + re.escape(w) + r"(?![a-z])", norm) is not None


def has_any(norm, words):
    return any(has_word(norm, w) for w in words)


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
        if self.kind == "cancel" and self.spec is not None:
            return f"取消：不要{self.spec.zh}"
        return {"cancel": "取消", "take_back": "拿走器械", "prep": "準備手術（建立清點基準）",
                "close": "縫合（清點）", "question": "問句（查 SOP 回答，不動手臂）",
                "count_q": "清點問題（查清點紀錄，不動手臂）",
                "chat": "一般對話（交給 AI 聊天，不動手臂）"}.get(self.kind, f"無效（{self.reason}）")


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
            # 英文關鍵字前面不能接字母（clip applier 不算 plier）；後面可以接（複數 markers、forcepses 也算）
            if not (_is_ascii_word(kw) and i > 0 and "a" <= norm[i - 1] <= "z"):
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
    if has_any(norm, PREP_WORDS):
        return Command("prep", text=text)
    if has_any(norm, CLOSE_WORDS):
        return Command("close", text=text)
    if has_any(norm, NEG_WORDS) and specs:
        # 「不要剪刀」「I don't want the scissors」「no scissors」：否定詞直接接在唯一的器械前面 → 拒絕它 = 取消
        # （原本會被當成「改拿剪刀」，英文的 don't want 更會直接去拿剪刀）
        if len(specs) == 1 and not has_any(norm, SWITCH_WORDS) and REJECT_NOUN_RE.search(norm[:hits[0][0]]):
            return Command("cancel", spec=specs[0], text=text, reason=f"不要{specs[0].zh}")   # spec = 指定要取消的器械
        last = max(hits, key=lambda m: m[0])[2]       # 「不是，要 XX」「No, I want XX」→ 取最後提到的器械
        return Command("redirect", spec=last, text=text)
    if has_any(norm, CANCEL_WORDS):
        return Command("cancel", text=text)
    if has_any(norm, TAKE_BACK_WORDS):
        return Command("take_back", text=text)
    if len(specs) == 1:
        return Command("instrument", spec=specs[0], text=text)
    if len(specs) > 1:
        return Command("ambiguous", text=text, reason="同時聽到多種器械")
    return Command("none", text=text, reason="沒有對應的口令")


def classify_voice(text):
    """
    v5：口令解析 + 問句判斷。順序：
      準備手術／縫合／取消（含「不要 XX」）→ 照原本口令（安全方向優先）
      問句 → question（做法，查 SOP）/ count_q（清點狀態）→ 都不動手臂
      其他 → 照原本口令（叫器械、改拿、拿走…）
    """
    cmd = parse_command(text)
    if not (RAG_ENABLED and RAG_OK) or cmd.kind in SAFE_BEFORE_QUESTION:
        return cmd
    qk = surgical_rag.question_kind(text)
    if qk == "count":
        return Command("count_q", text=text)
    if qk == "sop":
        return Command("question", text=text)
    if cmd.kind == "none" and cmd.reason == "沒有對應的口令" and chat_allowed(text):
        return Command("chat", text=text)
    return cmd


def chat_allowed(text):
    if not (RAG_CHAT and RAG_USE_LLM):
        return False
    t = normalize_text(text)
    if len(re.sub(r"[\s\W_]", "", t)) < CHAT_MIN_CHARS:
        return False
    return not any(w in t for w in CHAT_IGNORE)


def needs_lang_retry(text):
    """自動判斷語言時，這句要不要換另一種語言重聽一次"""
    k = classify_voice(text).kind
    if k == "none":
        return True
    # 聊天句：短句才重聽（「Scissors」被判成中文會變成兩三個怪字），長句就是在聊天，不浪費時間
    return k == "chat" and len(re.sub(r"\s", "", text)) <= LANG_RETRY_CHAT_MAX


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

    兩級優先（v5.2）：流程提示（請鬆手、看不到手、已取消…）一定排在聊天／SOP 回答前面
      正在唸聊天時來了提示 → 立刻切斷聊天 → 唸提示 → 從被切斷的那一句重新唸完聊天
      說「取消」「停止」→ drop_chat()：剩下的聊天不再唸
      踩住腳踏說話（v5.3）→ hold_chat()：聊天暫停；流程提示照樣會唸
      只影響「唸出來的順序」，不碰 LLM 的產生過程與對話記憶（那些在 surgical_rag.py）
      例外：pyttsx3 無法中途切斷，會等正在唸的那一句唸完
    """
    VOICE_KEYS_ZH = ("zh-tw", "zh_tw", "zh-cn", "chinese", "hanhan", "yating", "zhiwei", "huihui", "cmn", "mandarin")

    def __init__(self, log=print):
        self.log = log
        self.rate_pct = rate_pct(EDGE_RATE)        # 播報語速（百分比），所有語音引擎共用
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
        self._q = queue.PriorityQueue()            # (級別, 序號, 文字, 語言, 聊天編號)；級別 0 = 流程提示、1 = 聊天
        self._plock = threading.Lock()             # 保護下面四個變數
        self._seq = 0
        self._chat_id = 0                          # drop_chat() 會加 1，舊編號的聊天句子就作廢
        self._chat_now = False                     # 現在唸的這句是不是聊天
        self._cut = threading.Event()              # 有提示要插隊 → 切斷正在唸的聊天
        self._worker_thread = None
        self._hold_until = 0.0                     # 這個時間之前不唸聊天（踩腳踏說話時）
        threading.Thread(target=self._worker, daemon=True).start()
        if TTS_KEEP_CACHE and self.edge_ok and self.player and TTS_ENGINE in ("auto", "edge"):
            threading.Thread(target=self._prewarm, daemon=True).start()

    def say(self, text, lang="zh", chat=None):
        """chat=None：流程提示，插到所有聊天前面；chat=chat_token()：聊天／SOP 回答，可以被提示切斷"""
        with self._plock:
            self._seq += 1
            self._q.put((0 if chat is None else 1, self._seq, text, lang, chat))
            if chat is None and self._chat_now:
                self._cut.set()

    def chat_token(self):
        """開始回答一題時取得編號，這一題的每一句都帶著它"""
        with self._plock:
            return self._chat_id

    def chat_alive(self, token):
        with self._plock:
            return token == self._chat_id

    def drop_chat(self):
        """剩下的聊天不再唸（醫師說取消／停止）→ 回傳原本有沒有聊天在唸或在排隊"""
        with self._plock:
            had = self._chat_now or any(it[0] == 1 for it in list(self._q.queue))
            self._chat_id += 1
            if self._chat_now:
                self._cut.set()
            return had

    def set_rate(self, pct):
        """改語速：下一句開始生效（正在播的那句不會中斷）"""
        self.rate_pct = max(-50, min(50, int(pct)))

    def clear(self):
        """清掉還沒播的句子（連按語音測試時，不要一句接一句排很久）"""
        try:
            while True:
                self._q.get_nowait()
        except queue.Empty:
            pass

    def hold_chat(self):
        """聊天先暫停：正在唸的那句馬上切斷，恢復後從那一句重新唸。流程提示不受影響"""
        with self._plock:
            self._hold_until = time.time() + CHAT_HOLD_MAX_SEC
            if self._chat_now:
                self._cut.set()

    def resume_chat(self, delay=0.0):
        """聊天可以繼續了（delay：再等幾秒，用在點踩之後，看是不是要踩第二下）"""
        with self._plock:
            self._hold_until = time.time() + delay

    def _wait_hold(self):
        """暫停中而且沒有流程提示要唸 → 在這裡等"""
        while True:
            with self._plock:
                top = self._q.queue[0][0] if self._q.queue else 1
                if time.time() >= self._hold_until or top < 1:
                    return
            time.sleep(0.02)

    def stop(self):
        with self._plock:
            self._seq += 1
            self._q.put((-1, self._seq, None, None, None))

    # ---------------- 可以中途切斷的播放 ----------------
    def _play_cmd(self, cmd, timeout=20):
        """執行外部播放程式；聊天被插隊時立刻停掉 → (returncode, stderr)，被切斷時 returncode = None"""
        if self._cut.is_set():
            return None, b""
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        t_end = time.time() + timeout
        while True:
            try:
                _, err = proc.communicate(timeout=0.03)
                return proc.returncode, err or b""
            except subprocess.TimeoutExpired:
                if self._cut.is_set() or time.time() > t_end:
                    cut = self._cut.is_set()
                    proc.kill()
                    proc.communicate()
                    return (None if cut else -1), b""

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
        self._worker_thread = threading.current_thread()
        while True:
            self._wait_hold()
            item = self._q.get()
            level, _, text, lang, chat = item
            if text is None:
                break
            with self._plock:
                if level == 1:
                    if chat != self._chat_id:                       # 已經被取消的聊天 → 丟掉
                        continue
                    if time.time() < self._hold_until or (self._q.queue and self._q.queue[0][0] == 0):
                        # 剛好踩下腳踏，或剛好有提示進來 → 聊天放回去，等一下再唸
                        self._q.put(item)
                        continue
                self._cut.clear()
                self._chat_now = level == 1
            self.lang = lang
            self.busy = True
            used = None
            for name, fn in self._engines():
                if fn(text):
                    used = name
                    break
                if self._cut.is_set():                              # 被切斷，不是引擎壞掉 → 不要換引擎重唸
                    break
            with self._plock:
                cut = self._chat_now and self._cut.is_set() and used is None
                self._chat_now = False
                self._cut.clear()
                if cut and chat == self._chat_id:
                    self._q.put(item)                               # 序號不變 → 提示唸完後，從這一句接著唸
            if cut:
                self.busy = False
                continue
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

    def _cache_path(self, text, voice):
        import hashlib
        key = f"{voice}|{rate_str(self.rate_pct)}|{EDGE_PITCH}|{EDGE_VOLUME}|{text}"   # 不同語速各存一份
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
            kw = dict(rate=rate_str(self.rate_pct), pitch=EDGE_PITCH, volume=EDGE_VOLUME)
            try:                                  # 新版 edge-tts 有內建重試參數；舊版沒有就用預設
                comm = edge_tts.Communicate(text, voice, max_retries=4, retry_delay=2.0, **kw)
            except TypeError:
                comm = edge_tts.Communicate(text, voice, **kw)
            on_worker = threading.current_thread() is self._worker_thread   # 背景預先產生的不受插隊影響

            async def save():
                task = asyncio.ensure_future(comm.save(tmp))
                t_end = time.time() + 20
                while not task.done():
                    await asyncio.wait({task}, timeout=0.05)
                    cut = on_worker and self._cut.is_set()
                    if not task.done() and (cut or time.time() > t_end):
                        task.cancel()
                        await asyncio.wait({task}, timeout=1.0)
                        if cut:
                            return False
                        raise TimeoutError("產生語音逾時")
                task.result()                     # 有例外就在這裡丟出來
                return True
            if not asyncio.run(save()):           # 聊天還在產生語音就被插隊：不是網路問題，不停用 edge
                try:
                    os.remove(tmp)
                except OSError:
                    pass
                return False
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
                return self._play_cmd(self.player + [path])[0] == 0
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
            return self._play_cmd(self.player + [path])[0] == 0
        except Exception:  # noqa: BLE001
            return False

    def _prewarm(self):
        """把所有固定台詞先產生好（含每個器械名稱），之後播放不用等網路"""
        texts = set()
        for lang, table in SAY_BY_LANG.items():
            voice = self._edge_voice(lang)
            for tpl in table.values():
                keys = set(re.findall(r"\{(\w+)\}", tpl))
                if len(keys) > 1 or "items" in keys:   # 兩個名稱的組合、清點清單 → 用到時才產生
                    continue
                if keys:
                    k = keys.pop()
                    texts.update((tpl.format(**{k: sp.en if lang == "en" else sp.zh}), voice) for sp in INSTRUMENTS)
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
            self.log(f"edge-tts 已預先產生 {made} 句台詞（{EDGE_VOICE}／{EDGE_VOICE_EN}，語速 {rate_str(self.rate_pct)}）", "ok")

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
            engine.setProperty("rate", int(180 * (1 + self.rate_pct / 100)))   # pyttsx3：每分鐘字數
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
              f"$s.Rate = {max(-10, min(10, round(self.rate_pct / 10)))};"   # SAPI 語速 -10 ~ 10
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
                rc, err = self._play_cmd([exe, "-v", voice, "-s", str(int(ESPEAK_SPEED * (1 + self.rate_pct / 100))),
                                          "-p", str(ESPEAK_PITCH), text])
                if rc is None:
                    return False
                if rc == 0 and b"not found" not in err.lower():
                    return True
            except Exception:  # noqa: BLE001
                return False
        return False

    def _spd_say(self, text):
        exe = shutil.which("spd-say")
        if not exe:
            return False
        try:
            rc, _ = self._play_cmd([exe, "-w", "-r", str(self.rate_pct), "-l", "en" if self.lang == "en" else "zh", text])
            if rc is None:                        # spd-say 只是送出請求，真正在唸的是 speech-dispatcher → 要另外叫它停
                subprocess.run([exe, "-C"], timeout=3, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return rc == 0
        except Exception:  # noqa: BLE001
            return False


class ChatPause:
    """
    踩腳踏 ↔ 聊天暫停（v5.3）。暫停：一踩下去；恢復：要同時滿足
      (1) 腳已經放開  (2) 錄到的話都辨識、處理完了
    點踩（強制鬆手的第一下）放開後多等一下再恢復，免得踩第二下時聊天又斷一次
    """

    def __init__(self, speaker):
        self.speaker = speaker
        self.down = False
        self.pending = 0                   # 已開始收音、還沒拿到辨識結果的句數

    def press(self):
        self.down = True
        self.speaker.hold_chat()

    def rec_start(self):
        self.pending += 1

    def release(self):
        self.down = False
        if self.pending == 0:
            self.speaker.resume_chat(delay=PEDAL_DOUBLE_GAP_SEC + 0.1)

    def result(self):
        self.pending = max(0, self.pending - 1)
        if self.pending == 0 and not self.down:
            self.speaker.resume_chat()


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


def find_breeze_dir():
    """在 BREEZE_DIR 底下找含 model.bin 的資料夾：先找指定的版本（int8_float16 等），找不到再找任何一個"""
    if not os.path.isdir(BREEZE_DIR):
        return None
    hits = [dp for dp, _, fn in os.walk(BREEZE_DIR) if "model.bin" in fn and ".cache" not in dp]
    for dp in hits:
        if os.path.basename(dp) == BREEZE_VARIANT:
            return dp
    return hits[0] if hits else None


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
        self.breeze_path = None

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
        # 自動選擇：有 GPU 先試 GPU，任何一步失敗（缺 cuBLAS/cuDNN、顯卡太舊等）就退回下一個方案，最後才用 CPU
        breeze = WHISPER_MODEL == "breeze"
        gpu_plans = ([("cuda", "int8_float16"), ("cuda", "float16")] if breeze and BREEZE_VARIANT != "float16"
                     else [("cuda", "float16")])
        if breeze:
            path = self._prepare_breeze()
            if path is None:
                return None
        if COMPUTE_DEVICE == "cpu":
            plans = [("cpu", "int8")]
        elif COMPUTE_DEVICE == "cuda" or ct2_cuda_count() > 0:
            plans = gpu_plans + [("cpu", "int8")]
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
                name = "Breeze-ASR-25" if breeze else f"Whisper {WHISPER_MODEL}"
                self.device_desc = f"{name}：{device.upper()}（{compute}）"
                trad = f"另外簡轉繁（{traditional_engine()}）" if TRADITIONAL_CONVERT else "模型直接輸出"
                self.log(f"語音模型 {name}，使用 {device.upper()}（{compute}）｜文字：{trad}", "ok")
                if breeze and device == "cpu":
                    self.log("Breeze 模型很大，用 CPU 每句可能要等好幾秒；請確認 GPU 驅動與 CUDA 函式庫", "warn")
                return model
            except Exception as e:  # noqa: BLE001
                last_err = e
                if device == "cuda":
                    self.log(f"語音模型用 GPU（{compute}）失敗，改試下一個方案：{e}", "warn")
        self._to_mock(f"Whisper 載入失敗：{last_err}")
        return None

    def _prepare_breeze(self):
        """找本機的 Breeze 模型；沒有就從 Hugging Face 下載（約 1.5 GB，只需一次）→ 回傳模型資料夾，失敗回傳 None"""
        path = find_breeze_dir()
        if path:
            self.breeze_path = path
            return path
        manual = (f'hf download {BREEZE_REPO} --include "{BREEZE_VARIANT}/*" --local-dir '
                  f'"{BREEZE_DIR}"')
        try:
            from huggingface_hub import snapshot_download
        except Exception:  # noqa: BLE001
            self._to_mock(f"找不到 Breeze 模型，也無法自動下載（缺 huggingface_hub）→ {pip_hint('huggingface_hub')}，"
                          f"或手動執行：{manual}")
            return None
        self.status_msg = f"下載 Breeze-ASR-25（{BREEZE_VARIANT}，約 1.5 GB，只需一次）…"
        self.log(f"本機沒有 Breeze 模型，開始下載到 {BREEZE_DIR}（只需一次）", "info")
        try:
            snapshot_download(BREEZE_REPO, allow_patterns=[f"{BREEZE_VARIANT}/*"], local_dir=BREEZE_DIR)
        except Exception as e:  # noqa: BLE001
            self._to_mock(f"Breeze 模型下載失敗（{e}）→ 確認網路，或手動執行：{manual}")
            return None
        path = find_breeze_dir()
        if path is None:
            self._to_mock(f"下載完成但找不到 model.bin（{BREEZE_DIR}）→ 請手動執行：{manual}")
            return None
        self.breeze_path = path
        return path

    def _load_model(self, WhisperModel, device, compute):
        if WHISPER_MODEL == "breeze":
            self.status_msg = f"載入 Breeze-ASR-25（{device.upper()}）中…"
            return WhisperModel(self.breeze_path, device=device, compute_type=compute)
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
        return self._recognize_x(x, dbfs, dur)

    def _recognize_x(self, x, dbfs, dur):
        """16 kHz 音訊 → 辨識結果。回覆語言（lang）依「辨識出來的文字」決定，見 text_lang()"""
        lang, p_zh = self._pick_lang(x)
        text, conf = self._transcribe_lang(x, lang)
        # 語言判錯的補救：短口令（尤其台灣口音說 scissors）常被判成中文，用中文辨識就變成怪字 → 聽不出口令
        # → 換另一種語言再辨識一次，哪一種能解析出口令就用哪一種
        if VOICE_LANGUAGE == "auto" and LANG_RETRY and needs_lang_retry(text):
            alt = "en" if lang == "zh" else "zh"
            t2, c2 = self._transcribe_lang(x, alt)
            if t2 and classify_voice(t2).kind not in ("none", "chat"):
                self.log(f"用{LANG_NAME[lang]}聽不出口令（「{text}」），改用{LANG_NAME[alt]}：「{t2}」", "info")
                lang, text, conf = alt, t2, c2
        if not text:
            # 沒有文字就無法判斷語言 → 不帶 lang，「請再說一次」用上一句的語言
            # （Breeze 的語言偵測幾乎都說「中文 99%」，連英文也是，不能拿來決定回覆語言）
            return dict(ok=False, text="", conf=0.0, reason="沒有辨識到語音", dbfs=dbfs, dur=dur)
        if VOICE_LANGUAGE == "auto":
            lang = text_lang(text) or self.cur_lang     # 回覆語言 = 辨識出來的文字是中文還是英文
        self.cur_lang = lang
        return dict(ok=True, text=text, conf=conf, dbfs=dbfs, dur=dur, lang=lang, p_zh=p_zh)

    def _transcribe_lang(self, x, lang):
        """用指定語言辨識 → (文字, 信心)；兩種語言的提示詞都列出全部器械與口令，提高短口令的辨識率"""
        if lang == "en":
            prompt = ("Surgical commands: " + ", ".join(s.en for s in INSTRUMENTS)
                      + ". Start case. Cancel. No, I want the forceps. I don't want the scissors. Take back the instrument. Closing.")
        else:
            prompt = "手術室口令：準備手術、" + "、".join(s.zh for s in INSTRUMENTS) + "、取消、不是，要、拿走器械、縫合。"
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
        if lang == "zh" and TRADITIONAL_CONVERT:
            text = to_traditional(text)              # 保險用：原版 Whisper 常輸出簡體（口令比對另外內建簡繁對照，不受影響）
        if not text:
            return "", 0.0
        return text, math.exp(sum(logprobs) / len(logprobs))      # 平均 log 機率 → 幾何平均機率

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
            if sys.platform == "win32":
                backends = [cv2.CAP_DSHOW]
            elif sys.platform.startswith("linux"):
                backends = [cv2.CAP_V4L2, cv2.CAP_ANY]     # V4L2 才能確實指定 MJPG；打不開再交給 OpenCV 自己選
            else:
                backends = [cv2.CAP_ANY]
            for backend in backends:
                self.cap = cv2.VideoCapture(self.source, backend)
                if sys.platform.startswith("linux"):
                    # USB 攝影機 1280×720 用未壓縮 YUYV 常常只有 5～10 fps；MJPG 才有 30 fps（必須在設解析度之前設）
                    self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_W)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
                if self.cap.isOpened() and self.cap.read()[0]:
                    break
                self.cap.release()
            else:
                raise RuntimeError("無法開啟攝影機（Linux 可用 v4l2-ctl --list-devices 確認裝置編號）")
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
    hands: list = field(default_factory=list)       # 只有遞交區（HAND_ZONES）的手：流程與畫面用這個
    insts: list = field(default_factory=list)
    inst_mock: bool = False
    hand_mock: bool = False
    hands_all: list = field(default_factory=list)   # 所有偵測到的手（不畫）：中立區自動收的安全檢查、提示文字用

    @classmethod
    def empty(cls, t, w=FRAME_W, h=FRAME_H):
        return cls(t=t, w=w, h=h)

    @classmethod
    def from_hands(cls, t, w, h, hands_all, insts, **kw):
        """把所有手分成「遞交區的手」與「全部的手」"""
        hands_all = list(hands_all)
        return cls(t=t, w=w, h=h, hands=[hd for hd in hands_all if hd.zone in HAND_ZONES], insts=insts,
                   hands_all=hands_all, **kw)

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
        return Perception.from_hands(t, w, h, hands, insts, inst_mock=inst_mock)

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
        return Perception.from_hands(t, w, h, hands, insts, inst_mock=inst_mock, hand_mock=True)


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
    is_real = False              # 實體手臂請設 True：程式會拒絕在 Mock（假資料）模式下啟動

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
        kept = [o for o in self.offers if t - max(o["seen"], o["t0"] + OFFER_GRACE_SEC) < OFFER_GONE_SEC]
        gone = [o["name"] for o in self.offers if o not in kept]      # 機器人放的器械不見了 → 醫師拿走了
        self.offers = kept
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
        return gone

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
                   for hd in (perc.hands_all or perc.hands)):     # 安全：所有區域的手都算（中立區的手不畫，但要看）
                continue
            if self._near(self.offers, tr["name"], c) or self._near(self.cooldowns, tr["name"], c):
                continue
            return tr["det"]
        return None


# =============================================================================
# 13b. 器械清點：記錄每種器械各有幾把、目前在哪裡
# =============================================================================
PLACES = ("tray", "arm", "surgeon", "neutral", "used")
PLACE_ZH = {"tray": "盤", "arm": "手臂", "surgeon": "醫師手上", "neutral": "中立區", "used": "已使用區"}
PLACE_EN = {"tray": "on tray", "arm": "in the gripper", "surgeon": "with you", "neutral": "in neutral zone",
            "used": "in used zone"}


def inst_label(name, lang="zh"):
    """YOLO 類別 → 器械名稱（中文／英文）"""
    sp = SPEC_BY_YOLO.get(name)
    if sp is not None:
        return sp.en if lang == "en" else sp.zh
    return name if lang == "en" else INST_ZH.get(name, name)


def mode_count(samples):
    """多幀計數取眾數（同票取較大的）：手或光線造成的單幀漏看不會影響結果"""
    if not samples:
        return 0
    vals, cnts = np.unique(np.asarray(samples), return_counts=True)
    return int(vals[cnts == cnts.max()].max())


class InstrumentLedger:
    """
    loc[器械][位置] = 把數。位置：tray 盤 / arm 手臂夾著 / surgeon 醫師手上 / neutral 中立區 / used 已使用區
    「準備手術」建立後才開始記錄（active）；之後每次手臂動到器械就 move() 一次
    """

    def __init__(self, log=print):
        self.log = log
        self.active = False
        self.loc = {}
        self.history = []

    def start(self, baseline, t=0.0):
        self.active = True
        self.loc = {n: {p: 0 for p in PLACES} for n in baseline}
        for n, k in baseline.items():
            self.loc[n]["tray"] = int(k)
        self.history = [(t, "start", dict(baseline))]

    def _row(self, name):
        return self.loc.setdefault(name, {p: 0 for p in PLACES})

    def count(self, name, place):
        return self.loc.get(name, {}).get(place, 0)

    def move(self, name, srcs, dst, n=1, t=0.0):
        """把 n 把 name 從 srcs（依序找第一個還有的位置）移到 dst；回傳實際來源，找不到來源回傳 None"""
        if not self.active or not name or n <= 0:
            return None
        if isinstance(srcs, str):
            srcs = (srcs,)
        row = self._row(name)
        for s in srcs:
            if row[s] >= n:
                row[s] -= n
                row[dst] += n
                self.history.append((t, name, s, dst, n))
                return s
        row[dst] += n                      # 記錄裡沒有來源（例如不在基準內的器械）→ 仍記下去處
        self.history.append((t, name, "?", dst, n))
        self.log(f"清點記錄：{inst_label(name)} 移到{PLACE_ZH[dst]}，但記錄中找不到來源（{'/'.join(srcs)}）", "warn")
        return None

    def names_at(self, place):
        return [n for n in self.loc if self.loc[n][place] > 0]

    def summary(self):
        """面板用：每個位置有哪些器械"""
        if not self.active:
            return ("清點：尚未建立 → 請先說「準備手術」才能叫器械" if REQUIRE_PREP
                    else "清點：尚未建立（說「準備手術」）")
        parts = []
        for p in ("tray", "surgeon", "neutral", "used"):
            items = "、".join(f"{inst_label(n)}{self.loc[n][p]}" for n in self.loc if self.loc[n][p] > 0)
            parts.append(f"{PLACE_ZH[p]} {items or '—'}")
        return "清點：" + "｜".join(parts)


# =============================================================================
# 13c. 語音紀錄：每句話寫一列 CSV，用來決定 VOICE_CONF_MIN 該設多少
# =============================================================================
class VoiceLog:
    """
    logs/voice_年月日_時分秒.csv：每次啟動一個新檔（UTF-8 含 BOM，Excel 直接開中文不會亂碼）。
    第一句語音才建立檔案：只開程式沒講話不會留下空檔。
    寫入失敗（磁碟滿、檔案被 Excel 鎖住）只警告一次，不影響流程。
    """
    FIELDS = ("時間", "辨識文字", "信心", "門檻", "語言", "中文機率", "音量dBFS", "長度秒",
              "口令解析", "處理結果", "機器人回應", "原因", "當時狀態")

    def __init__(self, path, log=print):
        self.path, self.log = path, log
        self._warned = False

    def write(self, row):
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            new = not os.path.exists(self.path) or os.path.getsize(self.path) == 0
            with open(self.path, "a", newline="", encoding="utf-8-sig") as f:
                w = csv.DictWriter(f, fieldnames=self.FIELDS)
                if new:
                    w.writeheader()
                w.writerow({k: row.get(k, "") for k in self.FIELDS})
        except OSError as e:
            if not self._warned:
                self._warned = True
                self.log(f"語音紀錄寫入失敗（{self.path}）：{e}；檔案若在 Excel 開著請先關閉", "warn")


def new_voice_log_path(folder=None, t=None):
    """這次啟動的語音紀錄檔：logs/voice_20261214_150512.csv（依檔名排序 = 依時間排序）；同一秒重複就加 _2、_3"""
    folder = folder or VOICE_LOG_DIR
    base = os.path.join(folder, "voice_" + time.strftime("%Y%m%d_%H%M%S", time.localtime(t)))
    path, k = base + ".csv", 2
    while os.path.exists(path):
        path, k = f"{base}_{k}.csv", k + 1
    return path


def _fmt(v, nd=2):
    return "" if v is None else f"{v:.{nd}f}"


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
    COUNT = "COUNT"


STATE_ZH = {
    S.IDLE: "待命", S.FETCH: "夾取器械", S.SHARP: "銳器放中立區", S.WAIT_HAND: "等待醫師伸手",
    S.APPROACH: "移到手上方", S.INSERT: "低速送入手中", S.CONFIRM: "確認握住",
    S.HANDOFF: "交付、放手", S.HAND_LOST: "手離開畫面（暫停）", S.DROP_NEUTRAL: "放到中立區",
    S.CANCELING: "取消，放回原位", S.FORCE: "強制鬆手", S.TB_MOVE: "移動夾住器械",
    S.TB_WAIT: "等待醫師鬆手", S.TB_TO_USED: "送到已使用區", S.TB_ABORT: "放棄、鬆爪",
    S.COLLECT: "收中立區器械", S.HOMING: "回待命位置", S.ESTOP: "軟體急停", S.COUNT: "清點掃描中",
}
CANCELABLE = {S.FETCH, S.SHARP, S.WAIT_HAND, S.APPROACH, S.INSERT, S.CONFIRM, S.HAND_LOST,
              S.TB_MOVE, S.TB_WAIT, S.COLLECT}
FORCEABLE = {S.APPROACH, S.INSERT, S.CONFIRM, S.HAND_LOST, S.TB_MOVE, S.TB_WAIT}
QUEUEABLE = {S.HANDOFF, S.HOMING, S.COLLECT, S.TB_TO_USED, S.TB_ABORT, S.DROP_NEUTRAL, S.CANCELING, S.FORCE, S.COUNT}
HOME_STEP = ("move",) + tuple(ARM_HOME) + (V_FAST,)


class FlowController:
    """
    事件：on_voice(語音結果)、on_double_tap(踩兩下)、estop/reset_estop
    每幀：tick(now, perception) → 依目前狀態推進；手臂一串動作做完後呼叫 _on_done
    優先順序：急停 > 強制鬆手 > 取消 > 手離開 > 一般流程
    """

    def __init__(self, arm, speaker, sound, geo, log=print, voice_log=None):
        self.arm, self.speaker, self.sound, self.geo = arm, speaker, sound, geo
        self.log = log
        self.voice_log = voice_log            # VoiceLog 或 None（自我測試不寫檔）
        self.voice_outcome = ""               # 這句語音最後怎麼處理（寫進紀錄）
        self.last_reject = ""                 # 被信心門檻擋下的原因（GUI 顯示用）
        self._said_now = []                   # 這句語音觸發的機器人回應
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
        self.ledger = InstrumentLedger(log)
        self.arm_item = None                  # 手臂從盤夾出、還沒交出去的器械（清點記錄用）
        self.tb_name = None                   # 「拿走」夾住的器械
        self.tb_last_released = False         # 「拿走」：最後一次看到手時是否已鬆開
        self.tb_hidden_since = None           # 「拿走」：從什麼時候開始看不到手
        self.scan = None                      # 清點掃描中的資料
        self.require_prep = REQUIRE_PREP      # 自我測試可以個別關掉
        self.rag = None                       # SurgicalRAG：第一次有人問問題才載入
        self.rag_busy = False                 # 一次只回答一題（LLM 要 1～5 秒）
        self.rag_sync = False                 # 自我測試用：True = 不開背景執行緒，直接回答

    # ------------------------------------------------------------------ 小工具
    def _say(self, key, **kw):
        if self.lang == "en":                                # 器械名稱換成英文
            kw = {k: ZH2EN.get(v, v) for k, v in kw.items()}
        text = SAY_BY_LANG[self.lang][key].format(**kw)
        self.last_say = text
        self._said_now.append(text)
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
        """處理一句語音，處理完寫一列到語音紀錄"""
        st0 = self.state
        self.voice_outcome, self.last_reject, self.last_cmd, self._said_now = "", "", None, []
        self._handle_voice(res)
        if self.voice_log is None:
            return
        cmd = self.last_cmd
        if not self.voice_outcome:
            if st0 == S.ESTOP:
                self.voice_outcome = "忽略（急停中）"
            elif not res.get("ok"):
                self.voice_outcome = "辨識失敗"
            elif cmd is not None and cmd.kind in ("none", "ambiguous"):
                self.voice_outcome = "無對應口令"
            else:
                self.voice_outcome = "已處理"
        self.voice_log.write({
            "時間": time.strftime("%Y-%m-%d %H:%M:%S"), "辨識文字": res.get("text", ""),
            "信心": _fmt(res.get("conf")) if res.get("ok") else "", "門檻": _fmt(VOICE_CONF_MIN),
            "語言": res.get("lang", ""), "中文機率": _fmt(res.get("p_zh")),
            "音量dBFS": _fmt(res.get("dbfs"), 1), "長度秒": _fmt(res.get("dur")),
            "口令解析": cmd.describe() if cmd is not None else "", "處理結果": self.voice_outcome,
            "機器人回應": "／".join(self._said_now),
            "原因": self.last_reject or (res.get("reason", "") if not res.get("ok") else
                                       (cmd.reason if cmd is not None else "")),
            "當時狀態": STATE_ZH.get(st0, st0)})

    def _handle_voice(self, res):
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
        cmd = classify_voice(res.get("text", ""))
        self.last_cmd = cmd
        self.log(f"語音「{res.get('text', '')}」→ {cmd.describe()}", "voice")
        k, st = cmd.kind, self.state
        conf = res.get("conf")
        if conf is not None and conf < VOICE_CONF_MIN and k in VOICE_CONF_GATED:
            pct = f"信心 {conf * 100:.0f}%，門檻 {VOICE_CONF_MIN * 100:.0f}%"
            if k == "redirect" and st in CANCELABLE:   # 「不是，要 XX」：取消照做（安全方向），XX 聽不清楚就不拿
                self.voice_outcome = "信心太低：只取消、不改拿"
                self.last_reject = f"信心太低（{pct}）：已取消，但沒有改拿{cmd.spec.zh}，請再說一次"
                self.log(self.last_reject, "warn")
                self._cancel()
                return
            self.voice_outcome = "信心太低：擋下"
            self.last_reject = f"信心太低（{pct}），請再說一次"
            self.log(f"「{res.get('text', '')}」{self.last_reject}", "warn")
            self.sound.error()
            self._say("say_again")
            return
        if k == "count_q":                    # 問句：只回答，不碰狀態機和手臂
            self._answer_count(cmd.text)
            return
        if k in ("question", "chat"):         # 查 SOP / 一般聊天：都在背景回答，不碰狀態機和手臂
            self._answer_question(cmd.text, chat=(k == "chat"))
            return
        if k == "redirect":
            if st in CANCELABLE:
                self._cancel(redirect=cmd.spec)
            elif st == S.IDLE:
                self._start_fetch(cmd.spec)
            else:
                self.pending_spec = cmd.spec
                self._say("queued", name=cmd.spec.zh)
            return
        if k in ("prep", "close"):
            if k == "close" and not self.ledger.active:
                self._say("count_no_base")
            elif st == S.IDLE:
                self._start_scan(k)
            else:
                self._say("wait_done")
            return
        chat_stopped = False
        if k == "cancel" and cmd.spec is None:    # 「取消」「停止」：正在聊天也一起停（「不要剪刀」不影響聊天）
            chat_stopped = self.speaker.drop_chat() or self.rag_busy
        if k == "cancel" and st == S.COUNT:
            self._say("canceled")
            self._enter_idle()
            return
        if k == "cancel" and cmd.spec is not None:
            self._cancel_named(cmd.spec)
            return
        if k == "cancel":
            if st in CANCELABLE:
                self._cancel()
            elif self.pending_spec is not None:
                self.pending_spec = None
                self._say("canceled")
            else:
                self._say("canceled" if chat_stopped else "nothing")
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

    # ------------------------------------------------------------------ 語音問答（v5）
    def _speak_free(self, text, chat=None, lang=None):
        """播報一句不在 SAY 表裡的話（問答的答案）。chat：聊天編號，帶了就會排在流程提示後面、可以被插隊
        lang：這句話的語言（回答途中醫師改說另一種語言時，剩下的句子仍要用原本的語音唸）"""
        if chat is not None and not self.speaker.chat_alive(chat):
            return                                # 醫師已經說「取消」→ 後面產生的句子不再唸
        self.last_say = text
        self._said_now.append(text)
        self.speaker.say(text, lang or self.lang, chat=chat)
        self.log(f"機器人：{text}", "say")

    def _answer_count(self, text):
        """清點類問題：用即時清點紀錄回答（不經 LLM，答案就是現在的數字）"""
        self.voice_outcome = "問答：清點"
        en = self.lang == "en"
        if not self.ledger.active:
            self._say("count_no_base")
            return
        hits = match_instruments(normalize_text(text))
        asked = [s.yolo for _, _, s in hits if s.yolo]
        names = [n for n in (asked or list(self.ledger.loc)) if n in self.ledger.loc]
        out_places = ("arm", "surgeon", "neutral")
        parts = []
        for n in names:
            row = self.ledger.loc[n]
            where = [(p, row[p]) for p in out_places if row[p] > 0]
            if where:
                if en:
                    parts.append(f"{inst_label(n, 'en')}: " + ", ".join(f"{k} {PLACE_EN[p]}" for p, k in where))
                else:
                    parts.append(inst_label(n) + "：" + "、".join(f"{PLACE_ZH[p]}{k}把" for p, k in where))
        if parts:
            self._speak_free(("Not back yet. " if en else "還沒收回：") + ("; " if en else "；").join(parts))
        elif asked:
            self._speak_free("All back" if en else "、".join(inst_label(n) for n in names or asked) + "都收回了")
        else:
            self._speak_free("Everything is back" if en else "器械都收回了")

    def _answer_question(self, text, chat=False):
        """做法類問題：查 SOP → LLM（或直接唸 SOP）；chat=True：不是口令的一般對話（SOP 有相關段落還是會參考）。
        在背景執行緒做，畫面和手臂不會卡住。LLM 串流：每產生一句就馬上唸，不等整段寫完"""
        if self.rag_busy:
            self.voice_outcome = "問答：上一題還在回答"
            self._say("wait_done")
            return
        if self.rag is None:
            try:
                self.rag = surgical_rag.SurgicalRAG(use_llm=RAG_USE_LLM, log=self.log)
                self.log(f"語音問答載入：SOP {len(self.rag.chunks)} 段（{self.rag.sop_dir}）", "info")
            except Exception as e:  # noqa: BLE001
                self.log(f"語音問答無法使用：{e}", "err")
                self._voice_fail(f"問答載入失敗：{e}", no_match=True)
                return
        self.voice_outcome = "聊天（背景回答）" if chat else "問答：查 SOP（背景回答）"
        self.rag_busy = True
        lang = self.lang
        token = self.speaker.chat_token()
        self.log(f"問答：查詢「{text}」…", "info")

        def job():
            try:
                t0 = time.time()
                # 一句一句馬上唸；提示插隊只影響播報順序，這裡照樣收完整段回答，對話記憶不會缺
                a = self.rag.answer(text, lang, on_sentence=lambda x: self._speak_free(x, chat=token, lang=lang))
                src = "、".join(t for _, t, _ in a.sources) or "—"
                self.log(f"問答（{a.mode}，第一句 {a.first_ms} ms，全部 {(time.time() - t0) * 1000:.0f} ms，"
                         f"參考：{src}）", "info")
                if a.note:
                    self.log(a.note, "warn")
            except Exception as e:  # noqa: BLE001
                self.log(f"問答失敗：{e}", "err")
                self._say("say_again")
            finally:
                self.rag_busy = False

        if self.rag_sync:
            job()
        else:
            threading.Thread(target=job, daemon=True).start()

    def _voice_fail(self, reason, no_match=False):
        self.log(f"{'未有符合器械' if no_match else '語音失敗'}：{reason}", "warn")
        self.sound.error()
        self._say("no_match" if no_match else "say_again")

    def on_double_tap(self):
        if self.state in FORCEABLE and (self.arm.holding or self.arm.gripper_closed):
            self.stats["forced"] += 1
            self._ledger_release("surgeon")               # 強制鬆手的位置在醫師手上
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
            if self.state != S.COLLECT:
                self._ledger_release("tray")
            self._go_home()

    # ------------------------------------------------------------------ 每幀
    def tick(self, now, perc):
        self.now, self.perc = now, perc
        for name in self.neutral.update(perc, now):   # 機器人放在中立區的器械被醫師拿走了
            self.ledger.move(name, "neutral", "surgeon", t=now)
        if self.state == S.ESTOP:
            return
        if self._on_done is not None and self.arm.is_idle():
            cb, self._on_done = self._on_done, None
            cb()
        fn = getattr(self, "_tick_" + self.state.lower(), None)
        if fn is not None:
            fn()

    # ------------------------------------------------------------------ 共用流程
    # ------------------------------------------------------------------ 器械清點
    def _ledger_release(self, dst):
        """手臂上那把從盤夾出的器械離開手臂（交給醫師／放中立區／放回盤）"""
        if self.arm_item is not None:
            self.ledger.move(self.arm_item, "arm", dst, t=self.now)
            self.arm_item = None

    def _ledger_takeback_done(self):
        """「拿走」完成：醫師手上 → 已使用區。沒辨識到器械種類時，若醫師手上只有一種器械就是它"""
        name = self.tb_name
        if name is None:
            held = self.ledger.names_at("surgeon")
            if len(held) == 1:
                name = held[0]
            elif self.ledger.active:
                self.log("拿走的器械沒辨識到種類，清點記錄無法更新", "warn")
        if name is not None:
            self.ledger.move(name, "surgeon", "used", t=self.now)
        self.tb_name = None

    def _items_text(self, items):
        """[(器械, 數量, 種類)] → 依目前語言組成要唸的句子；種類：base 基準 / out 未收回 / tray 盤中少 / neutral 中立區少"""
        out = []
        for name, n, kind in items:
            nm = inst_label(name, self.lang)
            if self.lang == "en":
                out.append({"base": f"{nm} {n}", "out": f"{n} {nm} not returned",
                            "tray": f"{n} {nm} missing from tray", "neutral": f"{n} {nm} missing from neutral zone"}[kind])
            else:
                out.append({"base": f"{nm}{n}", "out": f"{nm}{n}把未收回",
                            "tray": f"盤中少{n}把{nm}", "neutral": f"中立區少{n}把{nm}"}[kind])
        return (", " if self.lang == "en" else "、").join(out)

    def _start_scan(self, kind):
        """kind = "prep"（準備手術：建立基準）或 "close"（縫合：核對）"""
        zones = (TRAY_ZONE,) if kind == "prep" else (TRAY_ZONE, NEUTRAL_ZONE)
        self.scan = dict(kind=kind, zones=zones, samples={z: [] for z in zones}, valid=0.0, t_last=None)
        self._set_state(S.COUNT, "準備手術：掃描盤" if kind == "prep" else "縫合：清點核對")

    def _tick_count(self):
        sc = self.scan
        dt = 0.0 if sc["t_last"] is None else self.now - sc["t_last"]
        sc["t_last"] = self.now
        # 手在盤／中立區上方會擋住器械 → 這幀不算
        blocked = any(hd.zone in sc["zones"] for hd in (self.perc.hands_all or self.perc.hands))
        if not blocked:
            for z in sc["zones"]:
                sc["samples"][z].append(Counter(d.name for d in self.perc.insts if d.zone == z))
            sc["valid"] += dt
        self.detail = ("請把手移開盤" if blocked else "掃描中") + f"（{min(sc['valid'], COUNT_SCAN_SEC):.1f}/{COUNT_SCAN_SEC:.1f} 秒）"
        if sc["valid"] >= COUNT_SCAN_SEC:
            self._finish_scan()
        elif self.now - self.t_state > COUNT_TIMEOUT_SEC:
            self._say("count_blocked")
            self.log("清點掃描逾時：手一直擋在盤或中立區上方", "warn")
            self._enter_idle()

    def _scan_counts(self, zone):
        samples = self.scan["samples"][zone]
        names = set().union(*samples) if samples else set()
        return {n: mode_count([c.get(n, 0) for c in samples]) for n in names}

    def _finish_scan(self):
        kind = self.scan["kind"]
        tray = {n: k for n, k in self._scan_counts(TRAY_ZONE).items() if k > 0}
        if kind == "prep":
            if not tray:
                self._say("count_empty")
            else:
                if self.ledger.active:
                    self.log("重新建立清點基準（舊的記錄清除）", "warn")
                self.ledger.start(tray, self.now)
                items = [(n, tray[n], "base") for n in sorted(tray, key=lambda n: inst_label(n))]
                self.log(f"清點基準：{self.ledger.summary()}", "ok")
                self._say("count_base", items=self._items_text(items))
            self._enter_idle()
            return
        neutral = self._scan_counts(NEUTRAL_ZONE)
        L, t, issues = self.ledger, self.now, []
        for name in sorted(L.loc, key=lambda n: inst_label(n)):
            row = L.loc[name]
            # 盤／中立區看到的比記錄多 → 醫師自己放回去的（不經過機器人）→ 從「醫師手上」移過去
            for place, seen in (("tray", tray.get(name, 0)), ("neutral", neutral.get(name, 0))):
                extra = min(seen - row[place], row["surgeon"])
                if extra > 0:
                    L.move(name, "surgeon", place, extra, t)
            # 看到的比記錄少 → 有人直接拿走（不經過機器人）→ 改記成在醫師手上，並提醒
            for place, seen in (("tray", tray.get(name, 0)), ("neutral", neutral.get(name, 0))):
                miss = row[place] - seen
                if miss > 0:
                    L.move(name, place, "surgeon", miss, t)
                    issues.append((name, miss, place))
            out = row["surgeon"] - sum(n for nm, n, k in issues if nm == name)
            if out > 0:
                issues.append((name, out, "out"))
        self.log(f"縫合清點：{L.summary()}", "ok" if not issues else "warn")
        if issues:
            self.sound.error()
            self._say("count_bad", items=self._items_text(issues))
        else:
            self._say("count_ok")
        self._enter_idle()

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

    def _need_prep(self):
        """還沒說「準備手術」→ 回 True 並提醒（叫器械、拿走用）"""
        if self.require_prep and not self.ledger.active:
            self.log("還沒說「準備手術」（沒有清點基準）→ 不動作", "warn")
            self._say("count_no_base")
            return True
        return False

    def _start_fetch(self, spec):
        if self._need_prep():
            return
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
        self.arm_item = spec.yolo
        self.ledger.move(spec.yolo, "tray", "arm", t=self.now)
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
        self._ledger_release("neutral")
        self._say("sharp_placed", name=self.cur_spec.zh)
        self.neutral.offer(self._inst_name(), self._mm2px(*NEUTRAL_DROP_MM), self.now)
        self._run(S.HOMING, [HOME_STEP], self._enter_idle)

    def _arrive_prep(self):
        self._say("arrived")
        self._set_state(S.WAIT_HAND, self.cur_spec.zh if self.cur_spec else "")
        self.t_remind = self.now

    # ------------------------------------------------------------------ 接器械
    def _wait_hand_hint(self):
        if self.perc.hands:
            return self.perc.hands[0].state_text
        if self.perc.hands_all:                    # 有手但不在遞交區（畫面上不畫）→ 文字提示位置
            return f"手在{ZONE_LABELS.get(self.perc.hands_all[0].zone, self.perc.hands_all[0].zone)}，請移到遞交區"
        return "看不到手：請把手伸進遞交區"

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
        self._ledger_release("surgeon")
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
        self._ledger_release("neutral")
        self.stats["neutral"] += 1
        self._say("placed_neutral")
        self.neutral.offer(self._inst_name(), self._mm2px(*NEUTRAL_DROP_MM), self.now)
        self._run(S.HOMING, [HOME_STEP], self._enter_idle)

    # ------------------------------------------------------------------ 取消
    def _cancel_named(self, spec):
        """
        「不要 XX」「I don't want the XX」：只有 XX = 目前正在拿的器械才取消；
        XX 是排隊中的下一個 → 只把排隊取消；都不是 → 不動作，說明目前拿的是什麼
        """
        cur = self.cur_spec
        if self.state in CANCELABLE and cur is spec:
            self._cancel(keep_pending=True)         # 只拒絕 XX，排隊中的其他器械照常接著拿
        elif self.pending_spec is spec:
            self.pending_spec = None
            self._say("canceled")
        elif cur is not None and self.state != S.IDLE:
            self.log(f"說不要{spec.zh}，但目前拿的是{cur.zh} → 不取消", "warn")
            self._say("not_current", name=cur.zh, other=spec.zh)
        else:
            self._say("nothing_named", other=spec.zh)

    def _cancel(self, redirect=None, keep_pending=False):
        self.stats["canceled"] += 1
        if not keep_pending:
            self.pending_spec = redirect
        if redirect is not None:
            self._say("redirect", name=redirect.zh)
        else:
            self._say("canceled")
        st = self.state
        if st not in (S.TB_MOVE, S.TB_WAIT, S.COLLECT):
            self._ledger_release("tray")                  # 從盤夾出的器械放回原位（還沒夾到也一樣是在盤上）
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
        if self._need_prep():
            return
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
        self.tb_name = name if name in SPEC_BY_YOLO else None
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
        self.tb_last_released = False         # 最後一次看到手時，是不是已經鬆開了
        self.tb_hidden_since = None

    def _tick_tb_wait_release(self):
        """
        等醫師鬆手。安全原則：沒有看到鬆手，就不能把器械拉走。
          看得到手 → 手與器械重疊很低、或手張開 → 鬆手
          看不到手（被手臂、夾爪擋住或抓不到）：
            最後看到時已經鬆開一段時間 → 視為「鬆手後把手抽走」，照常送已使用區
            最後看到時還握著 → 不算鬆手：原地夾著不動、提醒醫師，絕不拉走
              （以前看不到手直接當成鬆手，醫師還握著時器械會被硬拉走）
        逾時：看得到手且還握著 → 鬆爪、「請再試一次」（器械還在醫師手上，鬆爪安全）
              看不到手 → 不鬆爪（醫師可能已經離開，鬆爪器械會掉）→ 繼續等，
              由醫師說「取消」或踩兩下強制鬆手決定
              正在鬆手（看得到張開、還沒滿 0.3 秒）→ 不因逾時鬆爪，等鬆手確認完再送走
        """
        h = self._track()
        if h is not None:
            overlap, _ = self._grip_metrics(h)
            released = overlap < RELEASE_OVERLAP_MAX or h.gesture == "open"
            self.tb_hidden_since = None
        else:
            released = self.tb_last_released
            if self.tb_hidden_since is None:
                self.tb_hidden_since = self.now
                if not released:
                    self.log("拿走器械：看不到手、最後看到時還握著 → 不算鬆手，夾著不動", "warn")
        d = self.release_persist.update(released, self.now)
        if h is not None:
            self.tb_last_released = released and d >= TAKEBACK_LEAVE_MIN_SEC
        remain = TAKEBACK_RELEASE_TIMEOUT - (self.now - self.t_state)
        if d >= RELEASE_HOLD_SEC:
            self.stats["returned"] += 1
            self._ledger_takeback_done()
            ux, uy = USED_DROP_MM
            steps = self._up_steps() + [("move", ux, uy, Z_SAFE, None, V_FAST), ("move", ux, uy, Z_DROP, None, V_PICK),
                                        ("grip", False), ("move", ux, uy, Z_SAFE, None, V_PICK), HOME_STEP]
            self._run(S.TB_TO_USED, steps, self._enter_idle)
            return
        if h is None and not released:
            self.detail = "看不到手：夾著不動，等醫師鬆手（取消或踩兩下可強制鬆爪）"
            if remain <= 0 and self.now - self.t_remind > TAKEBACK_HIDDEN_REMIND_SEC:
                self._say("tb_hidden")
                self.t_remind = self.now
            return
        self.detail = f"請鬆手（{max(0.0, remain):.1f} 秒）"
        if remain <= 0 and not released:      # 正在鬆手（還沒滿 0.3 秒）→ 等它確認完，不要這時候鬆爪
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
        if self.require_prep and not self.ledger.active:      # 還沒準備手術：手臂不自己動
            return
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
            self.ledger.move(det.name, ("neutral", "surgeon"), "used", t=self.now)   # 機器人放的或醫師自己放的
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
        elif st == S.COUNT and self.scan:
            info["progress"] = min(1.0, self.scan["valid"] / COUNT_SCAN_SEC)
        elif st == S.WAIT_HAND and self.perc.hands:
            info["progress"] = max(h.progress for h in self.perc.hands)
        return info


# =============================================================================
# 15. 自我測試：python handover_flow_gui.py --selftest（不需要攝影機、麥克風、tkinter）
# =============================================================================
class _FakeSpeaker:
    def __init__(self):
        self.said, self.busy = [], False
        self.chat_id, self.chat_on = 0, False

    def say(self, text, lang="zh", chat=None):
        self.said.append(text)

    def chat_token(self):
        return self.chat_id

    def chat_alive(self, token):
        return token == self.chat_id

    def drop_chat(self):
        self.chat_id += 1
        had, self.chat_on = self.chat_on, False
        return had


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

    def __init__(self, auto_collect=False, require_prep=False):
        self.t = 1000.0
        self.arm = SimArm(ARM_HOME)
        self.sp, self.snd = _FakeSpeaker(), _FakeSound()
        self.logs = []
        self.flow = FlowController(self.arm, self.sp, self.snd, TableMap(CALIB_IMG_NORM, CALIB_TABLE_MM),
                                   log=lambda m, tag=None: self.logs.append(m))
        self.flow.neutral_auto = auto_collect
        self.flow.require_prep = require_prep         # 舊測試直接叫器械；第 21 節另外測必須先準備手術
        self.flow.now = self.flow.t_state = self.t   # 對齊模擬時鐘
        self.hands, self.insts, self.inst_mock = [], [], False

    def perc(self):
        return Perception.from_hands(self.t, FRAME_W, FRAME_H, self.hands, list(self.insts), inst_mock=self.inst_mock)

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

    def voice(self, text, lang=None, conf=0.9):
        self.flow.perc = self.perc()            # GUI 中語音結果到達前一定已有最新影像
        res = {"ok": True, "text": text, "conf": conf}
        if lang:
            res["lang"] = lang
        self.flow.on_voice(res)


def run_selftest():
    global RAG_CHAT
    chat_saved, RAG_CHAT = RAG_CHAT, False      # 1～23 節測的是原本口令行為；聊天在第 25 節另外測
    try:
        return _run_selftest()
    finally:
        RAG_CHAT = chat_saved


def _run_selftest():
    global RAG_CHAT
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
    check("到預備點 → 等待伸手", s.until_state(S.WAIT_HAND) and s.sp.said[-1] == "請手心朝上")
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
    check("握住 0.5 秒 → 器械交給您", s.until_state(S.HANDOFF, 2.0) and s.sp.said[-1] == "交給您")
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
    check("遞交途中叫別的器械 → 「正在拿麥克筆」、不換", s.flow.state == S.WAIT_HAND and s.sp.said[-1] == "正在拿麥克筆")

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
          s.until_state(S.IDLE, 15) and "已放中立區" in s.sp.said and s.flow.stats["neutral"] == 1)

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
    check("確認握住時踩兩下 →「即將放手」", s.flow.state == S.FORCE and s.sp.said[-1] == "放手")
    check("鬆開夾爪 → 待命", s.until_state(S.IDLE, 10) and s.arm.holding is None and s.flow.stats["forced"] == 1)

    print("== 8. 拿走醫師手上的器械 ==")
    s = _Sim()
    s.hands = [_mk_hand((640, 360), fist=True)]
    s.insts = [_mk_inst("scissors", (650, 365))]
    s.voice("拿走器械")
    check("「正在拿走器械」", s.flow.state == S.TB_MOVE and s.sp.said[-1] == "拿走中")
    check("夾住 →「已握緊，請鬆手」", s.until_state(S.TB_WAIT, 10) and s.sp.said[-1] == "請鬆手")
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
    check("手術刀尚未訓練 → 不動作、說明原因", s.flow.state == S.IDLE and "未訓練" in s.sp.said[-1])
    scalpel = SPEC_BY_KEY["scalpel"]
    scalpel.yolo, SPEC_BY_YOLO["scalpel"] = "scalpel", scalpel       # 模擬：之後訓練了手術刀類別
    s.insts = [_mk_inst("scalpel", (150, 400))]
    s.voice("手術刀")
    check("銳器（語音＋影像都符合）→ 直接放中立區", s.flow.state == S.SHARP)
    check("「手術刀已放在中立區」→ 待命", s.until_state(S.IDLE, 20) and s.sp.said[-1] == "手術刀在中立區，小心")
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
    check("沒有對應口令 → 嘟嘟 +「未有符合器械，請再說一次」", s.snd.errors == 2 and s.sp.said[-1] == "沒有這個口令")
    s.voice("剪刀")
    check("語音符合但盤中沒看到剪刀 → 不動作「盤中找不到剪刀」",
          s.flow.state == S.IDLE and s.sp.said[-1] == "盤中沒有剪刀")
    s.insts = [_mk_inst("marker_pen", (150, 300))]
    s.voice("剪刀")
    check("盤中只有麥克筆、說剪刀 → 器具不符，不動作", s.flow.state == S.IDLE and s.sp.said[-1] == "盤中沒有剪刀")
    s.voice("持針器")
    check("持針器（獨立器械，尚未訓練）→ 不動作", s.flow.state == S.IDLE and s.sp.said[-1] == "持針器未訓練")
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
                            ("needle nose pliers", "instrument", "pliers"), ("hello", "none", None),
                            # 英文與中文功能對齊（新增）
                            ("Scissors.", "instrument", "scissors"), ("Needle-nose pliers, please.", "instrument", "pliers"),
                            ("Give me the markers", "instrument", "marker"), ("sizzors", "instrument", "scissors"),
                            ("I don't want the scissors", "cancel", None), ("Don’t want scissors", "cancel", None),
                            ("No scissors", "redirect", "scissors"), ("No forceps", "redirect", "forceps"), ("No, scissors", "redirect", "scissors"),
                            ("Not that, forceps", "redirect", "forceps"), ("Switch to the hemostat", "redirect", "hemostat"),
                            ("Forceps instead", "redirect", "forceps"),
                            ("I don't want the scissors, give me the forceps", "redirect", "forceps"),
                            ("Never mind", "cancel", None), ("Forget it", "cancel", None), ("Abort", "cancel", None),
                            ("Remove it", "take_back", None), ("I'm done with this", "take_back", None),
                            ("clip applier", "none", None), ("nose", "none", None), ("note", "none", None),
                            ("不要剪刀", "cancel", None), ("我不要那把剪刀", "cancel", None),
                            ("換成鑷子", "redirect", "forceps"), ("不要剪刀，要鑷子", "redirect", "forceps"),
                            ("不是，鑷子", "redirect", "forceps"),
                            # Whisper 輸出簡體字
                            ("镊子", "instrument", "forceps"), ("麦克笔", "instrument", "marker"),
                            ("尖嘴钳", "instrument", "pliers"), ("持针器", "instrument", "needle_holder"),
                            ("换成镊子", "redirect", "forceps"), ("不对，镊子", "redirect", "forceps")]:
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
    check("英文沒有對應口令 → 英文「No matching instrument…」", s.sp.said[-1] == "Unknown command")
    s.insts = []
    s.voice("marker pen", "en")
    check("英文器械名稱代入句子 →「I can't find the marker pen on the tray」",
          s.sp.said[-1] == "No marker pen on tray")
    s.flow.on_voice({"ok": False, "reason": "音量太小"})
    check("辨識失敗時維持目前語言（英文）", s.flow.lang == "en" and s.sp.said[-1] == "Say again")
    s = _Sim()
    s.insts = [_mk_inst("scissors", (150, 300)), _mk_inst("marker_pen", (150, 500))]
    s.voice("Scissors, please.", "en")
    s.until_state(S.WAIT_HAND)
    check("英文流程：到預備點用英文提示", s.sp.said[-1] == "Palm up, please")
    s.voice("I don't want the scissors", "en")
    check("英文「I don't want the scissors」→ 取消（不是再拿剪刀）",
          s.flow.state == S.CANCELING and s.flow.pending_spec is None and s.sp.said[-1] == "Cancelled")
    s.until_state(S.IDLE, 15)
    s.voice("scissors", "en")
    s.until_state(S.WAIT_HAND)
    s.voice("No, the marker pen", "en")
    check("英文「No, the marker pen」→ Cancelled. Getting the marker pen instead",
          s.sp.said[-1] == "marker pen instead")
    check("取消後直接改拿麥克筆",
          s.step(15, lambda: s.flow.state == S.FETCH and s.flow.cur_spec is not None and s.flow.cur_spec.key == "marker"))
    s.flow.on_voice({"ok": False, "reason": "沒有辨識到語音", "lang": "zh"})
    check("辨識失敗但語言判斷是中文 → 用中文「請再說一次」", s.sp.said[-1] == "請再說一次")

    print("== 12. 「不要 XX」只取消目前拿的器械 ==")
    s = _Sim()
    s.insts = [_mk_inst("scissors", (150, 300)), _mk_inst("marker_pen", (150, 500))]
    s.voice("剪刀")
    s.until_state(S.WAIT_HAND)
    s.voice("不要麥克筆")
    check("拿剪刀時說「不要麥克筆」→ 不取消，說明目前拿的是剪刀",
          s.flow.state == S.WAIT_HAND and s.arm.holding == "scissors" and s.sp.said[-1] == "目前是剪刀")
    s.voice("I don't want the marker pen", "en")
    check("英文同樣不取消 →「I'm getting the scissors, not the marker pen…」",
          s.flow.state == S.WAIT_HAND and s.sp.said[-1] == "Still scissors")
    s.voice("不要剪刀", "zh")
    check("說「不要剪刀」（= 目前拿的）→ 已取消、放回原位", s.flow.state == S.CANCELING and s.sp.said[-1] == "已取消")
    check("回待命且沒夾著器械", s.until_state(S.IDLE, 15) and s.arm.holding is None)
    s.voice("不要剪刀")
    check("待命時說「不要剪刀」→「目前沒有拿剪刀」", s.flow.state == S.IDLE and s.sp.said[-1] == "沒有在拿剪刀")
    s.voice("剪刀")
    s.until_state(S.WAIT_HAND)
    s.hands = [_mk_hand((640, 360))]
    s.until_state(S.CONFIRM, 15)
    s.flow.on_double_tap()                          # 強制鬆手中（不可取消）排隊叫麥克筆
    s.voice("麥克筆")
    s.voice("不要麥克筆")
    check("排隊中的麥克筆說「不要麥克筆」→ 只取消排隊", s.flow.pending_spec is None and s.sp.said[-1] == "已取消")
    s.hands = []
    s.until_state(S.IDLE, 15)
    s.voice("剪刀")
    s.until_state(S.WAIT_HAND)
    s.flow.pending_spec = SPEC_BY_KEY["marker"]     # 模擬：排隊中還有麥克筆
    s.voice("不要剪刀")
    check("取消剪刀時，排隊的麥克筆保留並接著拿",
          s.step(15, lambda: s.flow.state == S.FETCH and s.flow.cur_spec is not None and s.flow.cur_spec.key == "marker"))
    check("一般「取消」仍照原本：不論拿什麼都取消", (s.voice("取消"), s.flow.state == S.CANCELING)[1])

    print("== 13. 只有遞交區的手參與流程與畫面 ==")
    pb = PerceptionBuilder()
    pc = pb.build_mock(0.0, FRAME_W, FRAME_H, (150, 360), False, 90.0, [])
    check("手在盤區 → 不列入遞交（不畫），但「全部的手」有記錄", len(pc.hands) == 0 and len(pc.hands_all) == 1)
    pc = pb.build_mock(0.1, FRAME_W, FRAME_H, (640, 360), False, 90.0, [])
    check("手在遞交區 → 列入", len(pc.hands) == 1 and pc.hands[0].zone == HANDOVER_ZONE)
    s = _Sim()
    s.insts = [_mk_inst("scissors", (150, 300))]
    s.voice("剪刀")
    s.until_state(S.WAIT_HAND)
    s.hands = [_mk_hand((1100, 500))]                   # 手心朝上、穩定，但在已使用區
    s.step(1.5)
    check("手心朝上但在已使用區 → 不出發，提示移到遞交區",
          s.flow.state == S.WAIT_HAND and "請移到遞交區" in s.flow.detail and "已使用區 used" in s.flow.detail)
    s.hands = [_mk_hand((640, 360))]
    check("移到遞交區 → 出發", s.until_state(S.APPROACH, 1.0))
    s.until_state(S.CONFIRM, 15)
    s.hands = [_mk_hand((900, 360), fist=True)]          # 手移出遞交區（到中立區）
    check("送到手上時手移出遞交區 → 視同手離開、原地暫停", s.until_state(S.HAND_LOST, 1.0) and s.arm.holding)
    s = _Sim(auto_collect=True)
    s.insts = [_mk_inst("scissors", (1100, 150))]
    s.hands = [_mk_hand((1080, 160))]                   # 中立區的手：不畫，但安全檢查要看到
    s.step(3.0)
    check("中立區的手不畫，但手還在器械旁 → 仍然不收（安全）", s.flow.state == S.IDLE and not s.perc().hands)
    check("區域名稱中英並列", [ZONE_LABELS[z] for z in ZONES] == ["盤 tray", "遞交區 handover", "中立區 neutral", "已使用區 used"])

    print("== 16. Breeze 模型資料夾 ==")
    import tempfile as _tf
    global BREEZE_DIR
    old_dir = BREEZE_DIR
    with _tf.TemporaryDirectory() as d:
        BREEZE_DIR = d
        check("還沒下載 → 找不到（會自動下載）", find_breeze_dir() is None)
        for v in ("int8", BREEZE_VARIANT):
            os.makedirs(os.path.join(d, v))
            open(os.path.join(d, v, "model.bin"), "w").close()
        check(f"有多個版本 → 選設定的 {BREEZE_VARIANT}", find_breeze_dir() == os.path.join(d, BREEZE_VARIANT))
    BREEZE_DIR = old_dir
    check("預設使用 Breeze、不另外簡轉繁", WHISPER_MODEL == "breeze" and TRADITIONAL_CONVERT is False)

    print("== 20. 語音信心門檻 ==")
    low = VOICE_CONF_MIN - 0.1
    s = _Sim()
    s.insts = [_mk_inst("scissors", (150, 300)), _mk_inst("marker_pen", (150, 500))]
    s.voice("剪刀", conf=low)
    check(f"信心 {low:.2f}（低於門檻）說「剪刀」→ 不動作、嘟嘟＋「請再說一次」",
          s.flow.state == S.IDLE and s.sp.said[-1] == "請再說一次" and s.snd.errors == 1 and s.flow.last_reject)
    s.voice("剪刀", conf=VOICE_CONF_MIN)
    check("信心剛好等於門檻 → 照常執行", s.flow.state == S.FETCH and not s.flow.last_reject)
    s.until_state(S.WAIT_HAND)
    s.voice("取消", conf=0.05)
    check("「取消」信心很低也照樣取消（安全方向不擋）", s.flow.state == S.CANCELING and s.sp.said[-1] == "已取消")
    s.until_state(S.IDLE, 15)
    s.voice("剪刀")
    s.until_state(S.WAIT_HAND)
    s.voice("不要剪刀", conf=0.05)
    check("「不要剪刀」信心很低也照樣取消", s.flow.state == S.CANCELING)
    s.until_state(S.IDLE, 15)
    s.voice("剪刀")
    s.until_state(S.WAIT_HAND)
    s.voice("不是，要麥克筆", conf=low)
    check("「不是，要麥克筆」信心低 → 只取消，不改拿麥克筆",
          s.flow.state == S.CANCELING and s.flow.pending_spec is None and s.sp.said[-1] == "已取消"
          and "只取消" in s.flow.voice_outcome)
    s.until_state(S.IDLE, 15)
    s.step(1.0)
    check("取消後回待命，沒有自己去拿麥克筆", s.flow.state == S.IDLE)
    s.voice("準備手術", conf=low)
    check("「準備手術」信心低 → 擋下（避免誤把清點基準重設）", s.flow.state == S.IDLE and not s.flow.ledger.active)
    s.voice("拿走器械", conf=low)
    check("「拿走器械」信心低 → 擋下", s.flow.state == S.IDLE and s.flow.voice_outcome == "信心太低：擋下")
    s.voice("縫合", conf=low)
    check("「縫合」不受門檻限制（只是掃描，不會動手臂）", s.sp.said[-1] == "請先說準備手術")

    with _tf.TemporaryDirectory() as d:
        logdir = os.path.join(d, "logs")
        t0 = time.mktime((2026, 12, 14, 15, 5, 12, 0, 0, -1))
        path = new_voice_log_path(logdir, t0)
        check("每次啟動一個新檔：voice_年月日_時分秒.csv", os.path.basename(path) == "voice_20261214_150512.csv")
        check("還沒講話 → 不建立檔案（不留空檔）", not os.path.exists(path))
        s = _Sim()
        s.flow.voice_log = VoiceLog(path, log=lambda *a: None)
        s.insts = [_mk_inst("scissors", (150, 300))]
        s.voice("剪刀", conf=low)
        s.voice("剪刀", conf=0.85)
        s.flow.on_voice({"ok": False, "reason": "音量太小（-55 dBFS）", "dbfs": -55.0, "dur": 1.2})
        s.voice("你好")
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        with open(path, "rb") as f:
            raw = f.read()
        check("資料夾不存在時自動建立、每句一列（4 句 → 4 列）", len(rows) == 4)
        check("Excel 用的 BOM 只在檔頭出現一次", raw.startswith(b"\xef\xbb\xbf") and raw.count(b"\xef\xbb\xbf") == 1)
        check("被擋下的那句：信心、處理結果、原因都有記", rows[0]["信心"] == f"{low:.2f}"
              and rows[0]["處理結果"] == "信心太低：擋下" and "信心太低" in rows[0]["原因"])
        check("正常執行的那句：記下機器人回應「剪刀」", rows[1]["處理結果"] == "已處理" and rows[1]["機器人回應"] == "剪刀")
        check("辨識失敗：記下原因與音量", rows[2]["處理結果"] == "辨識失敗" and "音量太小" in rows[2]["原因"]
              and rows[2]["音量dBFS"] == "-55.0")
        check("無對應口令：記下", rows[3]["處理結果"] == "無對應口令" and rows[3]["辨識文字"] == "你好")
        p2 = new_voice_log_path(logdir, t0)
        check("同一秒又啟動 → 加 _2，不會寫進上一次的檔", os.path.basename(p2) == "voice_20261214_150512_2.csv")
        bad = VoiceLog(os.path.join(path, "不能寫"), log=lambda *a: None)    # 上層是檔案 → 寫不進去
        bad.write({"辨識文字": "x"})
        check("寫不進去 → 只警告，不讓程式當掉", bad._warned)

    print("== 21. 必須先說「準備手術」==")
    check("預設 REQUIRE_PREP = True", REQUIRE_PREP is True)
    tray2 = [_mk_inst("scissors", (150, 250)), _mk_inst("scissors", (150, 400)), _mk_inst("marker_pen", (150, 600))]
    s = _Sim(auto_collect=True, require_prep=True)
    s.insts = list(tray2)
    s.voice("剪刀")
    check("沒說準備手術就叫剪刀 → 不動作、「請先說準備手術」",
          s.flow.state == S.IDLE and s.sp.said[-1] == "請先說準備手術" and s.arm.is_idle())
    s.voice("不是，要麥克筆")
    check("待命時「不是，要麥克筆」→ 一樣不動作", s.flow.state == S.IDLE and s.sp.said[-1] == "請先說準備手術")
    s.hands = [_mk_hand((640, 360), fist=True)]
    s.insts = list(tray2) + [_mk_inst("marker_pen", (650, 365))]
    s.voice("拿走器械")
    check("拿走器械 → 一樣不動作", s.flow.state == S.IDLE and s.sp.said[-1] == "請先說準備手術")
    s.hands = []
    s.insts = list(tray2) + [_mk_inst("marker_pen", (1100, 150))]
    s.step(4.0)
    check("中立區有器械 → 還沒準備手術，手臂不自己去收", s.flow.state == S.IDLE)
    check("面板提示要先說準備手術", "請先說「準備手術」" in s.flow.ledger.summary())
    s.voice("取消")
    check("「取消」照常回應（沒東西可取消）", s.sp.said[-1] == "沒有可取消的")
    s.insts = list(tray2)
    s.voice("準備手術")
    s.until_state(S.IDLE, 5)
    s.voice("剪刀")
    check("說了準備手術之後 → 可以叫剪刀", s.flow.state == S.FETCH)
    s.until_state(S.WAIT_HAND)
    s.hands = [_mk_hand((640, 360))]
    s.until_state(S.CONFIRM, 15)
    s.hands = [_mk_hand((640, 360), fist=True)]
    s.until_state(S.IDLE, 15)
    s.hands, s.insts = [], [tray2[1], tray2[2]]
    s.voice("縫合")
    s.until_state(S.IDLE, 5)
    check("剪刀還在醫師手上 → 縫合會報「剪刀1把未收回」（之前的漏算情況）",
          s.sp.said[-1] == "清點不符：剪刀1把未收回")

    print("== 22. 回覆語言 = 辨識出來的文字的語言 ==")
    for t, want in [("scissors", "en"), ("scissors.", "en"), ("needle nose prize", "en"), ("No, the marker pen", "en"),
                    ("縫合", "zh"), ("尖嘴鉗", "zh"), ("我要 scissors", "zh"), ("剪刀。", "zh"), ("缝合", "zh"),
                    ("", None), ("。。", None), ("123", None)]:
        check(f"「{t}」→ {want}", text_lang(t) == want)

    class _Seg:
        def __init__(self, text):
            self.text, self.no_speech_prob, self.avg_logprob = text, 0.1, -0.5

    class _BreezeLike:
        """模擬 Breeze：語言偵測永遠說「中文 99%」；辨識結果依 language 參數查表"""
        def __init__(self, out):
            self.out = out

        def transcribe(self, x, language=None, **kw):
            info = type("I", (), {"all_language_probs": [("zh", 0.99), ("en", 0.01)],
                                  "language": "zh", "language_probability": 0.99})()
            t = self.out.get(language, "") if language else ""
            return iter([_Seg(t)] if t else []), info

    vw = VoiceWorker(post=None, on_result=None, log=lambda *a: None)
    xa = np.zeros(16000, dtype=np.float32)
    # 實際紀錄：講英文 scissors，Breeze 判中文 99%、用中文模式辨識出 scissors → 以前回中文
    vw.model, vw.cur_lang = _BreezeLike({"zh": "scissors", "en": "scissors"}), "zh"
    r = vw._recognize_x(xa, -20.0, 1.0)
    check("講英文「scissors」（語言偵測說中文 99%）→ 回覆英文", r["ok"] and r["lang"] == "en")
    # 實際紀錄：講縫合，中文模式聽成怪字、英文模式重試反而得到「縫合」→ 以前標成英文、用英文回覆
    vw.model = _BreezeLike({"zh": "逢和了嗎", "en": "縫合"})
    r = vw._recognize_x(xa, -20.0, 1.0)
    check("講中文「縫合」（英文模式重試才聽出來）→ 回覆中文", r["ok"] and r["text"] == "縫合" and r["lang"] == "zh")
    vw.model = _BreezeLike({"zh": "needle nose prize"})
    check("講英文「needle nose…」→ 回覆英文", vw._recognize_x(xa, -20.0, 1.0)["lang"] == "en")
    vw.model, vw.cur_lang = _BreezeLike({}), "en"
    r = vw._recognize_x(xa, -20.0, 1.0)
    check("沒聽到任何字 → 不指定語言（用上一句的英文說 Say again）", not r["ok"] and "lang" not in r)
    s = _Sim()
    s.insts = [_mk_inst("scissors", (150, 300))]
    s.voice("scissors", "en")
    s.flow.on_voice({"ok": False, "reason": "沒有辨識到語音"})
    check("流程：英文之後聽不清楚 →「Say again」", s.sp.said[-1] == "Say again")

    print("== 19. 模擬資料只在明確要求時使用 ==")
    check("沒加參數 → 不用任何 Mock", parse_mock_flags(["x.py"]) == (False, False))
    check("--mock → 滑鼠掌心＋假器械", parse_mock_flags(["x.py", "--mock"]) == (True, True))
    check("--mock-hand → 只開滑鼠掌心", parse_mock_flags(["x.py", "--mock-hand"]) == (True, False))
    check("--mock-inst → 只開假器械", parse_mock_flags(["x.py", "--mock-inst"]) == (False, True))
    check("程式預設（未經 main 設定）不使用 Mock", MOCK_HAND is False and MOCK_INST is False)
    check("模擬手臂標記為非實體（實體手臂才會拒絕 Mock）", SimArm().is_real is False and ArmBase.is_real is False)

    print("== 15. 簡轉繁（保險用，預設關閉）==")
    for a, b in [("缝合", "縫合"), ("准备手术", "準備手術"), ("不对，换成镊子", "不對，換成鑷子"), ("剪刀", "剪刀"),
                 ("scissors", "scissors")]:
        check(f"「{a}」→「{b}」（{'OpenCC' if traditional_engine().startswith('OpenCC') else '內建表'}）", to_traditional(a) == b)

    print("== 14. 器械清點（準備手術 → 縫合）==")
    for text, kind in [("準備手術", "prep"), ("開始手術", "prep"), ("Start case", "prep"), ("縫合", "close"),
                       ("Closing", "close"), ("縫合了", "close"),
                       ("缝合", "close"), ("缝合。", "close"), ("准备手术", "prep"), ("逢合", "close"),
                       ("準備縫合", "close"), ("Clothing.", "close")]:
        check(f"「{text}」→ {kind}", parse_command(text).kind == kind)
    tray2 = [_mk_inst("scissors", (150, 250)), _mk_inst("scissors", (150, 400)), _mk_inst("marker_pen", (150, 600))]
    s = _Sim()
    s.insts = list(tray2)
    s.voice("縫合")
    check("沒說過準備手術就說縫合 →「請先說準備手術」", s.flow.state == S.IDLE and s.sp.said[-1] == "請先說準備手術")
    s.voice("準備手術")
    check("準備手術 → 進入清點掃描", s.flow.state == S.COUNT)
    check("掃描完 → 唸出基準「剪刀2、麥克筆1」",
          s.until_state(S.IDLE, 5) and s.sp.said[-1] == "清點基準：剪刀2、麥克筆1")
    check("基準：盤上剪刀 2、麥克筆 1",
          s.flow.ledger.count("scissors", "tray") == 2 and s.flow.ledger.count("marker_pen", "tray") == 1)
    # 叫剪刀 → 交到醫師手上
    s.voice("剪刀")
    s.until_state(S.WAIT_HAND)
    s.insts = [tray2[1], tray2[2]]                      # 盤上少一把剪刀（被手臂拿走了）
    s.hands = [_mk_hand((640, 360))]
    s.until_state(S.CONFIRM, 15)
    s.hands = [_mk_hand((640, 360), fist=True)]
    s.until_state(S.IDLE, 15)
    check("交付後記錄：剪刀 1 把在醫師手上", s.flow.ledger.count("scissors", "surgeon") == 1)
    s.hands = []
    s.voice("縫合")
    s.until_state(S.IDLE, 5)
    check("縫合時剪刀還在醫師手上 → 嘟嘟＋「清點不符：剪刀1把未收回」",
          s.sp.said[-1] == "清點不符：剪刀1把未收回" and s.snd.errors >= 1)
    # 拿走器械 → 已使用區
    s.hands = [_mk_hand((640, 360), fist=True)]
    s.insts = [tray2[1], tray2[2], _mk_inst("scissors", (650, 365))]
    s.voice("拿走")
    s.until_state(S.TB_WAIT, 10)
    s.hands = [_mk_hand((640, 360), fist=False)]
    s.until_state(S.IDLE, 15)
    check("拿走後記錄：剪刀 1 把在已使用區", s.flow.ledger.count("scissors", "used") == 1
          and s.flow.ledger.count("scissors", "surgeon") == 0)
    s.hands, s.insts = [], [tray2[1], tray2[2]]
    s.voice("縫合")
    s.until_state(S.IDLE, 5)
    check("都收回了 →「清點完成，數量相符」", s.sp.said[-1] == "清點完成，數量相符")
    # 有人直接用手從盤裡拿走麥克筆（沒經過機器人）
    s.insts = [tray2[1]]
    s.voice("縫合")
    s.until_state(S.IDLE, 5)
    check("盤中麥克筆不見（不是機器人拿的）→「清點不符：盤中少1把麥克筆」", s.sp.said[-1] == "清點不符：盤中少1把麥克筆")
    s.voice("縫合")
    s.until_state(S.IDLE, 5)
    check("再說縫合 → 改報「麥克筆1把未收回」", s.sp.said[-1] == "清點不符：麥克筆1把未收回")
    s.insts = [tray2[1], tray2[2]]                      # 醫師自己把麥克筆放回盤
    s.voice("縫合")
    s.until_state(S.IDLE, 5)
    check("醫師自己放回盤 → 自動對上「清點完成」", s.sp.said[-1] == "清點完成，數量相符"
          and s.flow.ledger.count("marker_pen", "tray") == 1)
    # 掃描時手擋在盤上
    s.hands = [_mk_hand((150, 360))]
    s.voice("縫合")
    s.step(2.0)
    check("手擋在盤上 → 等待，不算進掃描", s.flow.state == S.COUNT)
    check("一直擋著超過 6 秒 →「請把手移開盤」", s.until_state(S.IDLE, 6) and s.sp.said[-1] == "請把手移開盤")
    s.hands = []
    # 手離開超時 → 放中立區；放在中立區的器械算有收回
    s.voice("剪刀")
    s.until_state(S.WAIT_HAND)
    s.insts = [tray2[2]]
    s.hands = [_mk_hand((640, 360))]
    s.until_state(S.INSERT, 10)
    s.hands = []
    s.until_state(S.IDLE, 25)
    check("手離開超時放中立區 → 記錄在中立區", s.flow.ledger.count("scissors", "neutral") == 1)
    s.insts = [tray2[2], _mk_inst("scissors", s.flow._mm2px(*NEUTRAL_DROP_MM))]
    s.voice("縫合")
    s.until_state(S.IDLE, 5)
    check("中立區看得到那把剪刀 →「清點完成」", s.sp.said[-1] == "清點完成，數量相符")
    # 取消：器械放回盤，記錄不變
    s.voice("麥克筆")
    s.step(0.5)
    s.voice("取消")
    s.until_state(S.IDLE, 15)
    check("夾取途中取消 → 麥克筆記回盤上", s.flow.ledger.count("marker_pen", "tray") == 1
          and s.flow.ledger.count("marker_pen", "arm") == 0)
    s.voice("Closing", "en")
    s.until_state(S.IDLE, 5)
    check("英文「Closing」→「Count correct」", s.sp.said[-1] == "Count correct")
    s.voice("準備手術", "zh")
    s.until_state(S.IDLE, 5)
    check("重說準備手術 → 重新建立基準", s.sp.said[-1] == "清點基準：麥克筆1"
          and s.flow.ledger.count("scissors", "used") == 0)

    print("== 17. 區域設定檔（JSON）==")
    g = TableMap(CALIB_IMG_NORM, CALIB_TABLE_MM)
    check("預設區域設定沒有問題", zone_problems(DEFAULT_ZONES, g) == [])
    bad = dict(DEFAULT_ZONES)
    bad["遞交區"] = (0.20, 0.00, 0.75, 1.00)                   # 左邊往盤裡伸 → 和盤重疊
    check("遞交區蓋到盤 → 偵測到重疊", any("重疊" in p for p in zone_problems(bad)))
    bad = dict(DEFAULT_ZONES)
    bad["中立區"] = (0.75, 0.00, 0.78, 0.50)
    check("中立區太窄 → 偵測到太小", any("太小" in p for p in zone_problems(bad)))
    bad = dict(DEFAULT_ZONES)
    bad["已使用區"] = (0.75, 0.50, 1.10, 1.00)
    check("超出畫面 → 偵測到", any("超出畫面" in p for p in zone_problems(bad)))
    with _tf.TemporaryDirectory() as d:
        path = os.path.join(d, "zones_test.json")
        custom = dict(DEFAULT_ZONES)
        custom["遞交區"] = (0.30, 0.10, 0.70, 0.90)              # 左手慣用、遞交區縮小
        save_zones_file(path, custom)
        check("存檔 → 讀回內容相同", load_zones_file(path, g) == custom)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(zones_to_json(bad), f)
        try:
            load_zones_file(path, g)
            check("讀到不合理的設定檔 → 拒絕載入", False)
        except ValueError:
            check("讀到不合理的設定檔 → 拒絕載入", True)
        with open(path, "w", encoding="utf-8") as f:
            f.write("{壞掉的檔案")
        try:
            load_zones_file(path, g)
            check("檔案壞掉 → 拒絕載入", False)
        except ValueError:                                      # json.JSONDecodeError 是 ValueError 的子類別
            check("檔案壞掉 → 拒絕載入", True)
        folder = os.path.join(d, "zone_presets")
        check("資料夾還不存在 → 清單是空的", list_zone_presets(folder) == [])
        for nm in ("王醫師", "3號手術室"):
            save_zones_file(preset_path(nm, folder), custom)          # 資料夾不存在時自動建立
        open(os.path.join(folder, "筆記.txt"), "w").close()           # 不是 .json → 不列出
        check("自訂名稱存進資料夾 → 下拉選單列出", list_zone_presets(folder) == ["3號手術室", "王醫師"])
        check("名稱有不能當檔名的字元 → 換成 _", zone_preset_name(' 王醫師 / 3號房? ') == "王醫師 _ 3號房_")
        check("名稱自己打了 .json → 去掉", zone_preset_name("李醫師.json") == "李醫師")
        check("只有空白或符號 → 視為空的", zone_preset_name("  ..  ") == "")
        check("還沒有「上次使用」紀錄 → None", read_last_preset(folder) is None)
        write_last_preset(preset_path("王醫師", folder), folder)
        check("記住上次使用「王醫師」→ 下次啟動找得到", read_last_preset(folder) == preset_path("王醫師", folder))
        with open(os.path.join(folder, ".last"), encoding="utf-8") as f:
            check("資料夾內的檔案只記檔名（專案搬家也能用）", f.read() == "王醫師.json")
        os.remove(preset_path("王醫師", folder))
        check("上次用的檔案被刪掉 → None（改用預設）", read_last_preset(folder) is None)
        print("== 18. 播報語速 ==")
        check("「+10%」「-20%」「10」都讀得懂", rate_pct("+10%") == 10 and rate_pct("-20%") == -20 and rate_pct(10) == 10)
        check("格式不對 → 用預設", rate_pct("快一點") == 10)
        check("選單名稱：+10% →「稍快 (+10%)」、0 →「正常 (+0%)」",
              rate_label(10) == "稍快 (+10%)" and rate_label(0) == "正常 (+0%)")
        check("設定檔手動改成 +15% → 顯示「自訂 (+15%)」", rate_label(15) == "自訂 (+15%)")
        rp = preset_path("張醫師", folder)
        save_zones_file(rp, custom, voice_rate=-20)
        check("語速跟區域一起存檔、讀回", read_voice_rate(rp) == -20 and load_zones_file(rp, g) == custom)
        save_zones_file(rp, custom)
        check("舊版設定檔沒有語速 → None（維持目前語速）", read_voice_rate(rp) is None)
        with open(rp, "w", encoding="utf-8") as f:
            json.dump(dict(zones_to_json(custom), voice_rate="+90%"), f)
        check("語速超出範圍 → 限制在 +50%", read_voice_rate(rp) == 50)
        spk = Speaker(log=lambda *a: None)
        spk.set_rate(-20)
        slow = spk._cache_path("剪刀", EDGE_VOICE)
        spk.set_rate(20)
        check("不同語速的語音快取分開存（不會播到舊語速）", slow != spk._cache_path("剪刀", EDGE_VOICE))
        spk.set_rate(99)
        check("Speaker 語速限制在 ±50%", spk.rate_pct == 50)
        spk.say("a")
        spk.say("b")
        spk.clear()
        check("語音測試連按 → 清掉還沒播的句子", spk._q.empty())
        spk.stop()
        backup = dict(ZONES)
        ZONES.update(custom)
        check("套用新區域後 zone_of 跟著改（原本屬於遞交區的點 → 區外）", zone_of(0.27, 0.5) == "區外")
        ZONES.update(backup)
        check("還原", zone_of(0.27, 0.5) == "遞交區")

    print("== 23. 拿走器械：看不到手不能當成鬆手 ==")
    def _tb_ready():
        s = _Sim()
        s.hands = [_mk_hand((640, 360), fist=True)]
        s.insts = [_mk_inst("scissors", (650, 365))]
        s.voice("拿走器械")
        s.until_state(S.TB_WAIT, 10)
        return s
    s = _tb_ready()
    s.step(0.5)
    s.hands = []                                        # 醫師還握著，但手被擋住、偵測不到
    s.step(1.0)
    check("握著時手被擋住 → 不算鬆手，不送走", s.flow.state == S.TB_WAIT and s.arm.gripper_closed)
    s.step(6.0)
    check("看不到手超過 5 秒 → 不鬆爪（器械不會掉）、仍夾著等待",
          s.flow.state == S.TB_WAIT and s.arm.gripper_closed and s.arm.holding)
    check("提醒「看不到手，請把手留在畫面中」", "看不到手，請把手留在畫面中" in s.sp.said)
    s.hands = [_mk_hand((640, 360), fist=False)]        # 手回到畫面、張開
    check("手回來並鬆開 → 送到已使用區", s.until_state(S.TB_TO_USED, 1.0))
    s = _tb_ready()
    s.hands = [_mk_hand((640, 360), fist=False)]        # 張開 0.2 秒（還沒滿 0.3 秒）就把手抽走
    s.step(0.2)
    s.hands = []
    check("看到鬆開後才把手抽走 → 算鬆手，送到已使用區", s.until_state(S.TB_TO_USED, 1.0))
    s = _tb_ready()
    s.hands = [_mk_hand((640, 360), fist=False)]        # 只閃一幀「張開」
    s.step(1 / 30)
    s.hands = []
    s.step(2.0)
    check("只閃一幀張開就不見 → 不算鬆手（偵測閃爍）", s.flow.state == S.TB_WAIT and s.arm.gripper_closed)
    s.voice("取消")
    check("看不到手時說「取消」→ 由醫師決定鬆爪退開", s.flow.state == S.CANCELING)
    s = _tb_ready()
    s.hands = []
    s.step(1.0)
    s.flow.on_double_tap()
    check("看不到手時踩兩下 → 強制鬆手", s.flow.state == S.FORCE)
    s = _tb_ready()
    check("手一直看得到且握著 → 5 秒後鬆爪「請再試一次」（照舊）",
          s.until_state(S.TB_ABORT, 6.0) and s.sp.said[-1] == "請再試一次")

    print("== 24. 語音問答（v5，RAG）==")
    if not RAG_OK:
        print(f"  （略過：找不到 surgical_rag.py：{RAG_ERR}）")
    else:
        for text, want in (("持針器要怎麼夾針", "question"), ("銳器要放在哪裡", "question"),
                           ("How do I take back an instrument?", "question"), ("剪刀都回來了嗎", "count_q"),
                           ("還缺哪一把", "count_q"), ("剪刀", "instrument"), ("可以給我剪刀嗎", "instrument"),
                           ("可以給我剪刀嗎？", "instrument"), ("Scissors?", "instrument"),
                           ("不是剪刀，要麥克筆", "redirect"), ("取消", "cancel"), ("不要剪刀", "cancel"),
                           ("準備手術", "prep"), ("縫合", "close"), ("拿走器械", "take_back")):
            check(f"「{text}」→ {want}", classify_voice(text).kind == want)
        s = _Sim()
        s.flow.rag_sync = True
        s.flow.rag = surgical_rag.SurgicalRAG(use_llm=False)
        s.insts = [_mk_inst("scissors", (150, 360))]
        s.voice("持針器要怎麼夾針")
        check("問句 → 手臂不動、維持待命、有回答", s.flow.state == S.IDLE and s.arm.is_idle() and len(s.sp.said) == 1)
        s.voice("剪刀")
        check("問完照樣可以叫器械", s.flow.state == S.FETCH)
        n0 = len(s.sp.said)
        s.voice("清點不符怎麼辦")
        check("夾取途中問問題 → 不中斷夾取、有回答", s.flow.state == S.FETCH and len(s.sp.said) == n0 + 1)
        s.voice("剪刀都回來了嗎")
        check("還沒準備手術就問清點 → 請先說準備手術", s.sp.said[-1] == SAY["count_no_base"])
        s.voice("持針器要怎麼夾針", conf=0.2)
        check("問句信心太低 → 請再說一次", s.sp.said[-1] == SAY["say_again"])
        s2 = _Sim()
        s2.flow.ledger.start({"scissors": 2, "marker_pen": 1})
        s2.flow.ledger.move("scissors", "tray", "surgeon")
        s2.voice("剪刀都回來了嗎")
        check("清點問題 → 說出剪刀在醫師手上", "醫師手上1把" in s2.sp.said[-1] and "剪刀" in s2.sp.said[-1])
        s2.flow.ledger.move("scissors", "surgeon", "used")
        s2.voice("還缺哪一把")
        check("都收回 → 器械都收回了", s2.sp.said[-1] == "器械都收回了")
        s2.flow.rag_busy = True
        s2.flow.rag = s.flow.rag
        s2.voice("銳器要放在哪裡")
        check("上一題還在回答 → 請稍等", s2.sp.said[-1] == SAY["wait_done"])

    print("== 25. 一般聊天＋串流播報（v5.1）==")
    if not RAG_OK:
        print(f"  （略過：找不到 surgical_rag.py：{RAG_ERR}）")
    else:
        RAG_CHAT = True
        for text, want in (("今天天氣好嗎", "chat"), ("你好", "chat"), ("Good morning", "chat"),
                           ("嗯", "none"), ("謝謝觀看", "none"), ("剪刀", "instrument"), ("取消", "cancel"),
                           ("持針器要怎麼夾針", "question"), ("剪刀都回來了嗎", "count_q")):
            check(f"「{text}」→ {want}", classify_voice(text).kind == want)
        check("短的聊天句才換語言重聽，長句不重聽",
              needs_lang_retry("剪到") and not needs_lang_retry("今天開完刀想去吃什麼好呢"))
        calls = []

        def fake_stream(msgs, on_sentence=None, **kw):   # 假 Ollama：一句一句吐
            calls.append(msgs)
            out = ["我沒有連網，", "查不到即時天氣。"] if "天氣" in msgs[-1]["content"] else ["好的。"]
            for x in out:
                on_sentence(x)
            return "".join(out), time.time()

        real_stream, surgical_rag.ollama_stream = surgical_rag.ollama_stream, fake_stream
        try:
            s = _Sim()
            s.flow.rag_sync = True
            s.flow.rag = surgical_rag.SurgicalRAG(use_llm=True, log=lambda *a: None)
            s.insts = [_mk_inst("scissors", (150, 360))]
            n0 = len(s.sp.said)
            s.voice("今天天氣好嗎")
            check("聊天 → 一句一句播報（2 句）、手臂不動、維持待命",
                  s.sp.said[n0:] == ["我沒有連網，", "查不到即時天氣。"] and s.flow.state == S.IDLE and s.arm.is_idle())
            check("聊天用聊天提示詞（不是 SOP 提示詞）", "沒有連網" in calls[-1][0]["content"])
            s.voice("那明天呢")
            check("聊天會記得上一輪", any(m["content"] == "今天天氣好嗎" for m in calls[-1]))
            s.voice("剪刀")
            check("聊完照樣可以叫器械", s.flow.state == S.FETCH)
            n0 = len(s.sp.said)
            s.voice("你好", conf=0.2)
            check("聊天信心太低 → 請再說一次（不亂聊）", s.sp.said[n0:] == [SAY["say_again"]])
            s.voice("持針器要怎麼夾針")
            check("SOP 有資料 → 用 SOP 提示詞", "參考資料" in calls[-1][-1]["content"])
        finally:
            surgical_rag.ollama_stream = real_stream
        RAG_CHAT = False

    print("== 26. 流程提示插隊到聊天前面（v5.2）==")

    class _TimedSpeaker(Speaker):
        """真的 Speaker（真的佇列、真的執行緒），只把語音引擎換成計時：每句 0.25 秒，可以被切斷"""

        def __init__(self):
            self.events = []
            super().__init__(log=lambda *a: None)

        def _prewarm(self):
            pass

        def _engines(self):
            return [("測試", self._fake), ("備援", self._fake)]

        def _fake(self, text):
            self.events.append(("開始", text, time.time()))
            t_end = time.time() + 0.25
            while time.time() < t_end:
                if self._cut.is_set():
                    self.events.append(("切斷", text, time.time()))
                    return False
                time.sleep(0.005)
            self.events.append(("唸完", text, time.time()))
            return True

        def finished(self):
            return [x for e, x, _ in self.events if e == "唸完"]

        def wait(self, n, timeout=5.0):
            t_end = time.time() + timeout
            while len(self.finished()) < n and time.time() < t_end:
                time.sleep(0.01)
            time.sleep(0.05)
            return self.finished()

    sp = _TimedSpeaker()
    tk1 = sp.chat_token()
    for x in ("聊天一", "聊天二", "聊天三"):
        sp.say(x, chat=tk1)
    time.sleep(0.1)                                       # 「聊天一」唸到一半
    t_say = time.time()
    sp.say("請鬆手")
    done = sp.wait(4)
    t_on = next((t for e, x, t in sp.events if e == "開始" and x == "請鬆手"), 1e18)
    check(f"聊天唸到一半來了提示 → {(t_on - t_say) * 1000:.0f} ms 內開始唸提示", t_on - t_say < 0.15)
    check("提示唸完 → 聊天從被切斷的那句接著唸，順序不變", done == ["請鬆手", "聊天一", "聊天二", "聊天三"])
    check("被切斷不會換備援引擎重唸", sum(1 for e, x, _ in sp.events if e == "開始" and x == "聊天一") == 2)
    n0 = len(done)
    tk1 = sp.chat_token()
    sp.say("聊天四", chat=tk1)
    time.sleep(0.08)
    sp.say("看不到手")
    sp.say("已放中立區")
    check("連續兩個提示 → 照先後唸完，再接聊天", sp.wait(n0 + 3)[n0:] == ["看不到手", "已放中立區", "聊天四"])
    n0 = len(sp.finished())
    sp.say("聊天五", chat=tk1)
    sp.say("聊天六", chat=tk1)
    time.sleep(0.08)
    check("說取消 → drop_chat 回報有聊天在唸", sp.drop_chat() is True)
    sp.say("聊天七", chat=tk1)                            # LLM 還在產生的後續句子
    sp.say("已取消")
    sp.wait(n0 + 2, timeout=1.0)
    check("取消後聊天不再唸，只唸「已取消」", sp.finished()[n0:] == ["已取消"])
    sp.say("新的一題", chat=sp.chat_token())
    check("取消後可以再問新的一題", sp.wait(n0 + 2)[n0:] == ["已取消", "新的一題"])
    t0 = time.time()
    threading.Timer(0.1, sp._cut.set).start()
    rc, _ = sp._play_cmd([sys.executable, "-c", "import time; time.sleep(5)"])
    check("真的播放程式也會被立刻停掉", rc is None and time.time() - t0 < 1.0)
    sp._cut.clear()
    check("沒被切斷時照常回傳結果", sp._play_cmd([sys.executable, "-c", "pass"])[0] == 0)
    sp.stop()

    print("== 27. 踩腳踏時聊天暫停（v5.3）==")
    sp = _TimedSpeaker()
    cp = ChatPause(sp)
    tk1 = sp.chat_token()
    sp.say("聊天一", chat=tk1)
    sp.say("聊天二", chat=tk1)
    time.sleep(0.1)
    t_press = time.time()
    cp.press()
    time.sleep(0.1)
    t_cut = next((t for e, x, t in sp.events if e == "切斷"), 1e18)
    check(f"一踩腳踏 → {(t_cut - t_press) * 1000:.0f} ms 內聊天停下來", t_cut - t_press < 0.1)
    cp.rec_start()
    time.sleep(0.4)
    check("踩著說話時聊天不出聲", sp.finished() == [] and sp.events[-1][0] == "切斷")
    sp.say("看不到手")
    check("踩著時流程提示照樣會唸", sp.wait(1) == ["看不到手"])
    cp.release()
    time.sleep(0.7)
    check("放開後還在辨識 → 聊天繼續等", sp.finished() == ["看不到手"])
    sp.say("剪刀")                                        # 口令的回覆
    cp.result()
    check("辨識完 → 先唸口令回覆，再從被切斷的那句接著聊",
          sp.wait(4) == ["看不到手", "剪刀", "聊天一", "聊天二"])
    n0 = 4
    sp.say("聊天三", chat=tk1)
    time.sleep(0.08)
    cp.press()                                            # 只是點踩，沒有錄音
    cp.release()
    time.sleep(0.2)
    check("點踩放開後先等一下（可能要踩第二下）", len(sp.finished()) == n0)
    check("沒有第二下 → 聊天自己恢復", sp.wait(n0 + 1)[n0:] == ["聊天三"])
    cp.press()
    cp.rec_start()
    cp.release()
    cp.press()                                            # 第一句還在辨識，又踩下去說第二句
    cp.rec_start()
    sp.say("聊天四", chat=tk1)
    cp.result()
    time.sleep(0.15)
    check("連續說兩句：第一句的結果回來時還踩著 → 不恢復", len(sp.finished()) == n0 + 1)
    cp.release()
    cp.result()
    check("兩句都處理完 → 恢復", sp.wait(n0 + 2)[-1] == "聊天四")
    cp.press()
    cp.rec_start()
    cp.result()                                           # 踩超過 6 秒：自動結束收音，結果比放開還早到
    sp.say("聊天五", chat=tk1)
    time.sleep(0.15)
    still = len(sp.finished()) == n0 + 2
    cp.release()
    check("踩太久自動結束收音 → 放開後才恢復，不會卡住", still and sp.wait(n0 + 3)[-1] == "聊天五")
    sp.say("聊天六", chat=tk1)
    time.sleep(0.08)
    cp.press()
    cp.rec_start()
    cp.release()
    sp.drop_chat()                                        # 說的是「取消」
    sp.say("已取消")
    cp.result()
    sp.wait(n0 + 5, timeout=0.8)
    check("踩著說「取消」→ 只唸「已取消」，聊天不再恢復", sp.finished()[n0 + 3:] == ["已取消"])
    sp.stop()

    print("== 28. 插隊與對話記憶 ==")

    class _MemRag:
        """假的問答：跟真的一樣一句一句回報，整段收完才寫進對話記憶"""
        chunks, sop_dir = [], ""

        def __init__(self):
            self.history = []

        def answer(self, text, lang, on_sentence=None):
            out = ["第一句。", "第二句。", "第三句。"]
            for i, x in enumerate(out):
                on_sentence(x)
                if i == 0 and self.hook:
                    self.hook()
            self.history.append((text, "".join(out)))
            from types import SimpleNamespace
            return SimpleNamespace(sources=[], mode="chat", first_ms=1, note="")

    s = _Sim()
    s.flow.rag_sync, s.flow.rag = True, _MemRag()
    s.flow.rag.hook = lambda: s.flow._say("gripped")       # 第一句唸到一半，流程提示插進來
    s.flow._answer_question("今天天氣好嗎", chat=True)
    check("聊天被提示插隊 → 對話記憶仍是完整回答",
          s.flow.rag.history == [("今天天氣好嗎", "第一句。第二句。第三句。")] and SAY["gripped"] in s.sp.said)
    s.insts = [_mk_inst("scissors", (150, 300))]
    s.voice("剪刀")
    check("叫器械不會寫進聊天記憶（不佔輪數）", s.flow.state == S.FETCH and len(s.flow.rag.history) == 1)
    s = _Sim()
    s.flow.rag_sync, s.flow.rag = True, _MemRag()
    s.flow.rag.hook = lambda: s.sp.drop_chat()             # 唸第一句時醫師說「停止」
    s.flow._answer_question("講個笑話", chat=True)
    check("回答途中取消 → 後面的句子不播，對話記憶仍完整",
          s.sp.said == ["第一句。"] and s.flow.rag.history[0][1] == "第一句。第二句。第三句。")
    s = _Sim()
    langs, say0 = [], s.sp.say
    s.sp.say = lambda text, lang="zh", chat=None: (langs.append((text, lang)), say0(text, lang, chat))
    s.flow.rag_sync, s.flow.rag = True, _MemRag()
    s.flow.rag.hook = lambda: s.voice("scissors", "en")    # 中文回答唸到一半，醫師改說英文
    s.flow._answer_question("今天天氣好嗎", chat=True)
    check("回答途中改說英文 → 提示用英文，剩下的中文回答仍用中文語音",
          langs == [("第一句。", "zh"), ("No scissors on tray", "en"), ("第二句。", "zh"), ("第三句。", "zh")])
    s = _Sim()
    s.sp.chat_on = True
    s.voice("stop", "en")
    check("聊天中說「stop」→「Cancelled」", s.sp.said[-1] == SAY_EN["canceled"])
    s.flow.lang = "zh"
    s.sp.chat_on = True
    s.voice("停止")
    check("待命時聊天中說「停止」→「已取消」", s.sp.said[-1] == SAY["canceled"])
    s.voice("停止")
    check("沒有聊天也沒有動作時說「停止」→ 照舊「沒有可取消的」", s.sp.said[-1] == SAY["nothing"])

    n_ok = sum(1 for _, ok in results if ok)
    print(f"\n結果：{n_ok}/{len(results)} 通過")
    return n_ok == len(results)


# =============================================================================
# 16. GUI 主程式（暗色 Tkinter）
# =============================================================================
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
        if self.arm.is_real and (MOCK_HAND or MOCK_INST):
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
        path = os.path.join(HERE, WEIGHT_FILE)
        if os.path.exists(path):
            self.load_weight(path)
        else:
            self._inst_unavailable(f"找不到 {WEIGHT_FILE}（可按「選擇權重」）")

    def _inst_unavailable(self, why):
        """器械模型無法使用：有 --mock-inst 才換假剪刀，否則器械辨識停用（叫器械會說「盤中沒有」，不會動）"""
        if MOCK_INST:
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
            if MOCK_HAND:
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


# =============================================================================
# 17. 進入點
# =============================================================================
def main():
    global MOCK_HAND, MOCK_INST
    MOCK_HAND, MOCK_INST = parse_mock_flags(sys.argv)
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