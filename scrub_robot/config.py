
import os
import re
import sys
from dataclasses import dataclass

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) 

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
WEIGHT_FILE = "V13_best.pt"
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
TASK_MODEL_PATH = os.path.join(HERE, "models", "hand_landmarker.task")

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

