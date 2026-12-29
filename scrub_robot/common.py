
"""共用小工具：角度、區域設定檔、計時器。"""
import json
import math
import os
import re

import numpy as np

from scrub_robot.config import *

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
