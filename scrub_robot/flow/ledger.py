"""器械清點。"""
import numpy as np

from scrub_robot.config import *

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