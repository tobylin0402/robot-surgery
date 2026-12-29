
"""腳踏事件判定。"""
from scrub_robot.config import *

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