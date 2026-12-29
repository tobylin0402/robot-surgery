"""語音紀錄 CSV。"""
import csv
import os
import time

from scrub_robot.config import *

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