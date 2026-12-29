"""進入點：只負責讀參數與啟動。"""
import sys

from scrub_robot import config
from scrub_robot.common import parse_mock_flags


def main():
    config.MOCK_HAND, config.MOCK_INST = parse_mock_flags(sys.argv)
    if "--mic-test" in sys.argv:
        from scrub_robot.voice.listener import run_mic_test
        sys.exit(0 if run_mic_test() else 1)
    if "--selftest" in sys.argv:
        from tests.selftest import run_selftest
        sys.exit(0 if run_selftest() else 1)
    from scrub_robot.ui.app import TK_ERR, TK_OK, App
    if not TK_OK:
        print(f"[錯誤] 無法匯入 tkinter：{TK_ERR}（Ubuntu 請執行 sudo apt install python3-tk）")
        sys.exit(1)
    App().mainloop()


if __name__ == "__main__":
    main()