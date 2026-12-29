"""流程自我測試：不需要攝影機、麥克風。"""
import math
import os
import queue
import sys
import threading
import time
from collections import Counter, deque

import cv2
import numpy as np

from scrub_robot import config
from scrub_robot.config import *
from scrub_robot.common import *
from scrub_robot.voice import surgical_rag
from scrub_robot.voice.pedal import *
from scrub_robot.voice.speaker import *
from scrub_robot.voice.listener import *
from scrub_robot.vision.geometry import *
from scrub_robot.vision.perception import *
from scrub_robot.arm.sim import *
from scrub_robot.flow.controller import *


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
    chat_saved, config.RAG_CHAT = config.RAG_CHAT, False      # 1～23 節測的是原本口令行為；聊天在第 25 節另外測
    try:
        return _run_selftest()
    finally:
        config.RAG_CHAT = chat_saved


def _run_selftest():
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
    old_dir = config.BREEZE_DIR
    with _tf.TemporaryDirectory() as d:
        config.BREEZE_DIR = d
        check("還沒下載 → 找不到（會自動下載）", find_breeze_dir() is None)
        for v in ("int8", BREEZE_VARIANT):
            os.makedirs(os.path.join(d, v))
            open(os.path.join(d, v, "model.bin"), "w").close()
        check(f"有多個版本 → 選設定的 {BREEZE_VARIANT}", find_breeze_dir() == os.path.join(d, BREEZE_VARIANT))
    config.BREEZE_DIR = old_dir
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
    check("程式預設（未經 main 設定）不使用 Mock", config.MOCK_HAND is False and config.MOCK_INST is False)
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
        config.RAG_CHAT = True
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
        config.RAG_CHAT = False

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