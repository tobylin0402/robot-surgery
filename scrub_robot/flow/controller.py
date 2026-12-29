"""流程狀態機。"""
import math
import threading
import time
from collections import Counter, deque

import cv2
import numpy as np

from scrub_robot.config import *
from scrub_robot.common import *
from scrub_robot.voice import surgical_rag
from scrub_robot.voice.commands import *
from scrub_robot.vision.perception import *
from scrub_robot.flow.grip import *
from scrub_robot.flow.ledger import *
from scrub_robot.flow.voice_log import *
from scrub_robot.flow.voice_log import _fmt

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
