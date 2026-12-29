# -*- coding: utf-8 -*-
"""
VoicePlam_Gear_web.py：手術器械遞交流程整合系統（網頁版介面）
==================================================================
給沒有螢幕的 Jetson 用：Jetson 負責全部運算與控制，畫面改用瀏覽器看。
  * 流程、語音、影像辨識、清點、手臂、問答：全部沿用 VoicePlam_Gear_v5.py（直接 import，不重寫）
  * 介面：原本的 Tkinter 視窗 → 網頁（FastAPI）。平板、筆電、手機打開瀏覽器就能看
  * 腳踏：直接讀插在 Jetson 上的 USB 鍵盤／USB 腳踏（evdev），不經過網頁和網路
          → 網路斷線、瀏覽器關掉，腳踏和 ESC 急停照樣有效
  * 攝影機、麥克風、喇叭：都是 Jetson 本機的（網頁那台裝置的鏡頭、麥克風不會用到）

架構：
  Jetson：攝影機 → MediaPipe／YOLO → 流程狀態機 → 手臂；麥克風 → Breeze → 口令；鍵盤（腳踏）→ 收音
     │  把畫好的畫面（MJPEG）和狀態（JSON）傳出去
  網頁：只負責「看」和「設定」（器械信心、語速、區域、權重…）

-----------------------------------------------------------------
安裝（在原本 v5 的環境上多裝這些）：
    pip install fastapi uvicorn evdev
    # evdev 安裝失敗時先：sudo apt install python3-dev build-essential
    sudo usermod -aG input $USER     # 讀鍵盤需要 input 群組權限，執行後要重新登入

執行（和 VoicePlam_Gear_v5.py、surgical_rag.py 放在同一個資料夾）：
    python VoicePlam_Gear_web.py                     # 啟動，瀏覽器開 http://<Jetson 的 IP>:8000
    python VoicePlam_Gear_web.py --list-input        # 列出所有輸入裝置（找鍵盤／腳踏是哪一個）
    python VoicePlam_Gear_web.py --pedal-device /dev/input/event3   # 指定用哪一個鍵盤當腳踏
    python VoicePlam_Gear_web.py --pedal-key KEY_B   # 腳踏送出的按鍵不是空白鍵時（USB 腳踏常見 KEY_B、KEY_PAGEDOWN）
    python VoicePlam_Gear_web.py --grab              # 獨佔這把鍵盤（按鍵不會跑到終端機；程式執行期間鍵盤只能當腳踏）
    python VoicePlam_Gear_web.py --pedal web         # 開發測試用：不用實體鍵盤，改用網頁的「按住說話」按鈕／瀏覽器空白鍵
    python VoicePlam_Gear_web.py --pedal both        # 兩種都可以
    python VoicePlam_Gear_web.py --mock              # 沒有攝影機／權重時測流程（網頁上滑鼠＝掌心，同 v5）
    python VoicePlam_Gear_web.py --port 8080 --stream-fps 10 --stream-width 960   # 改連接埠、降低畫面傳輸量
    python VoicePlam_Gear_web.py --selftest          # 直接跑 v5 的自我測試
    python VoicePlam_Gear_web.py --mic-test          # 直接跑 v5 的麥克風測試

鍵盤（插在 Jetson 上）：
    空白鍵（或 --pedal-key 指定的鍵）= 腳踏：按住 0.6 秒說話、快速按兩下強制鬆手
    ESC = 軟體急停（本機讀取，網路斷了也有效）
網頁：
    右上「軟體急停」按鈕、瀏覽器裡按 ESC 也會急停（輔助用；網路斷線時無效，以 Jetson 鍵盤與實體急停為準）

安全：
    * 網頁沒有帳號密碼，請只在手術室內部網路或 Tailscale 使用，不要開放到外網
    * 實體急停按鈕（直接切斷伺服電源）一定要另外保留
-----------------------------------------------------------------
"""
import argparse
import heapq
import importlib
import json
import os
import queue
import sys
import threading
import time
from collections import deque

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

# 核心程式（流程、語音、辨識）：之後改版成 v6，只要改這一行，或執行時設環境變數 VP_CORE=VoicePlam_Gear_v6
CORE_MODULE = os.getenv("VP_CORE", "VoicePlam_Gear_v5")
C = importlib.import_module(CORE_MODULE)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

PEDAL_COLORS = {"收音中": "#2e7d32", "尾音": "#1565c0", "辨識中": "#6a1b9a", "語音未就緒": "#c62828", "按下": "#f9a825"}
WEIGHT_EXTS = (".pt", ".engine", ".onnx")      # 權重下拉選單列出的檔案（.engine = TensorRT，Jetson 建議用）


# =============================================================================
# 1. 腳踏：直接讀插在 Jetson 上的 USB 鍵盤／腳踏（evdev，不需要桌面、不經過網頁）
# =============================================================================
def list_input_devices():
    """--list-input：列出所有輸入裝置，找出鍵盤／腳踏是哪一個"""
    try:
        import evdev
    except Exception as e:  # noqa: BLE001
        print(f"[錯誤] 無法匯入 evdev（{e}）→ 執行：{C.pip_hint('evdev')}")
        return False
    paths = evdev.list_devices()
    if not paths:
        print("找不到任何輸入裝置：可能是權限不足 → sudo usermod -aG input $USER，然後重新登入")
        return False
    for p in paths:
        try:
            d = evdev.InputDevice(p)
            keys = set(d.capabilities().get(evdev.ecodes.EV_KEY, []))
            tag = "有空白鍵" if evdev.ecodes.KEY_SPACE in keys else ("有按鍵" if keys else "沒有按鍵")
            print(f"  {p:<22} {d.name}（{tag}）")
        except Exception as e:  # noqa: BLE001
            print(f"  {p:<22} 無法開啟：{e}")
    print("\n指定腳踏：python VoicePlam_Gear_web.py --pedal-device /dev/input/eventX")
    return True


class EvdevPedal(threading.Thread):
    """
    背景執行緒：讀鍵盤事件 → 腳踏按下／放開、ESC 急停。
    evdev 分得出「按下 1／放開 0／自動重複 2」，不用像 Tkinter 那樣猜 40 ms 內的自動重複。
    鍵盤被拔掉 → 每 2 秒重新尋找，插回來自動恢復。
    """

    def __init__(self, device, key_name, grab, on_down, on_up, on_esc, log):
        super().__init__(daemon=True)
        self.device, self.key_name, self.grab = device, key_name, grab
        self.on_down, self.on_up, self.on_esc, self.log = on_down, on_up, on_esc, log
        self.status, self.status_msg = "starting", "腳踏：啟動中"
        self.running = True
        self.dev_name = ""

    def _find(self, evdev, key):
        """有指定路徑就用它；沒有就找第一個有這個按鍵的裝置（名稱含 pedal／foot 的優先）"""
        if self.device:
            return evdev.InputDevice(self.device)
        cands = []
        for p in evdev.list_devices():
            try:
                d = evdev.InputDevice(p)
                if key in d.capabilities().get(evdev.ecodes.EV_KEY, []):
                    cands.append(d)
            except Exception:  # noqa: BLE001
                continue
        if not cands:
            return None
        cands.sort(key=lambda d: 0 if any(w in d.name.lower() for w in ("pedal", "foot")) else 1)
        return cands[0]

    def run(self):
        try:
            import evdev
        except Exception as e:  # noqa: BLE001
            self.status, self.status_msg = "fail", f"腳踏無法使用：缺 evdev（{e}）→ {C.pip_hint('evdev')}"
            self.log(self.status_msg, "err")
            return
        key = evdev.ecodes.ecodes.get(self.key_name)
        if key is None:
            self.status, self.status_msg = "fail", f"腳踏無法使用：不認得按鍵名稱 {self.key_name}（例如 KEY_SPACE、KEY_B）"
            self.log(self.status_msg, "err")
            return
        esc = evdev.ecodes.KEY_ESC
        warned = False
        while self.running:
            try:
                dev = self._find(evdev, key)
                if dev is None:
                    raise OSError("找不到有這個按鍵的鍵盤（沒插上，或權限不足：sudo usermod -aG input $USER 後重新登入）")
                if self.grab:
                    dev.grab()
                self.dev_name = dev.name
                self.status, self.status_msg = "ok", f"腳踏：{dev.name}（{dev.path}，{self.key_name}{'，獨佔' if self.grab else ''}）"
                self.log(self.status_msg, "ok")
                warned = False
                for ev in dev.read_loop():
                    if not self.running:
                        break
                    if ev.type != evdev.ecodes.EV_KEY or ev.value == 2:     # 2 = 自動重複 → 忽略
                        continue
                    if ev.code == key:
                        (self.on_down if ev.value == 1 else self.on_up)()
                    elif ev.code == esc and ev.value == 1:
                        self.on_esc()
            except Exception as e:  # noqa: BLE001
                if not self.running:
                    break
                self.status, self.status_msg = "fail", f"腳踏無法使用：{e}"
                if not warned:
                    self.log(self.status_msg + "（每 2 秒自動重試）", "err")
                    warned = True
                time.sleep(2.0)

    def stop(self):
        self.running = False


# =============================================================================
# 2. 網頁版主程式：做原本 Tkinter App 做的事，但不開任何視窗
#    執行緒安全：流程狀態機只在「主迴圈執行緒」操作；網頁、腳踏、語音都把工作丟進佇列交給它
# =============================================================================
class WebApp:
    def __init__(self, args):
        self.args = args
        self.running = True
        self.server = None                     # uvicorn.Server（「結束程式」要叫它停）
        self._log_lock = threading.Lock()
        self.log_buf, self.log_seq = deque(maxlen=800), 0
        self.cmd_q = queue.Queue()
        self._timers, self._timer_n = [], 0
        self.geo = C.TableMap(C.CALIB_IMG_NORM, C.CALIB_TABLE_MM)
        self.zone_edit, self.zone_drag, self.zone_dirty = False, None, False
        self.zone_path = C.ZONES_FILE
        self.builder = C.PerceptionBuilder()
        self.frame = np.zeros((C.FRAME_H, C.FRAME_W, 3), dtype=np.uint8)
        self.perc = C.Perception.empty(time.time())
        self.mock_cam, self.cam_fail, self.mock_yolo_frame = False, False, None
        self.mouse, self.mouse_down, self.mock_angle = None, False, 90.0   # Mock 掌心：網頁上的滑鼠（正規化座標）
        self.fonts = {s: C.load_cjk_font(s) for s in (18, 22, 28, 72)}
        f28 = self.fonts[28]

        def _w(z):
            try:
                return int(f28.getlength(z))
            except Exception:  # noqa: BLE001
                return 28 * len(z)
        self._detail_x = 14 + max(_w(z) for z in C.STATE_ZH.values()) + 24
        self.rec_phase, self._rec_active = "待命", False
        self.voice_text, self.cmd_text, self.cmd_color = "尚無語音", "", "#a5d6a7"
        self.weight_status, self.weight_name = "權重：尚未載入", ""
        self.t_mock_frame = 0.0
        # 介面設定（原本是 Tkinter 的勾選框、輸入欄）
        self.mirror = C.MIRROR_DEFAULT
        self.side_check, self.flip_side = True, False
        self.smooth = C.SMOOTH_DEFAULT
        self.inst_on, self.inst_conf, self.imgsz = True, C.YOLO_CONF_DEFAULT, int(C.YOLO_IMGSZ_DEFAULT)
        self.auto_collect = C.NEUTRAL_AUTO_COLLECT
        # 網頁畫面（MJPEG）：有人在看才畫，沒人看就不花 CPU 畫圖、壓縮
        self.jpeg, self.jpeg_id = None, 0
        self.jpeg_cond = threading.Condition()
        self.viewer_t, self.t_encode = 0.0, 0.0
        self.snap, self.snap_lock, self.t_snap = {}, threading.Lock(), 0.0

        self.sound = C.SoundFX(self.log)
        self.speaker = C.Speaker(self.log)
        self.arm = C.SimArm(C.ARM_HOME)
        if self.arm.is_real and (C.MOCK_HAND or C.MOCK_INST):
            raise SystemExit("[錯誤] 接實體手臂時不能使用 --mock / --mock-hand / --mock-inst（假資料會讓手臂真的動）")
        if C.RAG_ENABLED and C.RAG_OK and C.RAG_USE_LLM:
            C.surgical_rag.warmup(log=lambda m: self.log(m, "info"))
        self.flow = C.FlowController(self.arm, self.speaker, self.sound, self.geo, log=self.log,
                                     voice_log=C.VoiceLog(C.new_voice_log_path(), self.log))
        self.pedal = C.PedalDetector()
        self.cap = C.CaptureWorker(C.CAMERA_INDEX)
        self.cap.mirror = self.mirror
        self.cap.start()
        self.cap_reported = False
        self.inst_worker = C.InstrumentWorker(self._frame_for_yolo, self.log)
        self.inst_worker.start()
        self.voice = C.VoiceWorker(self.post, self._on_voice_result, self.log)
        self.voice.start()
        self.evpedal = None
        if args.pedal in ("evdev", "both"):
            self.evpedal = EvdevPedal(args.pedal_device, args.pedal_key, args.grab,
                                      on_down=lambda: self.post(self._pedal_press, time.time()),
                                      on_up=lambda: self.post(self._pedal_release, time.time()),
                                      on_esc=lambda: self.post(self._estop_key), log=self.log)
            self.evpedal.start()
        pedal_hint = {"evdev": f"Jetson 鍵盤的 {args.pedal_key}", "web": "網頁「按住說話」按鈕／瀏覽器空白鍵",
                      "both": f"Jetson 鍵盤的 {args.pedal_key} 或網頁按鈕"}[args.pedal]
        self.log(f"程式啟動（網頁版）：腳踏 = {pedal_hint}；按住 0.6 秒說話、快速按兩下強制鬆手；ESC = 軟體急停", "step")
        self.log("手臂目前為模擬手臂（SimArm）；實體急停按鈕請另外保留", "warn")
        self._load_zones_at_start()
        self.after(0.3, self._auto_load_weight)
        self.t_prev = time.time()
        self.loop_thread = threading.Thread(target=self._loop, daemon=True)
        self.loop_thread.start()

    # ---------------------------------------------------------------- 基本
    def log(self, msg, tag=None):
        """任何執行緒都可呼叫：存進紀錄（網頁用流水號只抓新的）並印到終端機"""
        ts = time.strftime("%H:%M:%S")
        with self._log_lock:
            self.log_seq += 1
            self.log_buf.append((self.log_seq, ts, str(msg), tag or ""))
        print(f"[{ts}] {msg}", flush=True)

    def post(self, func, *args):
        """交給主迴圈執行緒執行（不等結果）"""
        self.cmd_q.put((func, args, None))

    def call(self, func, *args, timeout=3.0):
        """交給主迴圈執行緒執行，等它做完拿回結果（網頁按鈕用）"""
        box, ev = {}, threading.Event()
        self.cmd_q.put((func, args, (box, ev)))
        if not ev.wait(timeout):
            return {"ok": False, "msg": "主程式忙碌中，請再試一次"}
        if "err" in box:
            return {"ok": False, "msg": f"錯誤：{box['err']}"}
        return box.get("ret") or {"ok": True}

    def after(self, sec, func):
        """取代 Tkinter 的 after()：sec 秒後在主迴圈執行"""
        self._timer_n += 1
        heapq.heappush(self._timers, (time.time() + sec, self._timer_n, func))

    def _drain(self):
        waiting = []                           # 等結果的網頁指令：先更新狀態再回覆，網頁才不會短暫顯示舊值（勾選框跳回去）
        while True:
            try:
                func, args, reply = self.cmd_q.get_nowait()
            except queue.Empty:
                break
            try:
                ret = func(*args)
                if reply:
                    reply[0]["ret"] = ret
            except Exception as e:  # noqa: BLE001
                self.log(f"指令執行例外：{e}", "err")
                if reply:
                    reply[0]["err"] = str(e)
            if reply:
                waiting.append(reply[1])
        if waiting:
            try:
                snap = self._snapshot()
                with self.snap_lock:
                    self.snap = snap
            except Exception as e:  # noqa: BLE001
                self.log(f"狀態更新例外：{e}", "err")
            for ev in waiting:
                ev.set()
        now = time.time()
        while self._timers and self._timers[0][0] <= now:
            _, _, func = heapq.heappop(self._timers)
            try:
                func()
            except Exception as e:  # noqa: BLE001
                self.log(f"排程工作例外：{e}", "err")

    # ---------------------------------------------------------------- 主迴圈（取代 Tkinter 的 self.after(15, self.loop)）
    def _loop(self):
        while self.running:
            t0 = time.time()
            try:
                self._loop_once()
            except Exception as e:  # noqa: BLE001
                self.log(f"主迴圈例外：{e}", "err")
            time.sleep(max(0.0, 0.015 - (time.time() - t0)))

    def _loop_once(self):
        now = time.time()
        dt = min(max(now - self.t_prev, 0.0), 0.1)
        self.t_prev = now
        self._drain()
        self._check_capture()
        self.cap.mirror = self.mirror
        self.inst_worker.enabled = self.inst_on
        self.inst_worker.conf = self.inst_conf
        self.inst_worker.imgsz = self.imgsz
        self.flow.neutral_auto = self.auto_collect and not self.zone_edit

        new = False
        if self.mock_cam:
            if now - self.t_mock_frame >= 1.0 / 30:
                self.t_mock_frame = now
                frame = np.full((C.FRAME_H, C.FRAME_W, 3), 40, dtype=np.uint8)
                self.mock_yolo_frame = (frame.copy(), now, False)
                dets, raw = self._current_instruments()
                mp_px = None if (self.mouse is None or self.zone_edit) else (self.mouse[0] * C.FRAME_W,
                                                                             self.mouse[1] * C.FRAME_H)
                self.perc = self.builder.build_mock(now, C.FRAME_W, C.FRAME_H, mp_px, self.mouse_down, self.mock_angle,
                                                    dets, inst_mock=bool(raw and raw.get("mock")))
                self.frame, new = frame, True
        elif self.cam_fail:
            if now - self.t_mock_frame >= 0.2:
                self.t_mock_frame = now
                self.frame = np.zeros((C.FRAME_H, C.FRAME_W, 3), dtype=np.uint8)
                self.perc = C.Perception.empty(now)
                new = True
        else:
            data = self.cap.get()
            if data is not None:
                frame, hands, t = data
                h, w = frame.shape[:2]
                dets, raw = self._current_instruments()
                self.perc = self.builder.build(t, w, h, hands, dets, self.cap.mirror, self.flip_side,
                                               self.side_check, self.smooth, inst_mock=bool(raw and raw.get("mock")))
                self.frame, new = frame, True
        perc = self.perc
        if now - perc.t > C.PERCEPTION_STALE_SEC:
            perc = perc.blind(now)

        for ev in self.pedal.tick(now):
            self._on_pedal(ev)
        self.arm.update(dt)
        self.flow.tick(now, perc)
        # 有人在看網頁、且到了下一幀的時間才畫圖＋壓縮（沒人看就省下這些運算）
        if (new and now - self.viewer_t < 2.0 and now - self.t_encode >= 1.0 / max(1, self.args.stream_fps)):
            self.t_encode = now
            self._publish(self._render(perc))
        if now - self.t_snap >= 0.1:
            self.t_snap = now
            snap = self._snapshot()
            with self.snap_lock:
                self.snap = snap

    # ---------------------------------------------------------------- 攝影機、器械（同 v5）
    def _frame_for_yolo(self):
        return self.mock_yolo_frame if self.mock_cam else self.cap.peek_yolo_frame()

    def _current_instruments(self):
        r = self.inst_worker.get()
        if not self.inst_on or r is None:
            return [], r
        if time.time() - r["done"] > C.INST_STALE_SEC:
            return [], r
        if not self.mock_cam and r["mirror"] != self.mirror:
            return [], r
        return r["dets"], r

    def _check_capture(self):
        st = self.cap.status
        if st == "fail" and not (self.mock_cam or self.cam_fail):
            if C.MOCK_HAND:
                self.mock_cam = True
                self.log(f"{self.cap.error} → Mock 掌心（--mock-hand）：網頁畫面上滑鼠移動＝掌心、按住左鍵＝握住、Q/E 旋轉", "warn")
                return
            self.cam_fail = True
            if self.cap_reported:
                self.log(f"攝影機中途失效（{self.cap.error}）→ 軟體急停；接回攝影機並重新啟動程式", "err")
                self.flow.estop()
            else:
                self.log(f"攝影機無法開啟（{self.cap.error}）→ 不使用模擬資料。只想用滑鼠測試流程，請加參數：--mock-hand（或 --mock）", "err")
        elif st == "ok" and not self.cap_reported:
            self.cap_reported = True
            self.log(f"攝影機已開啟；手部偵測：{self.cap.mode}", "ok")
            if self.cap.hand_error:
                self.log(f"MediaPipe 無法使用：{self.cap.hand_error}", "err")

    def _auto_load_weight(self):
        if not C.ULTRA_OK:
            self._inst_unavailable(f"無法匯入 ultralytics：{C.ULTRA_ERR}")
            return
        if self.args.weight:
            path = self.args.weight if os.path.isabs(self.args.weight) else os.path.join(HERE, self.args.weight)
        else:                                  # 同名的 TensorRT 檔（best_s.engine）存在就優先用（Jetson 快很多）
            base = os.path.join(HERE, C.WEIGHT_FILE)
            eng = os.path.splitext(base)[0] + ".engine"
            path = eng if os.path.exists(eng) else base
        if os.path.exists(path):
            self.load_weight(path)
        else:
            self._inst_unavailable(f"找不到 {os.path.basename(path)}（可在網頁「權重」選單選擇）")

    def _inst_unavailable(self, why):
        if C.MOCK_INST:
            self.log(f"{why} → 器械改用 Mock（--mock-inst）", "warn")
            self.inst_worker.set_model(C.MockModel(), True)
            self.weight_status, self.weight_name = "權重：Mock（盤裡一把假的旋轉剪刀）", ""
            return
        if self.inst_worker.model is None:
            self.weight_status = "權重：未載入（器械辨識停用）"
        self.log(f"{why} → 器械辨識無法使用，不使用模擬資料。只想測試流程，請加參數：--mock-inst（或 --mock）", "err")

    def load_weight(self, path):
        if not C.ULTRA_OK:
            self.log("ultralytics 未安裝，無法載入權重", "err")
            return {"ok": False, "msg": "ultralytics 未安裝"}
        name = os.path.basename(path)
        self.weight_status = f"權重：{name} 載入中…"
        self.log(f"載入器械模型 {name} …", "step")

        def job():
            try:
                m = C.RealModel(path, self.log)
                self.inst_worker.set_model(m, False)
                self.weight_status, self.weight_name = f"權重：{name}", name
                self.log(f"器械模型載入完成：{m.names}｜{m.device_desc}", "ok")
                if m.task != "pose":
                    self.log("注意：不是 pose 模型，沒有關鍵點，器械方向無法計算", "warn")
            except Exception as e:  # noqa: BLE001
                self.post(self._inst_unavailable, f"器械模型載入失敗：{e}")
        threading.Thread(target=job, daemon=True).start()
        return {"ok": True, "msg": f"載入 {name} 中…"}

    # ---------------------------------------------------------------- 腳踏（同 v5，Tkinter 的 after 改成自己的排程）
    def _pedal_press(self, t):
        for ev in self.pedal.press(t):
            self._on_pedal(ev)

    def _pedal_release(self, t):
        for ev in self.pedal.release(t):
            self._on_pedal(ev)

    def _estop_key(self):
        self.log("鍵盤 ESC：軟體急停", "warn")
        self.flow.estop()

    def _on_pedal(self, ev):
        kind, _ = ev
        if kind == "LONG_START":
            if self.zone_edit:
                self.sound.error()
                self.log("區域編輯中：腳踏停用，請先按「完成編輯」", "warn")
                return
            if self.flow.state == C.S.ESTOP:
                self.log("急停中：腳踏無效", "warn")
                return
            if not self.voice.ready():
                self.sound.error()
                self.rec_phase = "語音未就緒"
                self.after(2.0, lambda: setattr(self, "rec_phase", "待命") if self.rec_phase == "語音未就緒" else None)
                self.log(f"語音尚未就緒：{self.voice.status_msg}", "warn")
                return
            self._rec_active = True
            self.rec_phase = "收音中"
            self.sound.ding_up()
            self.voice.start_recording(skip_sec=C.DING_SEC)
        elif kind == "LONG_END":
            if not self._rec_active:
                return
            self._rec_active = False
            self.rec_phase = "尾音"
            self.voice.stop_recording(C.REC_TAIL_SEC)
            self.after(C.REC_TAIL_SEC, self._after_tail)
        elif kind == "DOUBLE_TAP":
            self.log("腳踏：按兩下", "info")
            self.flow.on_double_tap()
        elif kind == "INVALID":
            self.log("腳踏按住時間介於點按與長按之間，忽略", "info")

    def _after_tail(self):
        self.sound.ding_down()
        self.rec_phase = "辨識中"

    def _on_voice_result(self, res):
        self.rec_phase = "待命"
        if res.get("ok"):
            lang = C.LANG_NAME.get(res.get("lang"), "")
            self.voice_text = f"{'[' + lang + '] ' if lang else ''}「{res['text']}」 信心 {res.get('conf', 0) * 100:.0f}%"
        else:
            self.voice_text = f"辨識失敗：{res.get('reason', '')}"
        self.flow.on_voice(res)
        cmd = self.flow.last_cmd
        if not res.get("ok"):
            self.cmd_text, self.cmd_color = "未辨識到語音，請再說一次", "#ffb74d"
        elif self.flow.last_reject:
            short = "已取消，沒有改拿" if self.flow.voice_outcome.startswith("信心太低：只取消") else "請再說一次"
            self.cmd_text = f"信心太低（{res.get('conf', 0) * 100:.0f}%）：{cmd.describe() if cmd else ''}，{short}"
            self.cmd_color = "#ffb74d"
        elif cmd is not None and cmd.kind in ("none", "ambiguous"):
            self.cmd_text = "未有符合器械" + ("（同時聽到多種器械）" if cmd.kind == "ambiguous" else "")
            self.cmd_color = "#ef5350"
        elif cmd is not None:
            self.cmd_text, self.cmd_color = f"→ {cmd.describe()}", "#a5d6a7"

    # ---------------------------------------------------------------- 區域設定（同 v5）
    def _zones_locked(self):
        if self.flow.state != C.S.IDLE:
            return f"手臂正在「{C.STATE_ZH[self.flow.state]}」，請等回到待命再調整區域"
        if C.ZONE_LOCK_AFTER_PREP and self.flow.ledger.active:
            return "已說「準備手術」，區域已鎖定（術中不可更改；要重設請重新啟動程式）"
        return None

    def _set_zone_path(self, path):
        self.zone_path = path
        try:
            C.write_last_preset(path)
        except OSError as e:
            self.log(f"無法記錄上次使用的設定檔：{e}", "warn")

    def _apply_zones(self, zones, path, msg):
        C.ZONES.update(zones)
        rate = C.read_voice_rate(path)
        if rate is not None:
            self.speaker.set_rate(rate)
            msg += f"｜語速 {C.rate_label(rate)}"
        self._set_zone_path(path)
        self.zone_dirty = False
        self.log(msg, "ok")

    def _load_zones_at_start(self):
        os.makedirs(C.ZONES_DIR, exist_ok=True)
        path = C.read_last_preset() or (C.ZONES_FILE if os.path.exists(C.ZONES_FILE) else None)
        if path is None:
            self.zone_path = C.ZONES_FILE
            self.log(f"{os.path.basename(C.ZONES_DIR)} 資料夾還沒有設定檔，使用預設區域", "info")
            return
        try:
            self._apply_zones(C.load_zones_file(path, self.geo), path,
                              f"已載入區域設定：{os.path.splitext(os.path.basename(path))[0]}")
        except Exception as e:  # noqa: BLE001
            self.zone_path = C.ZONES_FILE
            self.log(f"區域設定檔「{os.path.basename(path)}」無法使用（{e}）→ 改用預設區域", "err")

    def zone_toggle(self):
        if not self.zone_edit:
            why = self._zones_locked()
            if why:
                self.log(why, "warn")
                return {"ok": False, "msg": why}
            self.zone_edit, self.mouse_down = True, False
            self.log("區域編輯：在畫面上拖曳邊／角調整大小、拖曳中間移動；編輯中腳踏（叫器械）停用", "step")
            return {"ok": True}
        probs = C.zone_problems(C.ZONES, self.geo)
        if probs:
            msg = "區域設定有問題，請修正後再完成：" + "；".join(probs)
            self.log(msg, "err")
            return {"ok": False, "msg": msg}
        self.zone_edit, self.zone_drag = False, None
        if self.zone_dirty:
            self.log("區域已套用；按「儲存」才會保留到下次啟動", "info")
        return {"ok": True}

    def zone_grab(self, u, v, tu, tv):
        """同 v5 的 _zone_grab，只是改用正規化座標；tu、tv＝網頁上 14 像素換算成的正規化距離"""
        best = None
        for name, (x0, y0, x1, y1) in C.ZONES.items():
            if not (x0 - tu <= u <= x1 + tu and y0 - tv <= v <= y1 + tv):
                continue
            sides = set()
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
            self.zone_drag = dict(name=best[1], sides=best[2], start=C.ZONES[best[1]], u0=u, v0=v)

    def zone_move(self, u, v):
        dr = self.zone_drag
        if not self.zone_edit or dr is None:
            return
        du, dv = u - dr["u0"], v - dr["v0"]
        x0, y0, x1, y1 = dr["start"]
        m = C.ZONE_MIN_SIZE
        if dr["sides"] == "move":
            nx0 = min(max(x0 + du, 0.0), 1.0 - (x1 - x0))
            ny0 = min(max(y0 + dv, 0.0), 1.0 - (y1 - y0))
            z = [nx0, ny0, nx0 + (x1 - x0), ny0 + (y1 - y0)]
        else:
            z = [x0, y0, x1, y1]
            if 0 in dr["sides"]:
                z[0] = min(max(x0 + du, 0.0), z[2] - m)
            if 2 in dr["sides"]:
                z[2] = max(min(x1 + du, 1.0), z[0] + m)
            if 1 in dr["sides"]:
                z[1] = min(max(y0 + dv, 0.0), z[3] - m)
            if 3 in dr["sides"]:
                z[3] = max(min(y1 + dv, 1.0), z[1] + m)
        C.ZONES[dr["name"]] = tuple(round(c, 4) for c in z)
        self.zone_dirty = True

    def zone_save(self, path=None):
        path = path or self.zone_path
        probs = C.zone_problems(C.ZONES, self.geo)
        if probs:
            msg = "區域設定有問題，沒有存檔：" + "；".join(probs)
            self.log(msg, "err")
            return {"ok": False, "msg": msg}
        try:
            C.save_zones_file(path, C.ZONES, self.speaker.rate_pct)
        except OSError as e:
            self.log(f"區域設定存檔失敗：{e}", "err")
            return {"ok": False, "msg": f"存檔失敗：{e}"}
        self._set_zone_path(path)
        self.zone_dirty = False
        name = os.path.splitext(os.path.basename(path))[0]
        self.log(f"設定已存檔：{name}（區域＋語速 {C.rate_label(self.speaker.rate_pct)}）", "ok")
        h, w = self.frame.shape[:2]
        out = [d for d in self.perc.insts if C.zone_of(d.center_px[0] / w, d.center_px[1] / h) == "區外"]
        if out:
            self.log("注意：" + "、".join(C.inst_label(d.name) for d in out) + " 不在任何區域內，清點時不會算到", "warn")
        return {"ok": True, "msg": f"已存檔：{name}"}

    def zone_save_as(self, text, overwrite=False):
        name = C.zone_preset_name(text)
        if not name:
            return {"ok": False, "msg": "名稱是空的，沒有存檔"}
        path = C.preset_path(name)
        if os.path.exists(path) and not overwrite:
            return {"ok": False, "confirm": f"「{name}」已經存在，要覆蓋嗎？"}
        if name != (text or "").strip():
            self.log(f"名稱含有不能當檔名的字元，改存成「{name}」", "info")
        return self.zone_save(path)

    def preset_select(self, name, force=False):
        why = self._zones_locked()
        if why:
            self.log(why, "warn")
            return {"ok": False, "msg": why}
        if self.zone_dirty and not force:
            return {"ok": False, "confirm": f"目前的調整還沒儲存，切換到「{name}」會放棄這些調整。要繼續嗎？"}
        path = C.preset_path(name)
        try:
            self._apply_zones(C.load_zones_file(path, self.geo), path, f"已切換區域設定：{name}")
            return {"ok": True}
        except Exception as e:  # noqa: BLE001
            self.log(f"區域設定檔「{name}」無法使用：{e}", "err")
            return {"ok": False, "msg": f"無法使用：{e}"}

    def zone_reset(self):
        why = self._zones_locked()
        if why:
            self.log(why, "warn")
            return {"ok": False, "msg": why}
        C.ZONES.update(C.DEFAULT_ZONES)
        self.zone_dirty = True
        self.log("區域已還原成預設（尚未存檔）", "info")
        return {"ok": True}

    # ---------------------------------------------------------------- 網頁上的設定
    def set_option(self, key, value):
        if key in ("mirror", "side_check", "flip_side", "inst_on", "auto_collect"):
            setattr(self, key, bool(value))
            return {"ok": True}
        try:
            v = float(value)
        except (TypeError, ValueError):
            return {"ok": False, "msg": "不是數字"}
        if key == "smooth":
            v = round(min(1.0, max(0.0, v)), 2)
            if abs(v - self.smooth) > 1e-9:
                self.log(f"掌心平滑：{self.smooth:.1f} → {v:.1f}", "info")
            self.smooth = v
        elif key == "inst_conf":
            v = min(C.INST_CONF_MAX, max(C.INST_CONF_MIN, v))
            if abs(v - self.inst_conf) > 1e-9:
                self.log(f"器械信心門檻：{self.inst_conf:.2f} → {v:.2f}", "info")
            self.inst_conf = v
        elif key == "imgsz":
            self.imgsz = int(v) if int(v) in (640, 960, 1280) else self.imgsz
        else:
            return {"ok": False, "msg": f"不認得的設定 {key}"}
        return {"ok": True}

    def set_rate(self, pct):
        pct = int(pct)
        if pct == self.speaker.rate_pct:
            return {"ok": True}
        self.speaker.set_rate(pct)
        self.zone_dirty = True
        self.log(f"播報語速改為 {C.rate_label(pct)}（按「儲存」才會記進目前的設定檔）", "info")
        self.voice_test()
        return {"ok": True}

    def voice_test(self):
        if self.flow.state != C.S.IDLE:
            msg = f"手臂正在「{C.STATE_ZH[self.flow.state]}」，請回到待命再做語音測試"
            self.log(msg, "warn")
            return {"ok": False, "msg": msg}
        self.speaker.clear()
        lang = self.flow.lang
        self.speaker.say(C.VOICE_TEST_TEXT[lang], lang)
        self.log(f"語音測試（{C.rate_label(self.speaker.rate_pct)}）：{C.VOICE_TEST_TEXT[lang]}", "say")
        return {"ok": True}

    def mouse_event(self, kind, u, v, down, tu, tv):
        """網頁畫面上的滑鼠：編輯區域時拉框；Mock 掌心模式時當掌心"""
        u, v = min(max(float(u), 0.0), 1.0), min(max(float(v), 0.0), 1.0)
        if self.zone_edit:
            if kind == "down":
                self.zone_grab(u, v, float(tu), float(tv))
            elif kind == "move" and down:
                self.zone_move(u, v)
            elif kind in ("up", "leave"):
                self.zone_drag = None
            return
        if kind == "leave":
            self.mouse, self.mouse_down = None, False
            return
        self.mouse = (u, v)
        self.mouse_down = bool(down)

    def rotate_mock(self, d):
        if self.mock_cam:
            self.mock_angle = C.wrap_deg(self.mock_angle + float(d))

    def list_weights(self):
        try:
            return sorted(f for f in os.listdir(HERE) if f.lower().endswith(WEIGHT_EXTS))
        except OSError:
            return []

    # ---------------------------------------------------------------- 畫面（同 v5 的 _render，最後改成壓縮 JPEG）
    def _publish(self, img):
        bgr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        sw = self.args.stream_width
        if sw and sw < bgr.shape[1]:
            bgr = cv2.resize(bgr, (sw, int(bgr.shape[0] * sw / bgr.shape[1])), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, self.args.jpeg_quality])
        if ok:
            with self.jpeg_cond:
                self.jpeg, self.jpeg_id = buf.tobytes(), self.jpeg_id + 1
                self.jpeg_cond.notify_all()

    def _render(self, perc):
        frame = self.frame.copy()
        h, w = frame.shape[:2]
        texts = []
        ov = frame.copy()
        for name, (x0, y0, x1, y1) in C.ZONES.items():
            cv2.rectangle(ov, (int(x0 * w), int(y0 * h)), (int(x1 * w) - 1, int(y1 * h) - 1), C.ZONE_COLORS[name], -1)
        frame = cv2.addWeighted(ov, C.ZONE_FILL_ALPHA, frame, 1.0 - C.ZONE_FILL_ALPHA, 0)
        hw = C.ZONE_LINE_W // 2
        for name, (x0, y0, x1, y1) in C.ZONES.items():
            cv2.rectangle(frame, (int(x0 * w) + hw, int(y0 * h) + hw), (int(x1 * w) - 1 - hw, int(y1 * h) - 1 - hw),
                          C.ZONE_COLORS[name], C.ZONE_LINE_W)
            texts.append((int(x0 * w) + C.ZONE_LINE_W + 8, int(y0 * h) + C.ZONE_LINE_W + 4, C.ZONE_LABELS.get(name, name),
                          C.bgr2rgb(C.ZONE_COLORS[name]), 22))
        if self.zone_edit:
            for name, (x0, y0, x1, y1) in C.ZONES.items():
                col = C.ZONE_COLORS[name]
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
            probs = C.zone_problems(C.ZONES, self.geo)
            texts.append((w // 2 - 260, 70, "區域編輯中：拖曳邊／角調整大小、拖曳中間移動", (255, 235, 59), 22))
            for k, p in enumerate(probs[:4]):
                texts.append((w // 2 - 260, 100 + 28 * k, "！" + p, (255, 82, 82), 22))
        for d in perc.insts:
            col = C.INST_COLORS.get(d.name, (255, 255, 255))
            x1, y1, x2, y2 = map(int, d.box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            for p, c in zip(d.kpts, d.kconf):
                if p[0] == 0 and p[1] == 0:
                    continue
                cv2.circle(frame, (int(p[0]), int(p[1])), 4, col if c > C.KPT_VIS_TH else (128, 128, 128),
                           -1 if c > C.KPT_VIS_TH else 1)
            cx, cy = d.center_px
            if d.angle is not None:
                L = 0.5 * max(x2 - x1, y2 - y1)
                dx, dy = C.math.cos(C.math.radians(d.angle)) * L, -C.math.sin(C.math.radians(d.angle)) * L
                cv2.line(frame, (int(cx - dx), int(cy - dy)), (int(cx + dx), int(cy + dy)), (0, 255, 255), 2)
            cv2.circle(frame, (int(cx), int(cy)), 5, (0, 0, 255), -1)
            texts.append((x1, max(0, y1 - 26), f"{C.INST_ZH.get(d.name, d.name)} {d.conf:.2f}", C.bgr2rgb(col), 18))
        for hd in perc.hands:
            col = C.hex_to_bgr(C.HAND_COLORS.get(hd.label, "#ffffff"))
            if hd.pts_px is not None:
                for a, b in C.HAND_EDGES:
                    cv2.line(frame, tuple(map(int, hd.pts_px[a])), tuple(map(int, hd.pts_px[b])), (200, 200, 200), 2)
            if hd.hull_px is not None:
                cv2.polylines(frame, [np.int32(hd.hull_px)], True, col, 1)
            c = (int(hd.center_px[0]), int(hd.center_px[1]))
            ring = (0, 230, 0) if hd.ready else ((0, 220, 255) if all(hd.checks.values()) else (150, 150, 150))
            cv2.circle(frame, c, 5, col, -1)
            cv2.ellipse(frame, c, (24, 24), -90, 0, int(360 * hd.progress), ring, 4)
            L = max(hd.palm_len * 0.9, 60)
            a = C.math.radians(hd.angle)
            cv2.arrowedLine(frame, c, (int(c[0] + L * C.math.cos(a)), int(c[1] - L * C.math.sin(a))), ring, 3, tipLength=0.25)
            g = {"fist": "握拳", "open": "張開"}.get(hd.gesture, "")
            texts.append((c[0] + 28, c[1] + 22, f"{hd.state_text} {g}", C.bgr2rgb(ring), 18))
        x, y, z, yaw = self.arm.pose()
        ee = np.array(self.geo.mm2px(x, y, w, h))
        base = np.array(self.geo.mm2px(C.ARM_HOME[0], C.ARM_HOME[1] - 40, w, h))
        cv2.line(frame, tuple(map(int, base)), tuple(map(int, ee)), (120, 120, 120), 10)
        cv2.circle(frame, tuple(map(int, base)), 14, (90, 90, 90), -1)
        if self.arm.holding:
            u = self.geo.mm_dir_to_px(x, y, yaw, w, h)
            n = np.array([-u[1], u[0]])
            half = C.INSTR_LEN_MM / 2 * (w / (C.CALIB_TABLE_MM[1][0] - C.CALIB_TABLE_MM[0][0]))
            poly = np.int32([ee + half * u + 6 * n, ee - half * u + 6 * n, ee - half * u - 6 * n, ee + half * u - 6 * n])
            cv2.fillPoly(frame, [poly], (180, 220, 255))
            cv2.arrowedLine(frame, tuple(map(int, ee)), tuple(map(int, ee + half * u)), (0, 140, 255), 2, tipLength=0.2)
            texts.append((int(ee[0]) + 18, int(ee[1]) - 40, f"夾著：{C.INST_ZH.get(self.arm.holding, self.arm.holding)}",
                          (255, 200, 120), 18))
        r = int(8 + max(0.0, z) / 15)
        cv2.circle(frame, tuple(map(int, ee)), r, (0, 165, 255) if self.arm.gripper_closed else (255, 255, 0), 3)
        d = self.geo.mm_dir_to_px(x, y, yaw, w, h)
        cv2.line(frame, tuple(map(int, ee)), tuple(map(int, ee + d * (r + 18))), (255, 255, 255), 2)
        texts.append((int(ee[0]) + r + 6, int(ee[1]) + 4, f"z {z:.0f}", (220, 220, 220), 18))
        if self.flow.plan is not None:
            tp = tuple(map(int, self.geo.mm2px(self.flow.plan[0], self.flow.plan[1], w, h)))
            cv2.drawMarker(frame, tp, (255, 0, 255), cv2.MARKER_CROSS, 30, 2)
        gv = self.flow.grip_vis if self.flow.state in (C.S.INSERT, C.S.CONFIRM, C.S.TB_WAIT) else None
        if gv is not None:
            okc = gv["overlap"] >= C.GRIP_OVERLAP_MIN
            cv2.polylines(frame, [np.int32(gv["poly"])], True, (0, 230, 0) if okc else (0, 0, 255), 2)
            for p, cvd in zip(gv["feats"], gv["covered"]):
                cv2.circle(frame, (int(p[0]), int(p[1])), 7, (0, 230, 0) if cvd else (0, 0, 255), 2)
        mocks = [nm for nm, on in (("滑鼠掌心", self.mock_cam), ("假器械", self.inst_worker.is_mock)) if on]
        if mocks:
            cv2.rectangle(frame, (0, h - 104), (w, h - 64), (0, 110, 230), -1)
            texts.append((14, h - 100, f"！模擬模式（{'、'.join(mocks)}）：畫面上的手／器械不是真的，僅供測試流程",
                          (255, 255, 255), 22))
        if self.cam_fail:
            texts.append((w // 2 - 330, h // 2 - 120, "攝影機無法使用", (255, 82, 82), 72))
            texts.append((w // 2 - 330, h // 2 - 20, "看不到手與器械，手臂不會遞交；只測流程請加 --mock-hand",
                          (255, 255, 255), 22))
        st = self.flow.status()
        cv2.rectangle(frame, (0, h - 64), (w, h), (25, 25, 25), -1)
        texts.append((14, h - 58, st["zh"], (255, 213, 79), 28))
        texts.append((self._detail_x, h - 50, st["detail"][:60], (230, 230, 230), 18))
        if st["big"]:
            texts.append((w // 2 - 60, 60, st["big"], (255, 82, 82), 72))
        if self.flow.state == C.S.ESTOP:
            red = frame.copy()
            red[:] = (0, 0, 120)
            frame = cv2.addWeighted(red, 0.35, frame, 0.65, 0)
            texts.append((w // 2 - 250, h // 2 - 50, "軟體急停中", (255, 255, 255), 72))
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        for tx, ty, t, rgb, size in texts:
            draw.text((tx, ty), t, font=self.fonts[size], fill=rgb, stroke_width=2, stroke_fill=(0, 0, 0))
        return img

    # ---------------------------------------------------------------- 給網頁的狀態（同 v5 的 _update_panel）
    def _device_text(self):
        m = self.inst_worker.model
        yolo = getattr(m, "device_desc", "YOLO：Mock") if m is not None else "YOLO：未載入"
        return f"{yolo}｜{self.voice.device_desc}"

    def _snapshot(self):
        st = self.flow.status()
        f, s = self.flow, self.flow.stats
        cur = f.cur_spec.zh if f.cur_spec else "—"
        pend = f.pending_spec.zh if f.pending_spec else "—"
        pedal = self.rec_phase if self.rec_phase != "待命" else ("按下" if self.pedal.down else "待命")
        if self.voice.mic_ok:
            lv = self.voice.level_dbfs
            mic_level, mic_text = round(min(1.0, max(0.0, (lv + 70.0) / 60.0)), 2), f"麥克風音量：{lv:5.1f} dBFS（說話時應明顯跳動）"
        else:
            mic_level, mic_text = 0.0, "麥克風音量：未開啟"
        x, y, z, yaw = self.arm.pose()
        locked = C.ZONE_LOCK_AFTER_PREP and f.ledger.active
        src = ("Mock 掌心（滑鼠）" if self.mock_cam else
               f"攝影機 {C.CAMERA_INDEX}（無法使用）" if self.cam_fail else f"攝影機 {C.CAMERA_INDEX}")
        ev = self.evpedal
        pedal_src = (ev.status_msg if ev else "腳踏：網頁按鈕（--pedal web）")
        preset = os.path.splitext(os.path.basename(self.zone_path))[0] if os.path.exists(self.zone_path) else "（預設，未存檔）"
        return dict(
            state=st["state"], state_zh=st["zh"], detail=st["detail"], progress=round(float(st["progress"]), 2),
            estop=f.state == C.S.ESTOP,
            info=(f"目前器械：{cur}｜排隊：{pend}｜最後播報：{f.last_say}\n"
                  f"交付 {s['handed']}、取消 {s['canceled']}、放中立區 {s['neutral']}、強制鬆手 {s['forced']}、"
                  f"收回 {s['returned']}、自動收 {s['collected']}\n{f.ledger.summary()}"),
            pedal=f"腳踏：{pedal}", pedal_color=PEDAL_COLORS.get(pedal, "#333333"),
            pedal_src=pedal_src, pedal_ok=(ev is None or ev.status == "ok"),
            voice_status=self.voice.status_msg,
            voice_status_color="#ef5350" if self.voice.status == "fail" else ("#66bb6a" if self.voice.ready() else "#ffb74d"),
            mic_level=mic_level, mic_text=mic_text, voice_text=self.voice_text,
            cmd_text=self.cmd_text, cmd_color=self.cmd_color,
            arm=(f"位置 ({x:.0f}, {y:.0f}, {z:.0f}) mm｜yaw {yaw:+.0f}°｜夾爪 {'閉合' if self.arm.gripper_closed else '張開'}"
                 f"｜夾著 {self.arm.holding or '—'}{'｜暫停中' if self.arm.paused else ''}｜佇列 {len(self.arm.queue)}"),
            zone_flags=(f"{'（未儲存）' if self.zone_dirty else ''}{'｜編輯中' if self.zone_edit else ''}"
                        f"{'｜術中鎖定' if locked else ''}"),
            zone_edit=self.zone_edit, preset=preset, presets=C.list_zone_presets(),
            rate=self.speaker.rate_pct, rate_label=C.rate_label(self.speaker.rate_pct),
            weights=self.list_weights(), weight=self.weight_name,
            settings=dict(mirror=self.mirror, side_check=self.side_check, flip_side=self.flip_side,
                          inst_on=self.inst_on, auto_collect=self.auto_collect, smooth=self.smooth,
                          inst_conf=round(self.inst_conf, 2), imgsz=self.imgsz),
            mock_cam=self.mock_cam,
            status_bar=(f"影像：{src}｜手 {len(self.perc.hands)} 隻（遞交區）／{len(self.perc.hands_all)} 隻（全部）｜"
                        f"器械 {len(self.perc.insts)} 個｜{self.weight_status}｜{self._device_text()}｜"
                        f"語言：{C.LANG_NAME[f.lang]}｜語音播報：{self.speaker.engine}"))

    def state_json(self, since):
        with self.snap_lock:
            snap = dict(self.snap)
        with self._log_lock:
            logs = [list(x) for x in self.log_buf if x[0] > since][-300:]
        snap["logs"] = logs
        return snap

    # ---------------------------------------------------------------- 結束
    def quit(self):
        """「結束程式」：先軟體急停，再停伺服器"""
        try:
            self.flow.estop()
        except Exception:  # noqa: BLE001
            pass
        self.log("網頁按下「結束程式」：軟體急停後關閉", "warn")
        if self.server is not None:
            self.server.should_exit = True
        return {"ok": True}

    def close(self):
        try:
            self.flow.estop()                  # 不論怎麼結束（Ctrl+C、網頁按鈕）都先讓手臂停下
        except Exception:  # noqa: BLE001
            pass
        self.running = False
        with self.jpeg_cond:
            self.jpeg_cond.notify_all()
        if self.evpedal:
            self.evpedal.stop()
        self.cap.stop()
        self.inst_worker.stop()
        self.voice.stop()
        self.speaker.stop()
        self.sound.stop()
        self.cap.join(timeout=2.0)
        self.inst_worker.join(timeout=3.0)
        print("已停止執行緒、釋放攝影機")


# =============================================================================
# 3. 網頁伺服器（FastAPI）
# =============================================================================
def build_api(app):
    from fastapi import Body, FastAPI
    from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

    api = FastAPI(title="手術器械遞交流程（網頁版）")

    @api.get("/", response_class=HTMLResponse)
    def index():
        return PAGE_HTML

    @api.get("/api/config")
    def config():
        return dict(inst_conf_help=C.INST_CONF_HELP, smooth_help=C.SMOOTH_HELP,
                    inst_conf_min=C.INST_CONF_MIN, inst_conf_max=C.INST_CONF_MAX,
                    rate_options=[[C.rate_label(p), p] for _, p in C.VOICE_RATE_OPTIONS],
                    web_pedal=app.args.pedal in ("web", "both"), grab_px=C.ZONE_GRAB_PX,
                    frame=[C.FRAME_W, C.FRAME_H])

    @api.get("/api/state")
    def state(since: int = 0):
        return JSONResponse(app.state_json(since))

    @api.get("/video.mjpg")
    def video():
        def gen():
            last = -1
            # 伺服器要關閉（網頁「結束程式」或 Ctrl+C）→ 結束串流；否則 uvicorn 會一直等這條連線，程式關不掉
            while app.running and not (app.server is not None and app.server.should_exit):
                app.viewer_t = time.time()
                with app.jpeg_cond:
                    app.jpeg_cond.wait_for(lambda: app.jpeg_id != last or not app.running, timeout=1.0)
                    jid, data = app.jpeg_id, app.jpeg
                if data is None or jid == last:
                    continue
                last = jid
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(data)).encode()
                       + b"\r\n\r\n" + data + b"\r\n")
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    @api.post("/api/cmd")
    def cmd(body: dict = Body(...)):
        a = body.get("action")
        if a == "estop":
            return app.call(app.flow.estop) or {"ok": True}
        if a == "reset_estop":
            return app.call(app.flow.reset_estop) or {"ok": True}
        if a == "set":
            return app.call(app.set_option, body.get("key"), body.get("value"))
        if a == "rate":
            return app.call(app.set_rate, body.get("pct", 0))
        if a == "voice_test":
            return app.call(app.voice_test)
        if a == "zone_toggle":
            return app.call(app.zone_toggle)
        if a == "zone_save":
            return app.call(app.zone_save)
        if a == "zone_save_as":
            return app.call(app.zone_save_as, body.get("name", ""), bool(body.get("overwrite")))
        if a == "preset":
            return app.call(app.preset_select, body.get("name", ""), bool(body.get("force")))
        if a == "zone_reset":
            return app.call(app.zone_reset)
        if a == "weight":
            name = os.path.basename(body.get("name", ""))
            path = os.path.join(HERE, name)
            if not (name.lower().endswith(WEIGHT_EXTS) and os.path.exists(path)):
                return {"ok": False, "msg": "找不到這個權重檔"}
            return app.call(app.load_weight, path)
        if a == "rotate":
            app.post(app.rotate_mock, body.get("d", 0))
            return {"ok": True}
        if a == "quit":
            return app.call(app.quit)
        return {"ok": False, "msg": f"不認得的指令 {a}"}

    @api.post("/api/mouse")
    def mouse(body: dict = Body(...)):
        app.post(app.mouse_event, body.get("kind", "move"), body.get("u", 0), body.get("v", 0),
                 body.get("down", False), body.get("tu", 0.01), body.get("tv", 0.02))
        return {"ok": True}

    @api.post("/api/pedal")
    def pedal(body: dict = Body(...)):
        if app.args.pedal not in ("web", "both"):
            return {"ok": False, "msg": "網頁腳踏沒有開啟（啟動時加 --pedal web 或 --pedal both）"}
        app.post(app._pedal_press if body.get("down") else app._pedal_release, time.time())
        return {"ok": True}

    return api


# =============================================================================
# 4. 網頁（單一 HTML，不需要另外的檔案；介面配色同 v5 的暗色主題）
# =============================================================================
PAGE_HTML = r"""<!DOCTYPE html>
<html lang="zh-Hant"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>手術器械遞交流程（網頁版）</title>
<style>
:root{--bg:#1e1e1e;--panel:#252526;--fg:#d4d4d4;--dim:#808080;--accent:#4fc3f7;--btn:#3c3c3c}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--fg);
  font-family:"Microsoft JhengHei","Noto Sans CJK TC","PingFang TC",sans-serif;font-size:14px}
#app{display:grid;grid-template-columns:minmax(0,1fr) 440px;grid-template-rows:minmax(0,1fr) auto;height:100vh;gap:10px;padding:8px}
#left{display:flex;flex-direction:column;min-width:0;min-height:0}
#videobox{flex:1;min-height:0;background:#000;display:flex;align-items:center;justify-content:center;position:relative}
#video{max-width:100%;max-height:100%;display:block;touch-action:none;user-select:none;-webkit-user-drag:none}
#novideo{position:absolute;color:var(--dim)}
.row{display:flex;flex-wrap:wrap;align-items:center;gap:8px;padding:6px 0}
label{display:inline-flex;align-items:center;gap:4px;cursor:pointer}
input[type=number],select{background:var(--btn);color:var(--fg);border:1px solid #555;border-radius:3px;padding:3px 5px;font-size:13px}
input[type=number]{width:64px}
button{background:var(--btn);color:var(--fg);border:0;border-radius:3px;padding:5px 12px;cursor:pointer;font-size:13px}
button:hover{background:#505050}
button.red{background:#b71c1c;color:#fff;font-weight:bold}
button.red:hover{background:#d32f2f}
button.brown{background:#5d4037;color:#fff}
button.on{background:#0277bd;color:#fff}
.info{color:var(--accent);cursor:help}
#right{overflow-y:auto;min-height:0}
.card{background:var(--panel);border:1px solid #3a3a3a;border-radius:4px;padding:8px 10px;margin-bottom:8px}
.card h3{margin:0 0 6px;font-size:14px}
.bar{height:10px;background:#2a323d;border-radius:2px;overflow:hidden;margin:4px 0}
.bar>div{height:100%;background:#ffd54f;width:0;transition:width .1s}
#state{font-size:20px;font-weight:bold;color:#ffd54f}
#detail{min-height:2.6em;white-space:pre-wrap}
.dim{color:var(--dim);font-size:12px;white-space:pre-wrap}
#pedal{display:inline-block;min-width:150px;text-align:center;padding:5px 8px;font-weight:bold;color:#fff;border-radius:3px;background:#333}
#talk{width:100%;padding:14px;font-size:18px;font-weight:bold;margin-top:6px;background:#37474f;color:#fff;touch-action:none}
#talk.rec{background:#c62828}
#vtext{font-size:15px;font-weight:bold;color:#e0e0e0;min-height:1.4em}
#cmd{font-size:17px;font-weight:bold;color:#a5d6a7;min-height:1.4em}
#log{background:#1b2128;height:260px;overflow-y:auto;font-size:12px;padding:6px;white-space:pre-wrap;word-break:break-all}
#log .step{color:#4fc3f7}#log .warn{color:#ffb74d}#log .err{color:#ef5350}#log .ok{color:#66bb6a}
#log .say{color:#ce93d8}#log .voice{color:#4dd0e1}#log .state{color:#fff59d}#log .info{color:#b0bec5}
#statusbar{grid-column:1/3;background:#007acc;color:#fff;padding:4px 8px;font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#conn{color:#ef5350;font-weight:bold}
#estopbig{position:absolute;top:8px;right:8px;font-size:15px;padding:8px 14px}
@media (max-width:1000px){#app{grid-template-columns:1fr;grid-template-rows:auto auto auto;height:auto}#videobox{height:56vw}#statusbar{grid-column:1}}
</style></head>
<body><div id="app">
<div id="left">
  <div id="videobox">
    <img id="video" src="/video.mjpg" alt="" draggable="false">
    <div id="novideo">等待影像…</div>
    <button class="red" id="estopbig" onclick="cmd({action:'estop'})">軟體急停 (ESC)</button>
  </div>
  <div class="row">
    <label><input type="checkbox" data-opt="mirror">鏡像</label>
    <label><input type="checkbox" data-opt="side_check">檢查掌心朝向</label>
    <label><input type="checkbox" data-opt="flip_side">掌心/手背反轉</label>
    <span>平滑</span><input type="number" data-opt="smooth" min="0" max="1" step="0.1"><span class="info" id="smoothInfo">ⓘ</span>
    <label><input type="checkbox" data-opt="inst_on">器械辨識</label>
    <span>器械信心</span><input type="number" data-opt="inst_conf" step="0.05"><span class="info" id="confInfo">ⓘ</span>
    <span>imgsz</span><select data-opt="imgsz"><option>640</option><option>960</option><option>1280</option></select>
    <span>權重</span><select id="weight"></select><button onclick="loadWeight()">載入</button>
    <button onclick="toggleFull()">全螢幕</button>
    <button class="brown" onclick="quitApp()">結束程式</button>
  </div>
  <div class="row">
    <span>區域設定：</span><select id="preset"></select>
    <button id="zoneBtn" onclick="cmd({action:'zone_toggle'})">編輯區域</button>
    <button onclick="cmd({action:'zone_save'})">儲存</button>
    <button onclick="saveAs()">另存新設定…</button>
    <button onclick="cmd({action:'zone_reset'})">還原預設</button>
    <span class="dim" id="zoneFlags"></span>
  </div>
</div>
<div id="right">
  <div class="card"><h3 style="color:#ffd54f">流程狀態</h3>
    <div id="state">—</div><div id="detail"></div>
    <div class="bar"><div id="progress"></div></div>
    <div class="dim" id="info"></div>
  </div>
  <div class="card"><h3 style="color:#29b6f6">腳踏 / 語音</h3>
    <span id="pedal">腳踏：待命</span>
    <div class="dim" id="pedalSrc" style="margin-top:4px"></div>
    <button id="talk" style="display:none">按住說話（或按住空白鍵）</button>
    <div class="row"><span>播報語速</span><select id="rate"></select><button onclick="cmd({action:'voice_test'})">語音測試</button></div>
    <div class="dim" id="vstatus"></div>
    <div class="dim" id="mictext"></div>
    <div class="bar"><div id="mic"></div></div>
    <div id="vtext">尚無語音</div><div id="cmd"></div>
  </div>
  <div class="card"><h3 style="color:#ef9a9a">手臂（模擬）</h3>
    <div class="dim" id="arm"></div>
    <div class="row"><button class="red" onclick="cmd({action:'estop'})">軟體急停 (ESC)</button>
      <button onclick="cmd({action:'reset_estop'})">解除急停</button>
      <label><input type="checkbox" data-opt="auto_collect">自動收中立區</label></div>
  </div>
  <div class="card"><h3 style="color:#ebcb8b">紀錄</h3><div id="log"></div></div>
  <div class="dim">腳踏＝插在 Jetson 上的鍵盤：按住 0.6 秒說話、快速按兩下強制鬆手；ESC＝急停<br>
    Mock 掌心（--mock）：畫面上滑鼠＝掌心、按住左鍵＝握住、Q/E 旋轉<br>
    網頁上的急停只是輔助，網路斷線時無效；以 Jetson 鍵盤 ESC 與實體急停按鈕為準</div>
</div>
<div id="statusbar"><span id="conn"></span><span id="status">連線中…</span></div>
</div>
<script>
let CFG = {}, lastSeq = 0, S = {}, editing = {}, failCount = 0;
const $ = id => document.getElementById(id);
async function api(path, body){
  const r = await fetch(path, body === undefined ? {} : {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  return r.json();
}
async function cmd(body){
  try{
    let r = await api('/api/cmd', body);
    if (r.confirm){ if (confirm(r.confirm)){ body.force = true; body.overwrite = true; r = await api('/api/cmd', body); } else { refreshNow(); return r; } }
    if (r.ok === false && r.msg) alert(r.msg);
    refreshNow();
    return r;
  }catch(e){ alert('無法連線到 Jetson：' + e); }
}
function setText(id, t){ const el = $(id); if (el && el.textContent !== t) el.textContent = t; }
function fillSelect(sel, items, cur){
  const key = JSON.stringify(items);
  if (sel.dataset.key !== key){ sel.innerHTML = ''; items.forEach(([label, val]) => { const o = document.createElement('option'); o.textContent = label; o.value = val; sel.appendChild(o); }); sel.dataset.key = key; }
  if (document.activeElement !== sel && cur !== undefined) sel.value = cur;
}
function render(s){
  S = s;
  setText('state', s.state_zh || '—'); setText('detail', s.detail || '');
  $('progress').style.width = ((s.progress || 0) * 100) + '%';
  setText('info', s.info || '');
  setText('pedal', s.pedal || ''); $('pedal').style.background = s.pedal_color || '#333';
  setText('pedalSrc', s.pedal_src || ''); $('pedalSrc').style.color = s.pedal_ok ? '' : '#ef5350';
  setText('vstatus', s.voice_status || ''); $('vstatus').style.color = s.voice_status_color || '';
  setText('mictext', s.mic_text || ''); $('mic').style.width = ((s.mic_level || 0) * 100) + '%';
  setText('vtext', s.voice_text || ''); setText('cmd', s.cmd_text || ''); $('cmd').style.color = s.cmd_color || '';
  setText('arm', s.arm || ''); setText('zoneFlags', s.zone_flags || '');
  setText('status', s.status_bar || '');
  $('zoneBtn').textContent = s.zone_edit ? '完成編輯' : '編輯區域';
  $('zoneBtn').classList.toggle('on', !!s.zone_edit);
  const presets = (s.presets || []).map(p => [p, p]);
  if (s.preset && !s.presets.includes(s.preset)) presets.unshift([s.preset, s.preset]);
  fillSelect($('preset'), presets, s.preset);
  fillSelect($('weight'), (s.weights || []).map(w => [w, w]), s.weight);
  fillSelect($('rate'), CFG.rate_options || [], String(s.rate));
  const st = s.settings || {};
  document.querySelectorAll('[data-opt]').forEach(el => {
    const k = el.dataset.opt; if (!(k in st) || document.activeElement === el || editing[k]) return;
    if (el.type === 'checkbox') el.checked = !!st[k];
    else if (k === 'smooth') el.value = Number(st[k]).toFixed(1);
    else if (k === 'inst_conf') el.value = Number(st[k]).toFixed(2);
    else el.value = String(st[k]);
  });
  const log = $('log'); let added = false;
  (s.logs || []).forEach(([seq, ts, msg, tag]) => {
    if (seq <= lastSeq) return; lastSeq = seq;
    const d = document.createElement('div'); d.className = tag; d.textContent = '[' + ts + '] ' + msg; log.appendChild(d); added = true;
  });
  while (log.childElementCount > 600) log.removeChild(log.firstChild);
  if (added) log.scrollTop = log.scrollHeight;
}
async function poll(){
  try{ const s = await api('/api/state?since=' + lastSeq); render(s); failCount = 0; setText('conn', ''); }
  catch(e){ failCount++; if (failCount > 2) setText('conn', '【與 Jetson 連線中斷】 '); }
  setTimeout(poll, 150);
}
let refreshTimer = null;
function refreshNow(){ clearTimeout(refreshTimer); refreshTimer = setTimeout(async () => { try{ render(await api('/api/state?since=' + lastSeq)); }catch(e){} }, 50); }
document.querySelectorAll('[data-opt]').forEach(el => {
  const k = el.dataset.opt;
  const send = () => { editing[k] = false; const v = el.type === 'checkbox' ? el.checked : el.value; cmd({action:'set', key:k, value:v}); };
  el.addEventListener('change', send);
  if (el.type === 'number'){ el.addEventListener('input', () => editing[k] = true); el.addEventListener('keydown', e => { if (e.key === 'Enter'){ el.blur(); } }); }
});
$('rate').addEventListener('change', e => cmd({action:'rate', pct: Number(e.target.value)}));
$('preset').addEventListener('change', e => cmd({action:'preset', name: e.target.value}));
function loadWeight(){ const n = $('weight').value; if (n) cmd({action:'weight', name:n}); }
function saveAs(){ const n = prompt('設定檔名稱（例如：王醫師、3號手術室、王醫師_左手）：'); if (n) cmd({action:'zone_save_as', name:n}); }
function quitApp(){ if (confirm('確定要結束程式？（會先軟體急停，關閉後要回 Jetson 重新啟動）')) cmd({action:'quit'}); }
function toggleFull(){ if (!document.fullscreenElement) document.documentElement.requestFullscreen().catch(()=>{}); else document.exitFullscreen(); }
// ---- 影像上的滑鼠：編輯區域時拉框、Mock 掌心模式時當掌心 ----
const vid = $('video'); let mdown = false, lastMove = 0;
vid.addEventListener('load', () => $('novideo').style.display = 'none');
function norm(e){ const r = vid.getBoundingClientRect(); return {u:(e.clientX - r.left) / r.width, v:(e.clientY - r.top) / r.height, w:r.width, h:r.height}; }
function sendMouse(kind, e, force){
  const now = performance.now(); if (kind === 'move' && !force && now - lastMove < 33) return; lastMove = now;
  const p = norm(e); const g = CFG.grab_px || 14;
  fetch('/api/mouse', {method:'POST', headers:{'Content-Type':'application/json'},
    body: JSON.stringify({kind, u:p.u, v:p.v, down:mdown, tu: g / p.w, tv: g / p.h})}).catch(()=>{});
}
vid.addEventListener('pointerdown', e => { if (e.button !== 0) return; mdown = true; vid.setPointerCapture(e.pointerId); sendMouse('down', e, true); e.preventDefault(); });
vid.addEventListener('pointermove', e => sendMouse('move', e));
vid.addEventListener('pointerup', e => { mdown = false; sendMouse('up', e, true); });
vid.addEventListener('pointercancel', e => { mdown = false; sendMouse('up', e, true); });
vid.addEventListener('pointerleave', e => { if (!mdown) sendMouse('leave', e, true); });
// ---- 網頁腳踏（只有 --pedal web / both 才會顯示）----
let pedalDown = false;
function pedal(down){ if (down === pedalDown) return; pedalDown = down; $('talk').classList.toggle('rec', down);
  $('talk').textContent = down ? '收音中…放開結束' : '按住說話（或按住空白鍵）';
  fetch('/api/pedal', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({down})}).catch(()=>{}); }
const talk = $('talk');
talk.addEventListener('pointerdown', e => { talk.setPointerCapture(e.pointerId); pedal(true); e.preventDefault(); });
['pointerup','pointercancel'].forEach(ev => talk.addEventListener(ev, () => pedal(false)));
function typing(){ const a = document.activeElement; return a && (a.tagName === 'INPUT' && a.type !== 'checkbox' || a.tagName === 'TEXTAREA'); }
document.addEventListener('keydown', e => {
  if (e.key === 'Escape'){ cmd({action:'estop'}); return; }
  if (typing()) return;
  if (e.code === 'Space' && CFG.web_pedal){ e.preventDefault(); if (!e.repeat) pedal(true); }
  else if (S.mock_cam && (e.key === 'q' || e.key === 'Q')) cmd({action:'rotate', d:5});
  else if (S.mock_cam && (e.key === 'e' || e.key === 'E')) cmd({action:'rotate', d:-5});
});
document.addEventListener('keyup', e => { if (e.code === 'Space' && CFG.web_pedal && !typing()){ e.preventDefault(); pedal(false); } });
window.addEventListener('blur', () => { if (pedalDown) pedal(false); });
(async () => {
  try{ CFG = await api('/api/config'); }catch(e){}
  $('confInfo').title = CFG.inst_conf_help || ''; $('smoothInfo').title = CFG.smooth_help || '';
  const conf = document.querySelector('[data-opt=inst_conf]'); conf.min = CFG.inst_conf_min; conf.max = CFG.inst_conf_max;
  if (CFG.web_pedal) $('talk').style.display = 'block';
  poll();
})();
</script></body></html>
"""


# =============================================================================
# 5. 進入點
# =============================================================================
def parse_args(argv):
    ap = argparse.ArgumentParser(description="手術器械遞交流程（網頁版）")
    ap.add_argument("--host", default="0.0.0.0", help="網頁伺服器位址（預設 0.0.0.0：同網路的裝置都能連）")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--pedal", choices=("evdev", "web", "both"), default="evdev",
                    help="evdev：讀 Jetson 上的鍵盤（預設）；web：網頁按鈕（開發測試用）；both：兩種都可以")
    ap.add_argument("--pedal-device", default=None, help="腳踏裝置路徑，例如 /dev/input/event3（不填自動找）")
    ap.add_argument("--pedal-key", default="KEY_SPACE", help="腳踏按鍵名稱（預設 KEY_SPACE；USB 腳踏常見 KEY_B）")
    ap.add_argument("--grab", action="store_true", help="獨佔腳踏鍵盤（按鍵不會跑到終端機或其他程式）")
    ap.add_argument("--weight", default=None, help="器械權重檔（預設 best_s.pt；同名 .engine 存在會優先用）")
    ap.add_argument("--stream-fps", type=int, default=15, help="網頁畫面每秒幾張（預設 15；降低可省 Jetson 運算與網路）")
    ap.add_argument("--stream-width", type=int, default=0, help="網頁畫面寬度（0＝原尺寸 1280；例如 960 可省網路）")
    ap.add_argument("--jpeg-quality", type=int, default=80)
    ap.add_argument("--list-input", action="store_true", help="列出輸入裝置後結束")
    ap.add_argument("--selftest", action="store_true", help="跑 v5 的自我測試")
    ap.add_argument("--mic-test", action="store_true", help="跑 v5 的麥克風測試")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--mock-hand", action="store_true")
    ap.add_argument("--mock-inst", action="store_true")
    return ap.parse_args(argv)


def main():
    args = parse_args(sys.argv[1:])
    C.MOCK_HAND, C.MOCK_INST = C.parse_mock_flags(sys.argv)
    if args.list_input:
        sys.exit(0 if list_input_devices() else 1)
    if args.mic_test:
        sys.exit(0 if C.run_mic_test() else 1)
    if args.selftest:
        sys.exit(0 if C.run_selftest() else 1)
    try:
        import uvicorn
        import fastapi  # noqa: F401
    except Exception as e:  # noqa: BLE001
        print(f"[錯誤] 缺少網頁套件（{e}）→ 執行：{C.pip_hint('fastapi uvicorn')}")
        sys.exit(1)
    app = WebApp(args)
    api = build_api(app)
    server = uvicorn.Server(uvicorn.Config(api, host=args.host, port=args.port, log_level="warning",
                                           timeout_graceful_shutdown=3))   # 最多等 3 秒就強制關閉連線
    app.server = server
    shown = "localhost" if args.host in ("0.0.0.0", "::") else args.host
    app.log(f"網頁介面：http://{shown}:{args.port}（其他裝置請用 Jetson 的 IP，例如 http://<IP>:{args.port}；"
            f"查 IP：hostname -I）", "ok")
    try:
        server.run()
    except KeyboardInterrupt:              # Ctrl+C：底下 finally 會先軟體急停再關閉，不用印一大串錯誤訊息
        pass
    finally:
        app.close()


if __name__ == "__main__":
    main()