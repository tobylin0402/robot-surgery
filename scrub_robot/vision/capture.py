"""攝影機、手部偵測與器械辨識執行緒。"""
import os
import sys
import threading
import time
import urllib.request

import cv2
import numpy as np

from scrub_robot.config import *
from scrub_robot.vision.instrument import *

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