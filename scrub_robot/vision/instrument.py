"""YOLO 器械辨識。"""
import math
import time

import numpy as np

from scrub_robot.config import *
from scrub_robot.gpu import *

try:
    from ultralytics import YOLO
    ULTRA_OK, ULTRA_ERR = True, ""
except Exception as _e:  # noqa: BLE001
    YOLO = None
    ULTRA_OK, ULTRA_ERR = False, str(_e)

def analyze_instrument(det, w, h):
    """器械中心（可見關鍵點平均）與方向（PCA 主軸，或中心→尖端）"""
    kpts, kconf = det["kpts"], det["kconf"]
    vis = kconf > KPT_VIS_TH
    good = kpts[vis] if len(kpts) else np.zeros((0, 2))
    det["n_vis"] = int(vis.sum()) if len(kpts) else 0
    dir_img = None
    if len(good) >= 2:
        c_img = good.mean(axis=0)
        _, _, vt = np.linalg.svd(good - c_img)
        dir_img = vt[0]
    else:
        x1, y1, x2, y2 = det["box"]
        c_img = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0])
    det["has_head"] = False
    tip = INST_TIP_KPT.get(det["name"])
    if tip is not None and tip < len(kpts) and kconf[tip] > KPT_VIS_TH:
        v = kpts[tip] - c_img
        n = float(np.linalg.norm(v))
        if n > 1.0:
            dir_img, det["has_head"] = v / n, True
    det["center_img"] = c_img
    det["dir_img"] = dir_img
    det["angle"] = None if dir_img is None else math.degrees(math.atan2(-dir_img[1], dir_img[0]))
    return det


class RealModel:
    """YOLO 權重；裝置自動選擇：PyTorch 看得到 GPU → cuda:0，推論失敗就永久改回 CPU"""

    def __init__(self, path, log=print):
        self.model = YOLO(path)
        self.names = self.model.names
        self.task = getattr(self.model, "task", "?")
        self.log = log
        ok, info = torch_cuda_info()
        use_gpu = COMPUTE_DEVICE != "cpu" and ok
        self.device = 0 if use_gpu else "cpu"
        self.device_desc = f"YOLO：GPU（{info}）" if use_gpu else "YOLO：CPU"
        if COMPUTE_DEVICE != "cpu" and not ok:
            self.log(f"YOLO 使用 CPU：{info}", "info")

    def run(self, frame, conf, imgsz):
        try:
            res = self.model.predict(frame, imgsz=imgsz, conf=conf, verbose=False, device=self.device)[0]
        except Exception as e:  # noqa: BLE001
            if self.device == "cpu":
                raise
            self.log(f"YOLO 用 GPU 推論失敗，自動改用 CPU：{e}", "warn")
            self.device, self.device_desc = "cpu", "YOLO：CPU（GPU 失敗後改用）"
            res = self.model.predict(frame, imgsz=imgsz, conf=conf, verbose=False, device="cpu")[0]
        dets = []
        n = 0 if res.boxes is None else len(res.boxes)
        if n:
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            if res.keypoints is not None:
                kxy = res.keypoints.xy.cpu().numpy()
                kc = res.keypoints.conf
                kc = kc.cpu().numpy() if kc is not None else np.ones(kxy.shape[:2])
            else:
                kxy, kc = np.zeros((n, 0, 2)), np.zeros((n, 0))
            for i in range(n):
                dets.append({"name": self.names[int(clss[i])], "conf": float(confs[i]),
                             "box": boxes[i].tolist(), "kpts": kxy[i], "kconf": kc[i]})
        return dets, dict(res.speed)


class MockModel:
    """沒有 ultralytics 或權重時：在「盤」裡產生一把慢慢旋轉的假剪刀（只用來確認流程）"""
    task = "pose(mock)"
    names = {0: "scissors"}

    def run(self, frame, conf, imgsz):
        time.sleep(0.05)
        h, w = frame.shape[:2]
        cx, cy = w * 0.12, h * 0.45
        ang = (time.time() * 0.3) % math.pi
        d = np.array([math.cos(ang), math.sin(ang)])
        pts = np.array([[cx, cy] + d * (i - 4.5) * 14 for i in range(10)])
        det = {"name": "scissors", "conf": 0.95, "box": [cx - 75, cy - 75, cx + 75, cy + 75],
               "kpts": pts, "kconf": np.ones(10) * 0.9}
        return [det], {"preprocess": 0.0, "inference": 50.0, "postprocess": 0.0}
