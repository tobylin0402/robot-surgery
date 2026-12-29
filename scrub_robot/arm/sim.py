"""模擬手臂。"""
import math
from collections import deque

import numpy as np

from scrub_robot.config import *
from scrub_robot.common import *
from scrub_robot.arm.base import *

class SimArm(ArmBase):
    """模擬手臂：直線插補 + 梯形速度；腕部 yaw 同步轉動；pause 立即凍結（實體手臂會減速停止）"""

    def __init__(self, home=ARM_HOME):
        self.x, self.y, self.z, self.yaw = home
        self.queue = deque()
        self.cur = None
        self.paused = False
        self.gripper_closed = False
        self.holding = None
        self.sim_load = 0.0
        self._last_yaw = self.yaw

    def move_to(self, x, y, z, yaw=None, speed=V_FAST):
        self.queue.append({"kind": "move", "target": (float(x), float(y), float(z), yaw), "speed": float(speed)})

    def set_gripper(self, close, obj=None):
        self.queue.append({"kind": "grip", "close": bool(close), "obj": obj, "dur": GRIPPER_TIME})

    def wait(self, sec):
        self.queue.append({"kind": "wait", "dur": float(sec)})

    def stop(self):
        self.queue.clear()
        self.cur = None
        self.paused = False

    def pause(self):
        self.paused = True

    def resume(self):
        self.paused = False

    def is_idle(self):
        return self.cur is None and not self.queue

    def pose(self):
        return self.x, self.y, self.z, self.yaw

    def gripper_load(self):
        return self.sim_load if self.holding else 0.0

    def _begin(self, item):
        if item["kind"] == "move":
            x, y, z, yaw = item["target"]
            if yaw is None:
                yaw = self.yaw
            p0 = np.array([self.x, self.y, self.z])
            p1 = np.array([x, y, z])
            L = float(np.linalg.norm(p1 - p0))
            dyaw = wrap_deg(yaw - self.yaw)
            t_lin = trapezoid_time(L, item["speed"], A_MAX)
            t_yaw = abs(dyaw) / YAW_SPEED_DPS
            item.update(p0=p0, p1=p1, L=L, yaw0=self.yaw, dyaw=dyaw, t_lin=t_lin, T=max(t_lin, t_yaw, 1e-3))
        item["elapsed"] = 0.0
        return item

    def update(self, dt):
        if self.paused:
            return
        budget = dt
        while budget > 1e-9:
            if self.cur is None:
                if not self.queue:
                    return
                self.cur = self._begin(self.queue.popleft())
            it = self.cur
            T = it["T"] if it["kind"] == "move" else it["dur"]
            step = min(budget, T - it["elapsed"])
            it["elapsed"] += step
            budget -= step
            done = it["elapsed"] >= T - 1e-9
            if it["kind"] == "move":
                # 時間縮放：yaw 比較慢時把整段拉長，平移仍保持梯形曲線的形狀
                tau = it["elapsed"] * (it["t_lin"] / it["T"])
                s = 1.0 if done else (trapezoid_dist(tau, it["L"], it["speed"], A_MAX) / it["L"]
                                      if it["L"] > 1e-9 else it["elapsed"] / it["T"])
                p = it["p0"] + s * (it["p1"] - it["p0"])
                self.x, self.y, self.z = float(p[0]), float(p[1]), float(p[2])
                self.yaw = wrap_deg(it["yaw0"] + s * it["dyaw"])
            elif it["kind"] == "grip" and done:
                self.gripper_closed = it["close"]
                self.holding = it["obj"] if it["close"] else None
            if done:
                self.cur = None
            else:
                break