"""手臂介面與速度曲線。接實體手臂時繼承 ArmBase。"""
import math

from scrub_robot.config import *

def trapezoid_time(L, v, a):
    """距離 L、最高速 v、加速度 a 的梯形（或三角形）速度曲線總時間"""
    if L <= 1e-9:
        return 0.0
    if L >= v * v / a:                 # 能加速到 v：加速 v/a + 等速 + 減速 v/a
        return L / v + v / a
    return 2.0 * math.sqrt(L / a)      # 三角形：還沒到 v 就要減速


def trapezoid_dist(t, L, v, a):
    """梯形速度曲線在時間 t 走過的距離"""
    if L <= 1e-9:
        return 0.0
    if L < v * v / a:                  # 三角形
        ta = math.sqrt(L / a)
        if t <= ta:
            return 0.5 * a * t * t
        t2 = min(t, 2 * ta) - ta
        return 0.5 * a * ta * ta + a * ta * t2 - 0.5 * a * t2 * t2
    ta = v / a
    tc = L / v - v / a
    da = 0.5 * a * ta * ta
    if t <= ta:
        return 0.5 * a * t * t
    if t <= ta + tc:
        return da + v * (t - ta)
    t3 = min(t, 2 * ta + tc) - ta - tc
    return da + v * tc + v * t3 - 0.5 * a * t3 * t3


class ArmBase:
    """
    手臂介面（流程只呼叫這些方法）。所有動作都是「排進佇列、非阻塞」，
    流程用 is_idle() 判斷一串動作是否做完。接 TM 手臂時繼承這個類別實作即可。
    """
    holding = None               # 夾爪上的器械名稱（夾爪真的關上後才設定）
    gripper_closed = False
    is_real = False              # 實體手臂請設 True：程式會拒絕在 Mock（假資料）模式下啟動

    def move_to(self, x, y, z, yaw=None, speed=V_FAST):
        raise NotImplementedError

    def set_gripper(self, close, obj=None):
        raise NotImplementedError

    def wait(self, sec):
        raise NotImplementedError

    def stop(self):
        """清空佇列並停下（也會解除 pause）"""
        raise NotImplementedError

    def pause(self):
        raise NotImplementedError

    def resume(self):
        raise NotImplementedError

    def is_idle(self):
        raise NotImplementedError

    def pose(self):
        """回傳 (x, y, z, yaw)：桌面座標 mm、deg"""
        raise NotImplementedError

    def gripper_load(self):
        """夾爪負載 0~1；沒有感測器回傳 None"""
        return None

    def update(self, dt):
        """GUI 每幀呼叫；實體手臂若有自己的執行緒可以不做事"""