# -*- coding: utf-8 -*-
"""目标跟踪：IoU连续性匹配 + 中心距迟滞 + 速度EMA + 端到端延迟预测补偿

从engine.py抽出为独立模块：纯逻辑、无Win32/GPU依赖、可独立单测。
单目标语义（辅助瞄准同一时刻只跟一个目标）。
"""


class TargetTracker:
    """单目标跟踪器

    select():         目标选择（IoU匹配 → 中心距迟滞 → 最近准星 三级回退）
    update():         喂入本帧锁定框，更新几何中心/速度EMA/时间戳
    predict_offset(): 按"1帧间隔+推理耗时"外推目标位移（clamp防毛刺甩枪）
    reset():          目标消失时清空全部状态
    """

    def __init__(self, iou_gate=0.25, dist_gate=80.0, vel_alpha=0.5,
                 max_pred_px=60.0, max_pred_t=0.08, min_pred_t=0.005):
        self.iou_gate = iou_gate        # IoU续锁门槛：低于此值视为目标已变化
        self.dist_gate = dist_gate      # 中心距迟滞(px)：IoU退化时（框基本错开）的回退判定
        self.vel_alpha = vel_alpha      # 速度EMA旧值权重（0.5=新旧各半）
        self.max_pred_px = max_pred_px  # 预测位移上限(px)：防速度毛刺甩枪
        self.max_pred_t = max_pred_t    # 预测时长上限(s)
        self.min_pred_t = min_pred_t    # 预测时长下限(s)
        self.lock_box = None            # 上一帧锁定目标完整框 [x1,y1,x2,y2,...]
        self.pos = None                 # 上一帧锁定框几何中心
        self.vel = (0.0, 0.0)           # 速度EMA(px/s)
        self.ts = 0.0                   # 上一帧update时刻(perf_counter)

    def reset(self):
        """目标消失：锁定框/速度/时间戳全部失效（防旧速度继续预测甩枪）"""
        self.lock_box = None
        self.pos = None
        self.vel = (0.0, 0.0)
        self.ts = 0.0

    @staticmethod
    def box_iou(a, b):
        """两框IoU：目标连续性匹配用（IoU优于纯中心距：贴近/交叉目标不串锁）"""
        ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
        ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
        iw_ = ix2 - ix1
        ih_ = iy2 - iy1
        inter = iw_ * ih_ if iw_ > 0 and ih_ > 0 else 0.0
        if inter <= 0:
            return 0.0
        area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / max(1e-6, area_a + area_b - inter)

    def select(self, dets, w_, h_, sticky=False):
        """从dets选锁定目标（engine的"最近中心"策略分支调用）：
        ① 上一帧锁定框与当前某框IoU≥iou_gate→直接续锁（贴近/交叉目标不串锁）
        ② 目标快速移动导致框基本错开（IoU退化）→回退"几何中心距上一帧
           <dist_gate"迟滞
        ③ 都不满足才重选。sticky=True（准星已吸在上一目标锁定圈内）时按
           "距上一帧位置最近"重选而非"距准星最近"——两个敌人距准星远近
           接近时按准星选=每帧交替胜出=跟随点来回甩（实测13:54日志：
           y≈730/y≈619两目标110px交替横跳，吸不住的直接根源）"""
        best = None
        if self.lock_box is not None:
            best_iou, best_j = 0.0, -1
            for j, d in enumerate(dets):
                iou = self.box_iou(d, self.lock_box)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_j >= 0 and best_iou >= self.iou_gate:
                best = dets[best_j]
        if best is None and self.pos is not None:
            cand = min(dets, key=lambda d:
                       ((d[0] + d[2]) / 2.0 - self.pos[0]) ** 2
                       + ((d[1] + d[3]) / 2.0 - self.pos[1]) ** 2)
            if ((cand[0] + cand[2]) / 2.0 - self.pos[0]) ** 2 \
                    + ((cand[1] + cand[3]) / 2.0 - self.pos[1]) ** 2 <= self.dist_gate ** 2:
                best = cand
        if best is None:
            if sticky and self.pos is not None:
                # 粘性重选也必须过dist_gate门槛：原目标已移走/消失时最近的框
                # 可能距旧位置很远（锁死旧位置=按住键纹丝不动），此时应回退
                # 正常"最近准星"重选而不是硬粘旧位置
                cand = min(dets, key=lambda d:
                           ((d[0] + d[2]) / 2.0 - self.pos[0]) ** 2
                           + ((d[1] + d[3]) / 2.0 - self.pos[1]) ** 2)
                if ((cand[0] + cand[2]) / 2.0 - self.pos[0]) ** 2 \
                        + ((cand[1] + cand[3]) / 2.0 - self.pos[1]) ** 2 <= self.dist_gate ** 2:
                    best = cand
            if best is None:
                best = min(dets, key=lambda d:
                           ((d[0] + d[2]) / 2.0 - w_ / 2.0) ** 2
                           + ((d[1] + d[3]) / 2.0 - h_ / 2.0) ** 2)
        return best

    def update(self, best, now):
        """喂入本帧锁定框：几何中心帧间位移→速度EMA；更新锁定框/中心/时间戳"""
        cx, cy = (best[0] + best[2]) / 2.0, (best[1] + best[3]) / 2.0
        dt = now - self.ts
        if self.pos is not None and 0.0 < dt < 0.2:
            a = self.vel_alpha
            self.vel = (self.vel[0] * a + (cx - self.pos[0]) / dt * (1.0 - a),
                        self.vel[1] * a + (cy - self.pos[1]) / dt * (1.0 - a))
        self.pos = (cx, cy)
        self.ts = now
        self.lock_box = list(best)

    def predict_offset(self, enabled=True, fps=0.0, infer_ms=0.0, extra_ms=0.0):
        """端到端延迟预测补偿：捕获→推理→移动→游戏渲染反馈的滞后期间目标
        会继续移动。按"1帧间隔+推理EMA耗时"外推目标位移(px)。
        位移clamp max_pred_px防速度估计毛刺甩枪；enabled=False返回(0,0)"""
        if not enabled:
            return 0.0, 0.0
        t = min(self.max_pred_t,
                max(self.min_pred_t,
                    1.0 / max(fps, 30.0) + infer_ms / 1000.0 + extra_ms / 1000.0))
        dx, dy = self.vel[0] * t, self.vel[1] * t
        mag = (dx * dx + dy * dy) ** 0.5
        if mag > self.max_pred_px:
            dx, dy = dx * self.max_pred_px / mag, dy * self.max_pred_px / mag
        return dx, dy
