# -*- coding: utf-8 -*-
"""目标跟踪：IoU连续性匹配 + 中心距迟滞 + 速度EMA + 端到端延迟预测补偿

从engine.py抽出为独立模块：纯逻辑、无Win32/GPU依赖、可独立单测。
单目标语义（辅助瞄准同一时刻只跟一个目标）。
"""


def head_class_ids(names):
    """从模型类别名里识别"头部"类id：名称含"头"或"head"即视为头部位。
    用于同人部位合并后的瞄点优先级（勾了头类→永远瞄头，绝不头/胸来回跳）"""
    ids = set()
    for cid, nm in (names or {}).items():
        s = str(nm)
        if "头" in s or "head" in s.lower():
            ids.add(int(cid))
    return ids


def _same_person(d, u):
    """判断部位框d是否与并集框u属同一目标（保守判据，防把相邻两个人并组）：
    ① d≥55%面积被u包含（头框在身体框内的常见拓扑）
    ② IoU>0.15（两框大部分重叠）
    ③ 垂直相邻：x向重叠≥较小框宽60%且间隙≤较高框高25%（头框悬在身体框正上方的模型）"""
    ix1 = max(d[0], u[0]); iy1 = max(d[1], u[1])
    ix2 = min(d[2], u[2]); iy2 = min(d[3], u[3])
    iw_ = ix2 - ix1
    ih_ = iy2 - iy1
    inter = iw_ * ih_ if iw_ > 0 and ih_ > 0 else 0.0
    da = max(0.0, (d[2] - d[0]) * (d[3] - d[1]))
    ua = max(0.0, (u[2] - u[0]) * (u[3] - u[1]))
    if da <= 0 or ua <= 0:
        return False
    if inter / min(da, ua) >= 0.55:
        return True
    if da + ua - inter > 0 and inter / (da + ua - inter) > 0.15:
        return True
    if inter <= 0:
        ox = min(d[2], u[2]) - max(d[0], u[0])
        if ox > 0.6 * min(d[2] - d[0], u[2] - u[0]):
            gap = iy1 - iy2
            if 0 <= gap <= 0.25 * max(d[3] - d[1], u[3] - u[1]):
                return True
    return False


def _pick_head(parts, head_ids, union):
    """组内选头部位框：优先按类别名（头类置信度最高者）；无类别名可用时
    几何回退——最小框且中心位于并集上半区、面积<大框60%且大部分被并集
    包含才认定（防把手/武器等小框误当头）"""
    if head_ids:
        hp = [p for p in parts if int(p[5]) in head_ids]
        if hp:
            return max(hp, key=lambda p: p[4])
    if len(parts) >= 2:
        big = max(parts, key=lambda p: (p[2] - p[0]) * (p[3] - p[1]))
        small = min(parts, key=lambda p: (p[2] - p[0]) * (p[3] - p[1]))
        if small is not big and (small[2] - small[0]) * (small[3] - small[1]) \
                < 0.6 * (big[2] - big[0]) * (big[3] - big[1]):
            scy = (small[1] + small[3]) / 2.0
            if scy < (union[1] + union[3]) / 2.0 and _same_person(small, big):
                return small
    return None


def merge_person_groups(dets, head_ids=None):
    """同一目标的多个部位框（头/胸/身体）合并为一组。

    现象背景：模型对同一人同时输出头、胸两个框，两框上下分布IoU≈0，
    跟踪器把两个框当两个独立目标——检测置信度在边界抖动时锁定点在
    头/胸之间来回切（用户反馈：同时勾选头部+胸部后鼠标上下乱跳，
    一会锁头一会锁胸）。合并后按"人"为单元做连续性跟踪，瞄点在组内
    按确定性优先级选（头类存在→瞄头），彻底消除部位间跳变。

    返回列表，每项：{"box": 并集框(连续性跟踪用), "parts": [原框...],
    "head": 头框或None, "body": 身体框或None}"""
    groups = []
    order = sorted(range(len(dets)),
                   key=lambda i: -((dets[i][2] - dets[i][0]) * (dets[i][3] - dets[i][1])))
    for i in order:
        d = dets[i]
        tgt = None
        for g in groups:
            if _same_person(d, g["box"]):
                tgt = g
                break
        if tgt is None:
            tgt = {"box": [d[0], d[1], d[2], d[3]], "parts": []}
            groups.append(tgt)
        else:
            u = tgt["box"]
            tgt["box"] = [min(u[0], d[0]), min(u[1], d[1]),
                          max(u[2], d[2]), max(u[3], d[3])]
        tgt["parts"].append(d)
    for g in groups:
        head = _pick_head(g["parts"], head_ids, g["box"])
        rest = [p for p in g["parts"] if p is not head]
        body = max(rest, key=lambda p: (p[2] - p[0]) * (p[3] - p[1])) if rest else None
        g["head"] = head
        g["body"] = body
    return groups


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
        self.aim_pt = None              # 上一帧实际瞄点（部位闪断宽限期冻结用）
        self.aiming_head = False        # 当前瞄点是否在头部位（头闪断宽限判定）
        self.aim_head_ts = 0.0          # 最近一次瞄到头的时刻

    def reset(self):
        """目标消失：锁定框/速度/时间戳/瞄点状态全部失效（防旧速度继续预测甩枪）"""
        self.lock_box = None
        self.pos = None
        self.vel = (0.0, 0.0)
        self.ts = 0.0
        self.aim_pt = None
        self.aiming_head = False
        self.aim_head_ts = 0.0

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

    def select(self, dets, w_, h_, sticky=False, hold=False, recover_gate=None):
        """从dets选锁定目标（engine的"最近中心"策略分支调用）：
        ① 上一帧锁定框与当前某框IoU≥iou_gate→直接续锁（贴近/交叉目标不串锁）
        ② 目标快速移动导致框基本错开（IoU退化）→回退"几何中心距上一帧
           <dist_gate"迟滞
        ③ 都不满足才重选。sticky=True（准星已吸在上一目标锁定圈内）时按
           "距上一帧位置最近"重选而非"距准星最近"——两个敌人距准星远近
           接近时按准星选=每帧交替胜出=跟随点来回甩（实测13:54日志：
           y≈730/y≈619两目标110px交替横跳，吸不住的直接根源）
        hold=True（锁定目标本帧闪断的容忍期内）时只允许原目标回收：
        ①IoU续锁照常，②收紧为距上一帧位置≤recover_gate（默认dist_gate/2），
        ③直接不重选——多人在识别范围内时"第一个人没打死就拉枪到第二个人、
        来回跳"的根源就是容忍期里80px迟滞/最近准星重选把旁边的人抓走。
        recover_gate：动态回收圈。吸附强（aim_speed大/K大）时单帧鼠标移动
        ×K能让原目标框位移60px+——固定40px圈会把"正常收敛中的原目标"拒
        之门外→连续miss→reset重锁→实战闪断丢锁/不稳。engine按上一帧实际
        移动量×K+抖动余量传入；旁边人的位移不受我们的鼠标影响，仍被圈挡住"""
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
            d2 = ((cand[0] + cand[2]) / 2.0 - self.pos[0]) ** 2 \
                + ((cand[1] + cand[3]) / 2.0 - self.pos[1]) ** 2
            if hold:
                # 容忍期回收门槛：默认dist_gate/2；engine传recover_gate时用
                # 动态圈（上一帧移动量×K+抖动余量）——原目标收敛位移60px+
                # 仍可回捡，旁边人的位移不受我们鼠标影响照样被圈挡住
                gate = float(recover_gate) if recover_gate else self.dist_gate * 0.5
                if d2 <= gate * gate:
                    best = cand
            elif d2 <= self.dist_gate ** 2:
                best = cand
        if best is None:
            if hold:
                return None   # 容忍期内不重选：宁停一拍也不切目标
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
