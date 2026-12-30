# -*- coding: utf-8 -*-
"""全局配置"""
import os
import sys
import json
APP_NAME = "CCTools"
def _resolve_dirs():
    """源码运行：项目根目录；PyInstaller打包：APP_DIR=exe所在目录(可写,存配置/日志)，
    BUNDLE_DIR=资源目录(sys._MEIPASS，onedir模式下指向_internal)"""
    if getattr(sys, "frozen", False):
        app_dir = os.path.dirname(os.path.abspath(sys.executable))
        bundle = getattr(sys, "_MEIPASS", app_dir)
        return app_dir, bundle
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return root, root
APP_DIR, BUNDLE_DIR = _resolve_dirs()
APP_ROOT = os.path.dirname(APP_DIR)
PROJECT_ROOT = APP_DIR
def _first_file(*candidates):
    for c in candidates:
        if c and os.path.isfile(c):
            return c
    return candidates[-1] if candidates else ""
ICON_PATH = _first_file(
    os.path.join(BUNDLE_DIR, "assets", "icon.ico"),
    os.path.join(APP_DIR, "assets", "icon.ico"))
SETTINGS_PATH = os.path.join(APP_DIR, "cctools_settings.json")
LOG_DIR = os.path.join(APP_DIR, "logs")
def _model_path():
    """优先用exe旁models目录的模型（可替换/更新），其次打包内置模型，最后回退Downloads原始位置"""
    return _first_file(
        os.path.join(APP_DIR, "models", "v26m_0626_640.onnx"),
        os.path.join(BUNDLE_DIR, "models", "v26m_0626_640.onnx"),
        r"C:\Users\92713\Downloads\model\v26m_0626_640.onnx")
MODEL_PATH = _model_path()
def _dll_path():
    """优先exe旁MouseControl目录（可替换），其次打包内置DLL"""
    return _first_file(
        os.path.join(APP_DIR, "MouseControl", "MouseControl.dll"),
        os.path.join(BUNDLE_DIR, "MouseControl", "MouseControl.dll"),
        os.path.join(APP_ROOT, "MouseControl", "MouseControl.dll"))
LOGITECH_DLL = _dll_path()
INPUT_SIZE = 640
MAX_FPS = 240
CONTROL_HZ = 500
HOTKEY_VK = {
    "未设置": 0,
    "鼠标左键": 0x01, "鼠标右键": 0x02, "鼠标中键": 0x04,
    "鼠标侧键X1": 0x05, "鼠标侧键X2": 0x06,
    "右Ctrl": 0xA3, "左Ctrl": 0xA2, "左Alt": 0xA4, "左Shift": 0xA1,
    "CapsLock": 0x14, "Tab": 0x09, "End": 0x23,
}
HOTKEY_VK.update({f"F{i}": 0x6F + i for i in range(1, 13)})
HOTKEY_VK.update({f"数字{i}": 0x30 + i for i in range(10)})
HOTKEY_VK.update({chr(0x41 + i): 0x41 + i for i in range(26)})
DEFAULTS = {
    "conf": 0.45, "capture_size": 640, "detect_fps": 240,
    "selected_classes": None,
    "hotkey_name": "鼠标侧键X2",
    "vk": 0x06,
    "hotkey2_name": "未设置",     # 触发热键2：与热键1任一按下即触发跟随（腰射双键需求）
    "vk2": 0,
    "panic_name": "End", "panic_vk": 0x23,
    "aim_enable_name": "F8", "aim_enable_vk": 0x77,
    "nms_iou": 0.45, "crosshair_dx": 0, "crosshair_dy": 0,
    "monitor": None, "win_filter": "", "anti_capture": True,
    # —— AimYolo原生算法参数（含鼠标/目标策略）——
    "strategy": "最近中心",       # 目标选择：最近中心 / 最高置信度
    "backend": "logitech",       # 鼠标后端：logitech / sendinput
    "invert_y": False,           # Y轴反向（相对移动路径有效）
    "fov_radius": 0.0,           # FOV范围(px)：仅准星该半径内目标可选，0=不限
    "lock_radius": 15.0,         # 跟随判定(px)：状态显示LOCKED阈值
    "aim_offset_y": 0.0,         # 跟随点Y偏移：-0.5框顶 0中心 +0.5框底
    "aim_predict": True,         # 目标速度预测补偿端到端延迟（高速目标不滞后）；False=关闭
    "capture_scale": 1.0,        # FOV倍率：捕获区域=模型输入×scale(1~4)。>1时GPU双线性缩放后推理
    "aim_speed": 0.6,            # 鼠标速度：<1.0=每帧走误差百分比(平滑收敛)；1.0=直满(SendInput原生)。0.45实战偏肉（吸附弱反馈）→0.6
    "aim_smooth": 0.6,           # 瞄点门控EMA(0~1)：帧间变化≤6px(静止框抖)才平滑压抖，大步(收敛/切换)不平滑防滞后震荡；0=关闭
    "sens_k": 1.0,               # 视角增益K：鼠标动1px时目标在屏幕反向移动的px数；步长=误差/K
    "deadzone": 2.0,             # 收尾死区(px)：距离小于该值不动
    "curve_enabled": True,       # 曲线平滑：鼠标沿贝塞尔弧线接近目标（拟人轨迹）
    "curve_strength": 0.18,      # 曲线强度：弧线偏离直线的程度(0~0.4)，0=直线
    "snap_enabled": False,       # 瞬狙辅助：出现目标一步吸附，确认吸上才开一枪
    "snap_name": "未设置",        # 瞬狙热键名
    "snap_vk": 0,                # 瞬狙热键VK码
    "snap_k": 1.0,               # 瞬狙吸附增益K：独立于跟随sens_k，用户可调
    "snap_speed": 1.0,           # 瞬狙速度：吸附步长占误差比例上限(0.2~1.0)，与K平衡调
    "snap_offset_y": -0.5,       # 瞬狙瞄点Y：-0.5框顶(爆头线,默认) 0中心 +0.5框底，独立于跟随
    "snap_interval_ms": 400.0,   # 瞬狙开枪冷却间隔(ms)，0=无间隔
    "snap_fov_radius": 0.0,     # 瞬狙FOV(px)：仅准星该半径内目标可选，独立于跟随fov_radius
    "snap_strategy": "最近中心", # 瞬狙目标选择：最近中心/最高置信度，独立于跟随strategy
    "snap_lock_radius": 15.0,   # 瞬狙锁定判定(px)：状态显示LOCKED阈值，独立于跟随lock_radius
    "snap_deadzone": 2.0,       # 瞬狙锁定保持死区(px)，独立于跟随deadzone
    "snap_conf": 0.0,           # 瞬狙检测置信度阈值(0=用全局conf)，>=时过滤低置信度检测
    "snap_aim_predict": True,   # 瞬狙目标速度预测，独立于跟随aim_predict
    "predict_extra_ms": 16.0,   # 预测额外补偿(ms)：游戏渲染+显示器延迟（60fps≈16, 144fps≈7, 240fps≈4）
    "trigger_enabled": False,    # 触发辅助（自动开枪）开关
    "trigger_name": "未设置",     # 触发辅助按键名
    "trigger_vk": 0,             # 触发辅助按键VK码
    "trigger_delay_ms": 50.0,    # 触发点击间隔(ms)
}
def load_settings():
    """启动时加载持久化配置（仅接受已知键，避免脏数据）"""
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return {k: v for k, v in data.items() if k in DEFAULTS or k == "model_path"}
    except Exception:
        pass
    return {}
# 一键重置用的通用稳定参数（不含 capture_size——与模型训练尺度绑定，不参与重置）
RESET_PARAMS = {
    "conf": 0.5, "nms_iou": 0.45, "detect_fps": 240,
    "strategy": "最近中心", "fov_radius": 0.0, "lock_radius": 15.0,
    "aim_offset_y": 0.0, "aim_speed": 0.6, "aim_smooth": 0.6, "deadzone": 2.0, "sens_k": 1.0,
    "curve_enabled": True, "curve_strength": 0.18,
    "trigger_delay_ms": 50.0,
}
def _atomic_write_json(path, data):
    """原子写JSON：先写.tmp再os.replace——进程在写入瞬间崩溃不会留半截配置
    （旧实现直接覆盖写，崩溃时配置文件可能被截断，用户参数丢失）"""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)

def save_settings(cfg):
    """参数变更后写入本地配置，重启自动恢复（原子写，防崩溃截断）"""
    try:
        data = {k: (sorted(v) if isinstance(v, set) else v)
                for k, v in cfg.items() if k in DEFAULTS or k == "model_path"}
        _atomic_write_json(SETTINGS_PATH, data)
    except Exception:
        pass
# —— 配置档案（多游戏参数整存整取）——
PROFILES_DIR = os.path.join(APP_DIR, "profiles")
def _profile_path(name):
    safe = "".join(c for c in name if c not in '\\/:*?"<>|').strip()
    return os.path.join(PROFILES_DIR, safe + ".json") if safe else None
def list_profiles():
    try:
        return sorted(f[:-5] for f in os.listdir(PROFILES_DIR) if f.endswith(".json"))
    except Exception:
        return []
def save_profile(name, data):
    path = _profile_path(name)
    if not path:
        raise ValueError("档案名称无效")
    os.makedirs(PROFILES_DIR, exist_ok=True)
    _atomic_write_json(path, data)
def load_profile(name):
    path = _profile_path(name)
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None
def delete_profile(name):
    path = _profile_path(name)
    if path and os.path.isfile(path):
        os.remove(path)
