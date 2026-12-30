# -*- coding: utf-8 -*-
"""主控引擎：GPU捕获-推理线程 + 500Hz控制线程 + win32预览线程 + 状态机(IDLE/TRACKING/LOCKED)"""
import os
import sys
import time
import ctypes
import queue
import subprocess
import threading
import cv2
import numpy as np
from core.config import (MODEL_PATH, LOGITECH_DLL, DEFAULTS, load_settings,
                         save_settings, load_profile, save_profile, delete_profile)
from core.capture import ScreenCapture, list_monitors
from core import capture_guard
from core.detector import Detector
from core.tracker import TargetTracker, merge_person_groups, head_class_ids
from core.mouse_backend import (SendInputBackend, LogitechBackend,
                                key_pressed, foreground_title)
def _timer_resolution(boost):
    """winmm时钟分辨率：Windows默认15.6ms，time.sleep(0.001)实际睡15.6ms——
    拍频节流全靠sleep，不提升分辨率则快速推理时拍频掉到60fps。
    timeBeginPeriod(1)=全局时钟1ms精度（与C++版精确休眠等效）"""
    try:
        ctypes.windll.winmm.timeBeginPeriod(1) if boost else ctypes.windll.winmm.timeEndPeriod(1)
    except Exception:
        pass

class Engine:
    def __init__(self, log_fn=print):
        self.log = log_fn
        self.cfg = dict(DEFAULTS)
        self.cfg["model_path"] = MODEL_PATH
        self.cfg["dll_path"] = LOGITECH_DLL
        saved = load_settings()
        self.cfg.update({k: v for k, v in saved.items() if k in self.cfg})
        if isinstance(self.cfg.get("selected_classes"), list):
            self.cfg["selected_classes"] = set(int(i) for i in self.cfg["selected_classes"])
        self.lock = threading.Lock()
        self.running = False
        self.preview_on = False
        self._pv_hwnd = 0            # 预览窗口句柄（namedWindow后按标题获取）
        self._preview_hidden = False # 切换键控制的窗口显隐状态
        self._hide_prev = False      # 显隐切换键边沿检测
        self.detector = None
        self.detector_ready = False
        self.model_error = None
        self.model_info = {}
        self.backend = None
        self.region = {"left": 0, "top": 0, "width": 0, "height": 0}  # 捕获区域（虚拟屏幕坐标，中心=准星）
        self._move_fail_t = 0.0  # 鼠标发送失败日志节流
        self._diag_t = 0.0       # 诊断日志节流
        self._save_timer = None  # 配置防抖落盘定时器
        self.aim_enabled = True  # 跟随辅助总开关（快捷键toggle切换）
        self._aim_vk_prev = False
        self._trig_active = False  # 触发辅助连发状态
        self._trig_last = 0.0
        self._calibrating = False  # K自动标定进行中（暂停跟随移动）
        self._cap_tried = set()  # 本轮推理已尝试的捕获方式（异常时自动互切）
        self.threads = []
        self.preview_thread = None
        self._exit = threading.Event()
        self._cap_closed = threading.Event()
        self._cap_closed.set()
        # 开枪点击异步执行器：click_down→20ms→click_up在专用线程完成，
        # 检测帧循环只投递不等待（旧实现瞬狙开枪在检测线程sleep(0.02)，
        # 240Hz目标下每枪丢4-5帧）
        self._click_q = queue.Queue()
        # GPU直通零拷贝管线：必须先于ORT/TRT激活主上下文完成D3D-CUDA关联
        # 失败策略（用户决策）：直接报错拒绝启动，绝不回退CPU
        from core.gpu_pipeline import GPUPipeline
        self.pipeline = None
        self._pipeline_err = None
        try:
            self.pipeline = GPUPipeline()
            self.pipeline.prewarm(self.cfg.get("monitor"))
            self.log(f"[GPU] 直通零拷贝管线就绪（适配器CUDA设备{self.pipeline.cuda_ordinal}）")
        except Exception as e:
            self.pipeline = None
            self._pipeline_err = str(e)
            self.log(f"[GPU] 管线初始化失败：{e}")
        threading.Thread(target=self._click_worker, daemon=True).start()
        threading.Thread(target=self._capture_worker, daemon=True).start()
        threading.Thread(target=self._control_worker, daemon=True).start()
        self.log("[初始化] 工作线程已启动")
        if self._pipeline_err:
            self.state = "GPU管线初始化失败"
        else:
            self.state = "模型加载中"
        self.fps = 0.0           # 状态栏"帧率"：实际推理速率（每个tick都真实推理）
        self._nfps = 0.0         # 新帧到达率（画面更新率，目标预测补偿用）
        self._last_nframe = 0.0
        self._last_tick = time.perf_counter()
        self.infer_ms = 0.0
        self.num_dets = 0
        self._tracker = TargetTracker()   # 目标连续性/速度预测（core/tracker.py，可独立单测）
        self._head_ids = set()   # 模型"头部"类id集合（部位合并后瞄点优先锁头）
        self._last_ms = 0.0
        self.target_err = 0.0
        self.lock_flag = False
        self.boxes = []
        self.frame = None
        self.frame_seq = 0   # 预览帧版本号：预览线程只在真正新帧时重绘（防无效高频重绘闪烁）
        self.provider = "-"
        self.capture_mode = "-"
        self._cap = None
        self.lock_time_total = 0.0
        self.start_ts = 0.0
        # 显示器列表同样必须在TRT加载开始前枚举并缓存——GUI晚于模型加载线程
        # 初始化，若GUI在TRT会话创建期间并发调用EnumDisplayMonitors会触发
        # 0xC0000005原生崩溃（提权实例4次崩溃均复现于此竞态）
        self.monitors = list_monitors()
        # 模型加载动态反馈：路径/开始时刻供GUI轮询刷新"加载中+已等待秒数"，
        # stage缓存最新进度消息——长时间加载（TRT首次编译1-3分钟）无反馈会被误认为卡死
        self.model_loading_path = None
        self.model_load_ts = 0.0
        self.model_load_stage = ""
        if self._pipeline_err is None:
            self.model_loading_path = self.cfg["model_path"]
            self.model_load_ts = time.perf_counter()
            self._load_model()
        self.log("[初始化] 模型加载线程已启动")
    def _model_progress(self, msg):
        """Detector加载进度回调：入GUI日志并缓存最新阶段消息"""
        self.model_load_stage = msg
        self.log(msg)
    @staticmethod
    def _worker_env():
        """子进程env：剔除本进程preload前置注入的CUDA/TensorRT DLL目录并全量
        去重——多次切换模型后PATH超32767上限→Popen直接失败（实测WinError 8）。
        子进程自行preload_cuda_dlls，无需继承这些目录"""
        env = dict(os.environ)
        seen = set()
        keep = []
        for p in env.get("PATH", "").split(os.pathsep):
            if not p:
                continue
            pl = p.lower()
            if "nvidia" in pl or "tensorrt" in pl:
                continue
            k = pl.rstrip("\\/")
            if k in seen:
                continue
            seen.add(k)
            keep.append(p)
        env["PATH"] = os.pathsep.join(keep)
        env["PYTHONIOENCODING"] = "utf-8"
        return env
    def _ensure_trt_cache(self, path, progress):
        """TRT引擎缓存子进程预热。实测：主进程创建ORT会话期间持有GIL——命中
        引擎缓存也冻结Tk主线程约3秒，新模型现场编译1-3分钟=界面整死几分钟，
        日志/进度条/动态标签全部无法刷新（用户误以为软件卡死）。编译移到子进程
        （独立GIL+进程隔离）：子进程stdout逐行转发GUI日志，主进程随后创建会话
        命中缓存仅数秒定格。失败不拦截原路径——Detector自愈链兜底"""
        try:
            import onnxruntime as ort
            if "TensorrtExecutionProvider" not in ort.get_available_providers():
                return
        except Exception:
            return
        try:
            from core.detector import _ascii_safe_path
            safe = _ascii_safe_path(path)   # 与Detector内一致的ASCII副本，保证缓存命中
        except Exception:
            safe = path
        did = self.pipeline.cuda_ordinal if self.pipeline is not None else 0
        cmd = [sys.executable]
        if not getattr(sys, "frozen", False):
            # 必须用engine.py位置推导main.py绝对路径：sys.argv[0]在以任意脚本
            # 启动时指向该脚本，子进程会把它当主程序再次执行→递归爆进程
            main_py = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   "main.py")
            cmd.append(main_py if os.path.isfile(main_py) else os.path.abspath(sys.argv[0]))
        cmd += ["--trt-build-worker", "--model", safe, "--device", str(did)]
        progress("[推理] 先在子进程编译TRT引擎缓存（首次1-3分钟），期间界面可正常操作")
        try:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace",
                                    env=self._worker_env())
        except Exception as e:
            progress(f"[推理] 预热子进程启动失败：{e}——直接加载（期间界面可能短暂定格）")
            return
        def _kill():
            try:
                proc.kill()
            except Exception:
                pass
        killer = threading.Timer(1200.0, _kill)   # 20分钟保险丝：子进程卡死则放弃预热
        killer.daemon = True
        killer.start()
        try:
            for line in proc.stdout:   # 逐行实时转发子进程进度（EOF=子进程退出）
                line = (line or "").strip()
                # 过滤TRT C++ logger的UTF-16宽字符噪音行（每字符间带空格）
                if not line or (len(line) > 40 and line.count(" ") > len(line) * 0.3):
                    continue
                progress(line)
            rc = proc.wait(timeout=10)
            if rc == 0:
                progress("[推理] 引擎缓存就绪，开始加载模型（界面可能短暂定格数秒）")
            else:
                progress("[推理] 子进程预热未成功——按原路径加载（自动回退CUDA），界面可能短暂定格")
        except Exception as e:
            progress(f"[推理] 预热等待异常：{e}——按原路径加载（界面可能短暂定格）")
        finally:
            killer.cancel()
    def _load_model(self):
        def work():
            try:
                self._ensure_trt_cache(self.cfg["model_path"], self._model_progress)
                self.detector = Detector(self.cfg["model_path"], self.cfg["conf"],
                                         self.cfg.get("nms_iou", 0.45),
                                         pipeline=self.pipeline, progress=self._model_progress)
                self.provider = self.detector.provider
                self.model_info = {"names": self.detector.names, "family": self.detector.family}
                self._head_ids = head_class_ids(self.detector.names)
                self._revalidate_selected_classes(self.detector.names)
                self._sync_capture_to_model()
                self.state = "空闲"
                el = int(time.perf_counter() - self.model_load_ts)
                self.log(f"[推理] 模型就绪：{self.detector.family}，类别：{self._names_str()}（加载用时{el}秒）")
            except Exception as e:
                self.model_error = str(e)
                self.state = "模型加载失败"
                self.log(f"[推理] 模型加载失败：{e}")
            finally:
                self.detector_ready = True
                self.model_loading_path = None
                self.model_load_ts = 0.0
                # GC遍历本应用的原生互操作对象（ORT/TRT会话、CUDA管线、
                # WinRT/D3D捕获包装）会原生崩溃。实测证据：faulthandler连续
                # 10+次记录 access violation 发生在GC遍历中
                # （python313.dll+0x15ce2，栈标记"Garbage-collecting"），
                # 另一次崩溃于 nvinfer_10.dll（GC回收垃圾会话→析构与推理
                # 线程竞态）。旧方案"加载完freeze再enable"不够：freeze只保护
                # 冻结时刻已存在的对象，之后新建的对象每次分代回收都会被
                # 遍历——推理中重建捕获（切显示器/捕获自动互切/开停推理）
                # 留下的旧包装即毒对象（17:12崩溃：切显示器2分钟后GC崩溃）。
                # 结论：GC永久禁用，进程生命周期内不再enable。引用计数已
                # 覆盖绝大部分回收；成环垃圾极少且量级可忽略。
                try:
                    import gc
                    gc.freeze()
                except Exception:
                    pass
        threading.Thread(target=work, daemon=True).start()
    def _sync_capture_to_model(self):
        """捕获区域=模型输入×capture_scale（FOV倍率）。scale=1行为与旧版完全
        一致；>1时GPU内核双线性把大FOV缩到模型输入N×N推理（解码端按区域/输入
        比例映射回区域坐标）——不再把FOV锁死在模型输入上。目标变小偏离训练
        分布的精度代价由capture_scale使用者自行权衡（小模型换大FOV的常见诉求）"""
        size = int(getattr(self.detector, "input_size", 0) or 0)
        if not size:
            return
        scale = min(4.0, max(1.0, float(self.cfg.get("capture_scale", 1.0) or 1.0)))
        region = max(size, int(round(size * scale / 8.0)) * 8)
        if self.pipeline is not None:
            self.pipeline.blob_n = size   # 预处理内核输出=模型输入，attach时生效
        if int(self.cfg.get("capture_size", 0)) != region:
            self.cfg["capture_size"] = region
            self._save()
            tip = "" if scale <= 1.0 else f"（FOV倍率{scale:.2f}，GPU缩放至{size}×{size}推理）"
            self.log(f"[捕获] 区域大小已自动匹配模型输入：{region}×{region}{tip}")
    def _revalidate_selected_classes(self, names):
        """换模型后校验类别筛选：selected_classes持久化的是类别id，换模型后
        id含义/数量可能完全不同——残留旧id集合会把新模型目标全部过滤掉
        （现象=预览一直0框）。交集保留，空则重置为全部类别"""
        sel = self.cfg.get("selected_classes")
        if sel is None:
            return
        valid = set(sel) & set(names.keys())
        if not valid:
            self.cfg["selected_classes"] = None
            self._schedule_save()
            self.log("[类别] 旧类别筛选与新模型不匹配——已重置为全部类别")
        elif valid != set(sel):
            self.cfg["selected_classes"] = valid
            self._schedule_save()
            kept = ", ".join(f"{k}.{names[k]}" for k in sorted(valid))
            self.log(f"[类别] 旧筛选已按新模型类别修正，保留：{kept}")
    def _save(self):
        """快照后写盘：遍历在锁内完成，文件IO在锁外——避免与cfg修改竞态"""
        try:
            with self.lock:
                snap = {k: (sorted(v) if isinstance(v, set) else v)
                        for k, v in self.cfg.items()
                        if k in DEFAULTS or k == "model_path"}
            save_settings(snap)
        except Exception:
            pass
    def _schedule_save(self):
        """防抖落盘：连续调参合并为0.5秒后一次写盘"""
        try:
            if self._save_timer is not None:
                self._save_timer.cancel()
        except Exception:
            pass
        self._save_timer = threading.Timer(0.5, self._save)
        self._save_timer.daemon = True
        self._save_timer.start()
    def flush_settings(self):
        """立即落盘待保存配置（退出前调用）"""
        try:
            if self._save_timer is not None:
                self._save_timer.cancel()
        except Exception:
            pass
        self._save_timer = None
        self._save()
    def load_model(self, path):
        """切换加载用户选择的ONNX模型（后台线程），完成后更新类别信息"""
        if self.running:
            self.log("[推理] 请先停止推理再切换模型")
            return
        if not os.path.isfile(path):
            self.log("[推理] 模型文件不存在")
            return
        self.state = "模型加载中"
        self.detector_ready = False
        self.model_error = None
        self.model_loading_path = path
        self.model_load_ts = time.perf_counter()
        self.model_load_stage = ""
        def work():
            try:
                self._ensure_trt_cache(path, self._model_progress)
                det = Detector(path, self.cfg["conf"], self.cfg.get("nms_iou", 0.45),
                               pipeline=self.pipeline, progress=self._model_progress)
                self.detector = det
                self.provider = det.provider
                self.model_info = {"names": det.names, "family": det.family}
                self._head_ids = head_class_ids(det.names)
                self.cfg["model_path"] = path
                self._revalidate_selected_classes(det.names)
                self._sync_capture_to_model()
                self.state = "空闲"
                el = int(time.perf_counter() - self.model_load_ts)
                self.log(f"[推理] 模型已切换：{det.family}，类别：{self._names_str()}（加载用时{el}秒）")
            except Exception as e:
                self.model_error = str(e)
                self.state = "模型加载失败"
                self.log(f"[推理] 模型加载失败：{e}")
            finally:
                self.detector_ready = True
                self.model_loading_path = None
                self.model_load_ts = 0.0
                # 同上：GC永久禁用（遍历原生互操作对象=原生崩溃），不再enable
                try:
                    import gc
                    gc.freeze()
                except Exception:
                    pass
        threading.Thread(target=work, daemon=True).start()
    def _names_str(self):
        if not self.model_info.get("names"):
            return "-"
        return ", ".join(f"{k}.{v}" for k, v in sorted(self.model_info["names"].items()))
    def start(self):
        if self.running:
            return
        # 模型未就绪立即返回（不再阻塞GUI线程等待60秒），按钮由GUI置灰
        if self._pipeline_err:
            self.state = "GPU管线初始化失败"
            self.log(f"[引擎] 无法启动：{self._pipeline_err}")
            return
        if self.model_error:
            self.state = "模型加载失败"
            self.log(f"[引擎] 无法启动：{self.model_error}")
            return
        if self.detector is None or not self.detector_ready:
            self.state = "模型加载中"
            self.log("[引擎] 模型仍在加载，就绪后再点「开始推理」")
            return
        try:
            self._init_backend()
        except Exception as e:
            self.state = "启动失败"
            self.log(f"[引擎] 启动失败：{e}")
            return
        self.running = True
        self.state = "运行中"
        self.start_ts = time.perf_counter()
        self.lock_time_total = 0.0
        if not getattr(self, "_tp_boost", False):
            _timer_resolution(True)
            self._tp_boost = True
        self._infer_ema = 0.0
        self._next_t = 0.0
        self.log("[引擎] 推理已启动，长按热键时启用跟随辅助（AimYolo原生算法：每帧直移目标中心）")
    def stop(self):
        if not self.running:
            return
        self.running = False
        self._cap_closed.wait(timeout=5.0)
        if getattr(self, "_tp_boost", False):
            _timer_resolution(False)
            self._tp_boost = False
        self.state = "空闲"
        self.boxes = []
        self.frame = None
        self.lock_flag = False
        # 注：此处禁止gc.collect()——刚关闭的捕获包装（WinRT/D3D互操作）
        # 是GC毒对象，遍历=原生崩溃（GC已永久禁用，见main.py/_load_model）
        self.log("[引擎] 推理已停止")
    def _init_backend(self):
        mode = self.cfg["backend"]
        if self.backend is not None and self.backend.name == ("罗技驱动" if mode == "logitech" else "SendInput"):
            return
        if mode == "logitech":
            dll = self.cfg["dll_path"]
            if not os.path.isfile(dll):
                self.log("[鼠标] 未找到 MouseControl.dll，已回退到 SendInput 后端")
                self.backend = SendInputBackend()
            else:
                self.backend = LogitechBackend(dll)
        else:
            self.backend = SendInputBackend()
    def toggle_preview(self, on):
        if on and not self.preview_on:
            self.preview_on = True
            self._preview_hidden = False   # 窗口重建默认可见
            self.preview_thread = threading.Thread(target=self._preview_loop, daemon=True)
            self.preview_thread.start()
            self.log("[预览] win32预览窗口已开启")
        elif not on and self.preview_on:
            self.preview_on = False
            if self.preview_thread is not None:
                self.preview_thread.join(timeout=2.0)
                self.preview_thread = None
            self._pv_hwnd = 0
            self._preview_hidden = False
            self.log("[预览] 预览窗口已关闭")
    def _toggle_preview_visible(self):
        """切换键（默认Tab）显隐预览窗口：隐藏=SW_HIDE；恢复=SW_SHOWNA
        （不激活窗口，不抢游戏焦点）"""
        hwnd = getattr(self, "_pv_hwnd", 0)
        if not hwnd:
            return
        try:
            self._preview_hidden = not self._preview_hidden
            ctypes.windll.user32.ShowWindow(hwnd, 0 if self._preview_hidden else 8)
            self.log("[预览] 窗口已隐藏（再按切换键恢复显示）" if self._preview_hidden
                     else "[预览] 窗口已恢复显示")
        except Exception:
            pass
    def set_classes(self, ids):
        with self.lock:
            self.cfg["selected_classes"] = set(int(i) for i in ids)
    def get_selected_classes(self):
        with self.lock:
            sel = self.cfg.get("selected_classes")
            return None if sel is None else set(sel)
    @staticmethod
    def _boost_current_thread(pin=0):
        """提升当前线程优先级；多核(≥8逻辑核)时绑定到高位逻辑核——
        游戏通常占用低位核，错开调度竞争降低推理/控制延迟抖动。
        再挂MMCSS 'Games' profile：Windows对游戏类线程的调度特赦
        （CPU预算内不降权、节拍不被系统繁忙时段挤占）——系统繁忙时
        拍频/延迟稳定性的关键，缺它GPU/CPU高负载下节拍照样抖"""
        try:
            k32 = ctypes.windll.kernel32
            # GetCurrentThread同样是64位伪句柄：restype不声明会被截成32位
            # c_int→SetThreadPriority/SetThreadAffinityMask收到无效句柄
            # （err=6）→线程优先级/绑核历史性静默失效
            k32.GetCurrentThread.restype = ctypes.c_void_p
            _th = ctypes.c_void_p(k32.GetCurrentThread())   # 按64位指针传参，避免c_int溢出
            k32.SetThreadPriority(_th, 2)   # THREAD_PRIORITY_HIGHEST
            try:
                _idx = ctypes.c_ulong()
                ctypes.windll.avrt.AvSetMmThreadCharacteristicsW("Games", ctypes.byref(_idx))
            except Exception:
                pass   # avrt缺失（老系统）不影响运行
            n = os.cpu_count() or 0
            if pin and n >= 8:
                k32.SetThreadAffinityMask(_th, 1 << (n - 1 - pin))
        except Exception:
            pass
    def _fire_click_async(self):
        """异步开枪：完整点击投递到专用点击线程（不阻塞检测帧循环）"""
        try:
            self._click_q.put_nowait(True)
        except Exception:
            pass

    def _click_worker(self):
        """专用点击线程：click_down→20ms→click_up。检测/控制线程只投递不等待"""
        while not self._exit.is_set():
            try:
                self._click_q.get(timeout=0.2)
            except queue.Empty:
                continue
            if self._exit.is_set():
                break
            b = self.backend
            if b is None:
                continue
            try:
                b.click_down()
                time.sleep(0.02)
                b.click_up()
            except Exception as e:
                t = time.perf_counter()
                if t - self._move_fail_t > 2.0:
                    self._move_fail_t = t
                    self.log(f"[鼠标] 点击失败：{e}")

    def _capture_worker(self):
        """常驻捕获线程：整个进程生命周期固定一个COM apartment，避免跨线程COM崩溃"""
        self._boost_current_thread(pin=0)
        cap = None
        while not self._exit.is_set():
            if not self.running:
                if cap is not None:
                    cap.close()
                    cap = None
                self._cap_closed.set()
                time.sleep(0.05)
                continue
            if cap is not None and (cap.monitor != self.cfg.get("monitor")
                                    or cap.size != int(self.cfg.get("capture_size", 448))
                                    or cap.capture_method != str(self.cfg.get("capture_method", "wgc"))):
                cap.close()
                cap = None
                self._cap = None
                self._cap_tried = set()   # 用户主动切换方式：重置已尝试集合
                time.sleep(0.05)
                continue
            if cap is None:
                try:
                    method = str(self.cfg.get("capture_method", "wgc"))
                    tried = getattr(self, "_cap_tried", None) or set()
                    if method in tried and len(tried) < 2:
                        # 首选方式已在本轮被证实异常，切换另一种（WGC<->DXGI）
                        method = "dxgi" if method == "wgc" else "wgc"
                        self.log(f"[捕获] 自动切换捕获方式: {method}")
                    cap = ScreenCapture(size=self.cfg["capture_size"],
                                        offset=(int(self.cfg.get("crosshair_dx", 0)),
                                                int(self.cfg.get("crosshair_dy", 0))),
                                        monitor=self.cfg.get("monitor"),
                                        pipeline=self.pipeline,
                                        capture_method=method)
                    cap.open()
                    self.capture_mode = cap.mode_desc
                    self._cap = cap
                    self._cap_closed.clear()
                except Exception as e:
                    self.log(f"[捕获] GPU捕获初始化失败：{e}，0.2秒后重试")
                    cap = None
                    time.sleep(0.2)
                    continue
            if cap.broken:
                tried = getattr(self, "_cap_tried", None)
                if tried is None:
                    tried = set()
                tried.add(cap.capture_method)
                self._cap_tried = tried
                self.log(f"[捕获] {cap.broken}（{cap.capture_method}）")
                cap.close()
                cap = None
                self._cap = None
                if len(tried) >= 2:
                    self.log("[捕获] WGC与DXGI均在本机异常——系统捕获层不可用，已停止")
                    self._force_stop()
                    return
                time.sleep(0.3)
                continue
            if getattr(cap, "dxgi", None) is not None and not cap.dxgi.ok:
                cap.close()
                cap = None
                time.sleep(0.2)
                continue
            try:
                self._capture_once(cap)
            except Exception as e:
                self.log(f"[引擎] 捕获线程异常：{e}")
                time.sleep(0.05)
        if cap is not None:
            cap.close()
        self._cap = None
    def _capture_once(self, cap):
        t0 = time.perf_counter()
        new_frame = False
        if cap.gpu_mode:
            # GPU直通零拷贝。检测帧率严格按设定值运转（不随屏幕刷新率降速）：
            # 每个tick都对管线常驻纹理真实推理一次——有新帧用新画面，重复帧
            # 用上一帧画面（纹理未变=同一画面，同样是真实推理）。
            # 设置的帧率是多少，实际推理速率就是多少。
            # 跟随/瞬狙/触发仍只处理新帧（画面变化才有控制意义，见下）
            new_frame = cap.grab_gpu()
            if new_frame:
                self.region = dict(cap.region)
            if getattr(self.pipeline, "tex", None):
                try:
                    dets, ms = self.detector.infer_gpu(self.pipeline)
                    self._last_ms = ms
                except Exception as e:
                    self.log(f"[GPU] 管线故障：{e}——推理已停止")
                    self._force_stop()
                    return
            else:
                time.sleep(0.002)   # 首帧尚未到达：等捕获出图
                return
            # 预览回读：新帧即回读，但限频60Hz——readback的CopyResource+Map会
            # 强制GPU同步，捕获率240Hz时逐帧回读会在热循环里叠加同步开销。
            # 发布率即预览有效帧率（单层节流语义不变），60fps预览足够流畅。
            # 无新帧500ms兜底（抓帧链路坏死时预览不永久黑屏）
            pb_now = time.perf_counter()
            if self.preview_on and ((new_frame and pb_now - getattr(self, "_pb_t", 0.0) >= 0.0155)
                                    or pb_now - getattr(self, "_pb_t", 0.0) > 0.5):
                self._pb_t = pb_now
                frame = cap.readback()
            else:
                frame = None
        else:
            # 按用户决策：GPU直通是唯一路径，不处于零拷贝模式即拒绝（不回退CPU）
            self.log("[GPU] 捕获未处于零拷贝模式——拒绝推理（不回退CPU）")
            self._force_stop()
            return
        sel = self.cfg.get("selected_classes")
        _hid = getattr(self, "_head_ids", set()) or set()
        if sel is not None:
            # 头框始终保留参与同人合并：瞄头=精准核心，不受勾选过滤——
            # 勾选决定"哪些人可选为目标"，不决定瞄点用不用头（用户实战
            # 反馈精准度低的根因：只勾body时头框在合并前被丢，瞄头退化为
            # 瞄胸口）。head-only的组（此人无任何勾选类框）在合并后按
            # "头类未勾选→丢弃"处理，维持"不勾头不锁只露头的人"语义
            dets = [d for d in dets if d[5] in sel or d[5] in _hid]
        # —— AimYolo原生跟随算法（github.com/Aa-bN/AimYolo）+ 可调参数 ——
        #    每个新检测帧选目标（最近中心/最高置信度），跟随点=框内Y偏移位置。
        #    鼠标速度1.0=SendInput绝对坐标直达（AimYolo原生，无需光标位置）；
        #    <1.0或罗技后端=按光标当前位置每帧走差值百分比（连续帧几何收敛，
        #    等效平滑）。FOV限制选目标范围；死区防框抖动微颤。
        now = time.perf_counter()
        if new_frame:
            rx, ry = self.region["left"], self.region["top"]
            w_, h_ = self.region["width"], self.region["height"]
            avk = int(self.cfg.get("vk", 0x06) or 0)
            # 触发热键2（腰射双键）：与热键1任一按下即触发跟随。
            # 场景：腰射玩家按左键开枪也要跟随，机瞄玩家按右键——双键都设，
            # 同一局内腰射/开镜两种打法都能触发
            avk2 = int(self.cfg.get("vk2", 0) or 0)
            aim_keys = [k for k in (avk, avk2) if k]
            aiming = (bool(aim_keys) and self.aim_enabled
                      and any(key_pressed(k) for k in aim_keys)
                      and self._window_ok()
                      and not self._calibrating)
            # —— 瞬狙辅助：独立开关+热键。语义=出现目标→一步吸附→
            #    确认吸上才开一枪（闭环判定防空枪）。优先级高于常规跟随——
            #    松开瞬狙键回落到跟随。热键与跟随键/已启用的触发键相同则
            #    瞬狙永不生效（防呆：避免按跟随键误入直满吸附模式）——
            svk = int(self.cfg.get("snap_vk", 0) or 0)
            tvk_conflict = (bool(self.cfg.get("trigger_enabled", False))
                            and svk == int(self.cfg.get("trigger_vk", 0) or 0))
            snapping = (bool(self.cfg.get("snap_enabled", False)) and bool(svk)
                        and svk not in aim_keys and not tvk_conflict
                        and key_pressed(svk)
                        and self._window_ok()
                        and not self._calibrating)
            if dets:
                fov = float(self.cfg.get("snap_fov_radius" if snapping else "fov_radius", 0.0) or 0.0)
                if fov > 0:
                    dets = [d for d in dets
                            if ((d[0] + d[2]) / 2.0 - w_ / 2.0) ** 2
                            + ((d[1] + d[3]) / 2.0 - h_ / 2.0) ** 2 <= fov * fov]
                if snapping:
                    sconf = float(self.cfg.get("snap_conf", 0.0) or 0.0)
                    if sconf > 0:
                        dets = [d for d in dets if d[4] >= sconf]
            best = None
            grp = None
            groups = []
            if dets:
                # —— 同人部位合并：头/胸两框属于同一人，并组后按"人"跟踪，
                #    消除两框互相抢锁导致的瞄点头/胸上下乱跳（用户反馈：
                #    同时勾选头部+胸部后一会锁头一会锁胸）——
                groups = merge_person_groups(dets, self._head_ids)
                if sel is not None and not (_hid & set(sel)):
                    # 头类未勾选：丢弃head-only组（无body框的人=只露头不锁）
                    groups = [g for g in groups
                              if any(p[5] in sel for p in g["parts"])]
            if groups:
                gboxes = [g["box"] for g in groups]
                strat = self.cfg.get("snap_strategy" if snapping else "strategy", "最近中心")
                # 连续性判定（两种策略共用）：锁定目标的并集框仍在（IoU≥门槛）
                # →续锁；有锁但续锁失败=锁定目标本帧闪断→进入容忍期(hold)。
                # 注意不能用 _miss>0 判定容忍期：上一帧成功选择已把 _miss 清零，
                # 闪断第一帧 hold 必须为真——否则闪断第一帧就会把80px内的旁人
                # 抓走（"第一个人没打死就拉枪到第二个人、来回跳"的第一跳）
                had_lock = self._tracker.lock_box is not None
                cont = None
                if had_lock:
                    bi, bj = 0.0, -1
                    for j, b in enumerate(gboxes):
                        iou = self._tracker.box_iou(b, self._tracker.lock_box)
                        if iou > bi:
                            bi, bj = iou, j
                    if bj >= 0 and bi >= self._tracker.iou_gate:
                        cont = bj
                hold = had_lock and cont is None
                if cont is not None:
                    # 锁定目标还在：两种策略共同语义——继续跟，不被更高置信
                    # 度/更近准星的其他人抢走
                    best = gboxes[cont]
                elif hold:
                    # 容忍期：只允许原目标回收（select内IoU或动态近距回捡，
                    # 原目标快速移动闪断一帧仍可接上），绝不抓旁人、
                    # 绝不重选——宁停一拍不切目标。
                    # 回收圈=上一帧实际移动量×K+24px抖动余量：吸附强时
                    # （aim_speed×K大）单帧收敛位移可达60px+，固定40px圈
                    # 会把正在正常收敛的原目标拒收→连续miss→reset重锁→
                    # 实战闪断丢锁。旁人框位移不受我们鼠标影响，圈外必挡
                    _mv = getattr(self, "_mv_1ago", None)
                    if _mv is not None:
                        _k2 = max(float(self.cfg.get("sens_k", 1.0) or 1.0),
                                  float(getattr(self, "_k_est", 0.0) or 0.0))
                        _span = ((_mv[0] ** 2 + _mv[1] ** 2) ** 0.5) * _k2
                    else:
                        _span = 0.0
                    best = self._tracker.select(
                        gboxes, w_, h_, sticky=False, hold=True,
                        recover_gate=max(40.0, _span + 24.0))
                elif strat == "最高置信度":
                    gi = max(range(len(groups)),
                             key=lambda i: max(p[4] for p in groups[i]["parts"]))
                    best = gboxes[gi]
                else:
                    # 目标连续性/选择逻辑在 core/tracker.py（IoU匹配→中心距
                    # 迟滞→最近准星三级回退，独立模块可单测）。
                    # sticky：准星已吸在上一目标锁定圈内→重选按"距上一帧位置
                    # 最近"而非"距准星最近"——两个敌人距准星远近接近时按准星
                    # 选=每帧交替胜出=跟随点110px来回甩吸不住（实测13:54日志）
                    sticky = False
                    _tp = self._tracker.pos
                    if _tp is not None:
                        _sdx = _tp[0] - w_ / 2.0
                        _sdy = _tp[1] - h_ / 2.0
                        sticky = (_sdx * _sdx + _sdy * _sdy) \
                            < float(self.cfg.get("snap_lock_radius" if snapping else "lock_radius", 15.0)) ** 2
                    best = self._tracker.select(gboxes, w_, h_, sticky=sticky, hold=False)
                if best is not None:
                    grp = groups[next(i for i, b in enumerate(gboxes) if b is best)]
            if best is not None:
                self._miss = 0   # 重新检出：漏检容忍计数归零
                # 跟踪状态（速度EMA/锁定框/预测偏移）在 core/tracker.py 维护
                self._tracker.update(best, now)
                dxp, dyp = self._tracker.predict_offset(
                    enabled=bool(self.cfg.get("snap_aim_predict" if snapping else "aim_predict", True)),
                    fps=self._nfps or self.fps,
                    infer_ms=getattr(self, "_infer_ema", 0.0),
                    extra_ms=float(self.cfg.get("predict_extra_ms", 16.0) or 0.0))
                # 跟随点Y偏移：-0.5=框顶 0=中心 +0.5=框底
                off = max(-0.5, min(0.5, float(self.cfg.get("aim_offset_y", 0.0) or 0.0)))
                # —— 部位瞄点（确定性优先级）：组内有头框必瞄头，绝不头/胸
                #    来回切；头框闪断→150ms宽限内冻结瞄点（宁停一拍不跳），
                #    超时回落身体部位（目标缩进掩体后继续跟胸，不死盯空位）
                aim_box = grp["head"] or grp["body"] or grp["box"]
                freeze = False
                if grp["head"] is not None:
                    self._tracker.aiming_head = True
                    self._tracker.aim_head_ts = now
                elif getattr(self._tracker, "aiming_head", False):
                    if now - self._tracker.aim_head_ts <= 0.15:
                        freeze = True
                    else:
                        self._tracker.aiming_head = False
                if freeze and self._tracker.aim_pt is not None:
                    bx, by = self._tracker.aim_pt   # 头闪断宽限期：沿用上次瞄点不动
                else:
                    bx = (aim_box[0] + aim_box[2]) / 2.0 + dxp
                    by = aim_box[1] + (aim_box[3] - aim_box[1]) * (0.5 + off) + dyp
                    # 瞄点门控EMA平滑（用户实战反馈"不稳"的解）：YOLO框
                    # 逐帧±2~5px抖动经K换算传给鼠标=小幅拉扯。
                    # 门控：瞄点帧间变化>6px=收敛/追踪/切换（系统运动）→
                    # 不平滑——闭环收敛期任何滤波都会引入相位滞后→鼠标按
                    # 过时瞄点继续推→过冲震荡（仿真实测：静止EMA让收敛期
                    # 瞄点滞后10px+，把已到位的目标推过头再拉回）；≤6px=
                    # 静止段的框抖→EMA压抖（输出std×0.65，deadzone自然
                    # 吸收），α=新值权重
                    sa = float(self.cfg.get("aim_smooth", 0.6) or 0.0)
                    if 0.001 < sa < 1.0:
                        pxa = getattr(self, "_aim_sx", None)
                        pya = getattr(self, "_aim_sy", None)
                        if pxa is None or ((bx - pxa) ** 2 + (by - pya) ** 2) > 36.0:
                            self._aim_sx, self._aim_sy = bx, by
                        else:
                            self._aim_sx = pxa + (bx - pxa) * sa
                            self._aim_sy = pya + (by - pya) * sa
                        bx, by = self._aim_sx, self._aim_sy
                    self._tracker.aim_pt = (bx, by)
                ex, ey = bx - w_ / 2.0, by - h_ / 2.0
                dist = (ex * ex + ey * ey) ** 0.5
                self.target_err = dist
                lr = float(self.cfg.get("snap_lock_radius" if snapping else "lock_radius", 15.0))
                self.lock_flag = (aiming or snapping) and dist < lr
                self.state = ("跟随已关闭" if not self.aim_enabled
                              else "瞬狙中" if snapping
                              else "已跟随" if self.lock_flag
                              else "跟随中" if aiming else "搜索目标")
                # 滞回锁定v3——观察窗判据（物理正确，磁吸与防晃统一）：
                # 吸上（dist<死区）后进入保持态；误差落在死区~3倍死区之间时
                # 不猜来源，开3帧观察窗：抖动会回摆到死区内（继续保持静止），
                # 玩家拉拽/目标移动不回摆（50ms后解除跟随拉回=磁吸）。
                # 单帧幅度判据不可行：±3px抖动的帧间差与玩家轻挪幅度重叠，
                # 无论阈值多少都会误伤（v2实测：burst误触发26/110帧晃动回归）
                dz = float(self.cfg.get("snap_deadzone" if snapping else "deadzone", 2.0))
                if not (aiming and dist < lr * 4):
                    self._lock_hold = False   # 未按键或误差远离：保持态必然解除
                    self._hold_pending = 0
                if dist < dz:
                    self._lock_hold = True
                    self._hold_pending = 0
                elif dist > dz * 3.0:
                    self._lock_hold = False
                    self._hold_pending = 0
                elif self._lock_hold:
                    self._hold_pending = getattr(self, "_hold_pending", 0) + 1
                    if self._hold_pending >= 3:
                        self._lock_hold = False   # 3帧未回摆：非抖动，解除拉回
                        self._hold_pending = 0
                if snapping and not freeze:
                    # 瞬狙瞄点独立：默认瞄点框顶（爆头线），不随跟随「跟随点Y偏移」；
                    # 勾了头类时瞄头框顶部（部位合并后的确定性瞄点）
                    off_s = max(-0.5, min(0.5, float(self.cfg.get("snap_offset_y", -0.5))))
                    if aim_box is grp["head"]:
                        # 头框的"框顶"=发顶：框顶语义(爆头线)只为body框设计，
                        # 头框瞄中心才是爆头点（框顶会打在头顶偏上）
                        off_s = 0.0
                    ey = (aim_box[1] + (aim_box[3] - aim_box[1]) * (0.5 + off_s)) - h_ / 2.0 + dyp
                    dist = (ex * ex + ey * ey) ** 0.5
                    # 瞬狙：先判定吸上（本帧误差=上一帧移动的闭环结果）开枪。
                    # 吸附用自适应增益：起步保守试探，正常收敛逐帧加速到
                    # 「瞬狙速度」上限；过冲翻转则强力减半。移动后用增益换算
                    # 预估新误差，已进吸上范围且K已被收敛验证→同帧立即开枪
                    # （省1检测帧≈17ms@60Hz）
                    k_gain = max(0.1, float(self.cfg.get("snap_k", 1.0) or 1.0))
                    spd_cap = max(0.2, float(self.cfg.get("snap_speed", 1.0) or 1.0))
                    cool = max(0.0, float(self.cfg.get("snap_interval_ms", 400.0)) / 1000.0)
                    now = time.perf_counter()
                    on_cool = now - getattr(self, "_snap_last", 0.0) < cool
                    pe_x = getattr(self, "_snap_px", 0.0)
                    ag = getattr(self, "_snap_ag", 0.4)
                    if dist > 4.0 and pe_x * ex < -1.0:      # 过冲翻转→减半
                        ag = max(0.08, ag * 0.45)
                    elif dist > 20.0 and pe_x * ex > 0.0 and abs(ex) < abs(pe_x):
                        ag = min(spd_cap, ag * 1.8)          # 正常收敛且尚远→加速
                    self._snap_ag = ag
                    self._snap_px = ex

                    def _snap_fire():
                        self._fire_click_async()   # 点击放专用线程：检测帧循环不再被20ms阻塞
                    if dist < 12.0:
                        if not on_cool:
                            try:
                                _snap_fire()
                            except Exception as e:
                                if now - getattr(self, "_snap_last", 0.0) > 2.0:
                                    self.log(f"[瞬狙] 点击失败：{e}")
                            self._snap_last = now
                        # 吸上保持：不再移动（临界区拉扯是震荡根源之一）
                    else:
                        sc = min(ag, spd_cap)
                        if on_cool:
                            sc = 0.0   # 开枪后坐恢复期完全冻结移动——
                                       # 游戏后坐恢复本身在回拉准星，
                                       # 我们再修误差=两个力对着拉=晃动。
                                       # 让后坐走完，冷却结束再重新吸附。
                        dxm, dym = ex * sc / k_gain, ey * sc / k_gain
                        if self.cfg.get("invert_y"):
                            dym = -dym
                        self._res_x = getattr(self, "_res_x", 0.0) + dxm
                        self._res_y = getattr(self, "_res_y", 0.0) + dym
                        sx, sy = int(self._res_x), int(self._res_y)
                        self._res_x -= sx
                        self._res_y -= sy
                        if sx or sy:
                            self.backend.move(sx, sy)
                        # 同帧预判：按增益换算移动后新误差，已吸上且K经过收敛
                        # 验证（增益已达上限=无翻转史）→ 立即开枪不等下一帧
                        est_x = ex - dxm * k_gain
                        est_y = ey - dym * k_gain
                        if (not on_cool and ag >= spd_cap - 0.01
                                and (est_x * est_x + est_y * est_y) < 144.0):
                            try:
                                _snap_fire()
                            except Exception as e:
                                self.log(f"[瞬狙] 点击失败：{e}")
                            self._snap_last = now
                elif aiming and not freeze and dist >= dz \
                        and not getattr(self, "_lock_hold", False):
                    # 鼠标速度：1.0=每帧直满；<1.0=每帧朝目标走剩余误差的百分比
                    spd = min(1.0, max(0.05, float(self.cfg.get("aim_speed", 1.0))))
                    # 视角增益K：鼠标移动1px时目标在屏幕上反向移动的像素数
                    # （由游戏灵敏度/FOV/分辨率决定）。步长=误差/K：
                    # K=游戏真实增益时每帧一步到位（spd=1.0零过冲完美吸附）
                    k_gain = max(0.1, float(self.cfg.get("sens_k", 1.0) or 1.0))
                    # sens_k自动标定（吸附震荡/甩飞的根本解）：本软件每次发出
                    # 的移动量已知，画面里目标反向位移可测——每帧都是一次K的
                    # 闭环测量。样本=两帧测量差÷期间两次移动的合成投影：
                    #   k_sample = -((aim_t-aim_t-2)·(mv_t-1+mv_t-2))/|mv合成|²
                    # 延迟buf下单帧样本实际跨两次移动——单帧除会系统性高估
                    # 2倍（实测K_est冲到3.06≈2×1.4实锤）。EMA收敛后固定增益
                    # 即几何单调收敛——K标定偏差才是吸附震荡的根源。v1的自适应
                    # 增益在2帧回路延迟下与振荡相位错位反而助长震荡/卡死
                    # （按住键纹丝不动），已撤销
                    a2 = getattr(self, "_aim_2ago", None)
                    m1 = getattr(self, "_mv_1ago", None)
                    m2 = getattr(self, "_mv_2ago", None)
                    k_user = k_gain
                    if a2 is not None and m1 is not None and m2 is not None:
                        sx_ = m1[0] + m2[0]
                        sy_ = m1[1] + m2[1]
                        denom = sx_ * sx_ + sy_ * sy_
                        # 位移信号量级门槛：闭环下画面位移≈K×移动量；目标
                        # 静止时位移只剩框抖噪声(±2~5px)——k_sample=纯噪声
                        # →k_est慢漂→步长失真→吸附变肉（实战"吸附弱"源头
                        # 之一）。位移<0.3×期望量级=无闭环信号，拒采
                        _disp = ((bx - a2[0]) ** 2 + (by - a2[1]) ** 2) ** 0.5
                        _expect = k_user * (denom ** 0.5)
                        if denom > 9.0 and _disp > 0.3 * _expect:
                            k_sample = -((bx - a2[0]) * sx_ + (by - a2[1]) * sy_) / denom
                            # 域限制剔除目标跳变帧（110px甩动会给荒谬样本）
                            if 0.05 < k_sample < 8.0:
                                k_est = getattr(self, "_k_est", k_user)
                                alpha = 0.3 if getattr(self, "_k_n", 0) < 25 else 0.1
                                self._k_est = k_est + (k_sample - k_est) * alpha
                                self._k_n = getattr(self, "_k_n", 0) + 1
                                # 收敛结果偏离用户标定值2.5倍以上不采信（异常保护）
                                if abs(self._k_est - k_user) < 2.5 * k_user:
                                    k_gain = max(0.1, self._k_est)
                    # aim历史滚动（mv滚动在移动执行后）
                    self._aim_2ago = getattr(self, "_aim_1ago", None)
                    self._aim_1ago = (bx, by)
                    try:
                        if spd >= 0.999 and k_gain <= 1.001 \
                                and isinstance(self.backend, SendInputBackend):
                            self.backend.move_abs(rx + bx, ry + by)  # AimYolo原生绝对直达（仅K≈1低灵敏度稳）
                            # 绝对直达无相对移动量：mv滚动置零占位（K标定自动跳过无样本帧）
                            self._mv_2ago = self._mv_1ago
                            self._mv_1ago = (0.0, 0.0)
                        else:
                            # 步长基准=目标相对准星(区域中心)的屏幕误差——
                            # 绝不读光标位置：raw input游戏会把OS光标推到屏幕
                            # 边缘，按它算差值=步长巨大方向错乱=吸附甩飞
                            dxm, dym = ex * spd / k_gain, ey * spd / k_gain
                            # 曲线平滑：二次贝塞尔弧线（P0=准星, P2=瞄点, 控制点=
                            # 中点+垂直偏移）。每帧重规划+进度按 步长/弧长 推进——
                            # 闭环天然适应目标移动/切换；只弯方向不改步长，直线
                            # 收敛语义（K标定/单调不过冲）完整保留
                            stg = float(self.cfg.get("curve_strength", 0.18) or 0.0)
                            if self.cfg.get("curve_enabled", True) and stg > 0.001 \
                                    and dist > 12.0:
                                ux, uy = ex / dist, ey / dist
                                # 误差方向突变(夹角>45°)/目标切换：进度归零重起步
                                if (ux * getattr(self, "_curve_ux", 0.0)
                                        + uy * getattr(self, "_curve_uy", 0.0)) < 0.7:
                                    self._curve_t = 0.0
                                self._curve_ux, self._curve_uy = ux, uy
                                t0 = min(max(getattr(self, "_curve_t", 0.0), 0.0), 1.0)
                                c1x = ex * 0.5 + uy * dist * stg   # 固定手性：视觉左弯
                                c1y = ey * 0.5 - ux * dist * stg
                                arc = 0.5 * ((c1x * c1x + c1y * c1y) ** 0.5
                                             + ((ex - c1x) ** 2 + (ey - c1y) ** 2) ** 0.5
                                             + dist)   # 弧长≈(两边+弦)/2
                                b0x = 2.0 * (1.0 - t0) * t0 * c1x + t0 * t0 * ex
                                b0y = 2.0 * (1.0 - t0) * t0 * c1y + t0 * t0 * ey
                                t1 = t0 + (dist * spd / k_gain) / arc
                                if t1 >= 1.0:   # 弧走完：残余直线直达瞄点
                                    dxm, dym = ex - b0x, ey - b0y
                                    self._curve_t = 0.0
                                else:           # 弧上推进：位移=B(t1)-B(t0)（切向）
                                    dxm = 2.0 * (1.0 - t1) * t1 * c1x + t1 * t1 * ex - b0x
                                    dym = 2.0 * (1.0 - t1) * t1 * c1y + t1 * t1 * ey - b0y
                                    self._curve_t = t1
                            if self.cfg.get("invert_y"):
                                dym = -dym
                            # 亚像素残差累积：每帧<1px时直接int会截成0发不出
                            self._res_x = getattr(self, "_res_x", 0.0) + dxm
                            self._res_y = getattr(self, "_res_y", 0.0) + dym
                            sx, sy = int(self._res_x), int(self._res_y)
                            self._res_x -= sx
                            self._res_y -= sy
                            if sx or sy:
                                self.backend.move(sx, sy)
                            # mv历史滚动：存实际发出的相对移动向量（供下帧K标定）
                            self._mv_2ago = self._mv_1ago
                            self._mv_1ago = (dxm, dym)
                    except Exception as e:
                        if now - self._move_fail_t > 2.0:
                            self._move_fail_t = now
                            self.log(f"[鼠标] 移动失败：{e}")
                if now - self._diag_t > 0.25:
                    self._diag_t = now
                    self.log(f"[跟随] 目标=({rx + bx:.0f},{ry + by:.0f}) "
                             f"距离={dist:.0f}px {'发射' if aiming else '待机'}")
            else:
                self.lock_flag = False
                # 漏检容忍：目标短暂遮挡/闪断1~3帧时保留锁定状态——下帧目标
                # 回来IoU续锁成功（实测13:54日志：漏检1帧即reset→重选跳到
                # 110px外的另一目标=跟随点甩动吸不住）。连续漏检超4帧才清状态
                self._miss = getattr(self, "_miss", 0) + 1
                if self._miss <= 3:
                    self.state = ("跟随已关闭" if not self.aim_enabled
                                  else "搜索目标" if aiming else "运行中")
                else:
                    self._tracker.reset()  # 目标消失：锁定框/速度/时间戳全部失效
                    self._miss = 0   # 重置后下帧允许全新选择（hold只在有锁定状态时生效）
                    self._lock_hold = False  # 滞回保持态一并解除（新目标重新吸附）
                    self._aim_2ago = None  # K标定样本链失效（跨目标样本会污染估计）
                    self._mv_1ago = None
                    self._mv_2ago = None
                    self._curve_t = 0.0    # 曲线进度一并清零，防下次带旧进度斜切
                    self.state = ("跟随已关闭" if not self.aim_enabled
                                  else "搜索目标" if aiming else "运行中")
            if not snapping:   # 瞬狙增益状态只在按住期间保留，松开即重置
                self._snap_ag = 0.4
                self._snap_flip = 0
                self._snap_px = 0.0
            dtn = now - self._last_nframe
            if dtn > 0:
                # 新帧率（画面更新率）：仅目标预测补偿使用，与推理速率无关
                self._nfps = 0.9 * self._nfps + 0.1 * (1.0 / min(dtn, 0.5))
            self._last_nframe = now
        dt = now - self._last_tick
        # 帧率显示=实际推理速率：每个tick都真实推理，达到设定值即正常
        self.fps = 0.9 * self.fps + 0.1 * (1.0 / max(min(dt, 0.5), 0.001))
        self._last_tick = now
        self.infer_ms = ms
        with self.lock:
            if new_frame:
                self.num_dets = len(dets)
                self.boxes = dets
            # 回读失败（Map偶发错）时保留上一帧：预览不出现黑屏跳变
            if self.preview_on and frame is not None:
                self.frame = frame
                self.frame_seq += 1
        # —— 推理耗时EMA（预测补偿/状态栏耗时显示用）——
        ema = self._infer_ema
        self._infer_ema = ms if ema <= 0.0 else ema * 0.9 + ms * 0.1
        # 拍频：严格按用户设置的检测帧率运转——不随屏幕刷新率、不随负载降速，
        # 设定值是多少实际就跑多少（GPU扛不住时推理自然变慢，帧率如实反映）。
        # 绝对时刻累加对齐，落后则重新对齐——防单帧超时后连跑不睡眠（拍频失效）
        tick_hz = max(30.0, float(self.cfg.get("detect_fps", 240)))
        self._next_t += 1.0 / tick_hz
        now2 = time.perf_counter()
        if self._next_t < now2:
            # 单帧耗时超预算（已落后于设定节拍）：不补睡眠、立即跑下一帧——
            # 实际帧率=GPU能跑多快就多快。若此处仍睡满整个节拍周期，
            # 每帧会被额外拖长1/tick_hz（实测10ms推理+8ms睡眠→49fps）
            self._next_t = now2
        d = self._next_t - now2
        if d > 0:
            time.sleep(d)   # timeBeginPeriod(1)下精度~1ms，无需自旋（自旋持GIL会拖慢控制线程）

    def calibrate_sens_k(self, on_done=None):
        """K值自动标定：推理+预览运行中，向右发一次固定200px鼠标位移，
        相位相关测量两帧场景偏移量 → K=偏移px/200。后台线程执行。"""
        if not self.running or self.backend is None:
            self.log("[标定] 需推理运行中：先开始推理并开启预览，进入游戏画面后再标定")
            if on_done:
                on_done(None)
            return
        if not self.preview_on or self.frame is None:
            self.log("[标定] 请先开启预览（标定需要读取预览帧）再点击标定")
            if on_done:
                on_done(None)
            return
        if self._calibrating:
            return
        self._calibrating = True   # 标定期间暂停跟随移动，避免干扰测量
        self.log("[标定] 开始：过程中视角会自动小幅移动，请保持游戏画面静止…")
        def work():
            try:
                k = self._calib_measure()
                if k is not None:
                    raw = k
                    k = round(max(0.5, min(6.0, k)), 2)
                    self.update_cfg("sens_k", k)
                    tip = f"（原始测量{raw:.2f}，超出滑条范围已截断）" if raw != k else ""
                    self.log(f"[标定] 完成：视角增益K={k:.2f} {tip}"
                             "——鼠标速度建议调回1.0体验一步吸附")
                if on_done:
                    on_done(k)
            except Exception as e:
                self.log(f"[标定] 失败：{e}")
                if on_done:
                    on_done(None)
            finally:
                self._calibrating = False
        threading.Thread(target=work, daemon=True).start()
    def _grab_frame_copy(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else None
    def _calib_measure(self):
        """3次采样取中位数：移鼠标200px → 120ms后取帧 → phaseCorrelate测场景横向偏移"""
        samples = []
        for _ in range(3):
            fA = self._grab_frame_copy()
            if fA is None:
                raise RuntimeError("预览帧不可用")
            self.backend.move(200, 0)
            time.sleep(0.12)   # 等游戏渲染出移动后的画面（≥2帧@60Hz）
            fB = self._grab_frame_copy()
            if fB is None:
                raise RuntimeError("预览帧不可用")
            gA = cv2.cvtColor(fA, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gB = cv2.cvtColor(fB, cv2.COLOR_BGR2GRAY).astype(np.float32)
            h, w = gA.shape
            m = int(min(h, w) * 0.2)   # 裁中心60%：边缘HUD/黑边不参与相关
            gA, gB = gA[m:h - m, m:w - m], gB[m:h - m, m:w - m]
            (sx, sy), resp = cv2.phaseCorrelate(gB, gA)
            if resp < 0.15 or abs(sx) < 1.0:
                raise RuntimeError("场景无明显变化——请在游戏内（非菜单/静止画面）标定")
            samples.append(abs(sx) / 200.0)
            time.sleep(0.08)
        samples.sort()
        return samples[1]
    def apply_profile(self, name):
        """载入配置档案：档案内已知键全部覆盖当前cfg并落盘"""
        data = load_profile(name)
        if not data:
            self.log(f"[档案] 档案不存在：{name}")
            return False
        with self.lock:
            for k, v in data.items():
                if k in DEFAULTS:
                    if k == "selected_classes" and isinstance(v, list):
                        v = set(int(i) for i in v)
                    self.cfg[k] = v
            det = self.detector
        if det is not None:
            det.conf = float(self.cfg.get("conf", 0.45))
            det.nms_iou = float(self.cfg.get("nms_iou", 0.45))
        self._save()
        self.log(f"[档案] 已载入：{name}")
        return True
    def save_profile(self, name):
        with self.lock:
            snap = {k: (sorted(v) if isinstance(v, set) else v)
                    for k, v in self.cfg.items() if k in DEFAULTS}
        save_profile(name, snap)
        self.log(f"[档案] 已保存：{name}")
    def delete_profile(self, name):
        delete_profile(name)
        self.log(f"[档案] 已删除：{name}")

    def _control_worker(self):
        """辅助热键线程：紧急停止/跟随开关/预览显隐（跟随发射已并入检测帧循环）"""
        self._boost_current_thread(pin=1)
        while not self._exit.is_set():
            # 紧急停止热键：推理中按下立即终止（未设置/VK0不启用——
            # GetAsyncKeyState(0)恒返回按下态，不过滤会在启动瞬间误触发）
            pvk = int(self.cfg.get("panic_vk", 0x23) or 0)
            if self.running and pvk and key_pressed(pvk):
                self._force_stop()
                continue
            if not self.running:
                time.sleep(0.05)
                self._aim_vk_prev = False
                continue
            # —— 跟随辅助开关快捷键：按下切换（边沿触发，仅推理运行中生效）——
            with self.lock:
                avk = int(self.cfg.get("aim_enable_vk", 0) or 0)
            if avk:
                pa = key_pressed(avk)
                if pa and not self._aim_vk_prev:
                    self.aim_enabled = not self.aim_enabled
                    self.log("[开关] 跟随辅助已{}（{}）".format(
                        "开启" if self.aim_enabled else "关闭",
                        self.cfg.get("aim_enable_name", "")))
                self._aim_vk_prev = pa
            else:
                self._aim_vk_prev = False
            # —— 触发辅助（自动开枪）：按住触发键 + 准星(区域中心)落在所选
            #    类别目标框内 → 自动左键点击；间隔=触发间隔参数 ——
            with self.lock:
                tg_on = bool(self.cfg.get("trigger_enabled"))
                tvk = int(self.cfg.get("trigger_vk", 0) or 0)
                tdel = max(0.01, float(self.cfg.get("trigger_delay_ms", 50)) / 1000.0)
                # 受跟随辅助总开关(aim_enabled)联动：总开关关闭=触发辅助一并停用
                tg_boxes = list(self.boxes) if (tg_on and tvk and self.backend
                                                and self.aim_enabled) else None
                tg_region = (self.region.get("width", 0), self.region.get("height", 0))
            fired = False
            if tg_on and tvk and key_pressed(tvk) and tg_boxes and tg_region[0]:
                sel = self.cfg.get("selected_classes")
                cx, cy = tg_region[0] / 2.0, tg_region[1] / 2.0
                for b in tg_boxes:
                    if sel is not None and b[5] not in sel:
                        continue
                    if b[0] - 3 <= cx <= b[2] + 3 and b[1] - 3 <= cy <= b[3] + 3:
                        fired = True
                        break
            if fired and (not self._trig_active
                          or time.perf_counter() - self._trig_last >= tdel):
                try:
                    self.backend.click_down()
                    time.sleep(0.02)
                    self.backend.click_up()
                except Exception as e:
                    if time.perf_counter() - self._trig_last > 2.0:
                        self.log(f"[触发] 点击失败：{e}")
                self._trig_last = time.perf_counter()
            self._trig_active = fired
            # —— 预览窗口显隐切换键（边沿触发，固定Tab；仅预览开启时轮询）——
            if self.preview_on:
                hp = key_pressed(0x09)   # VK_TAB
                if hp and not self._hide_prev:
                    self._toggle_preview_visible()
                self._hide_prev = hp
            else:
                self._hide_prev = False
            time.sleep(0.004)
    def _window_ok(self):
        """生效窗口过滤：前台窗口标题需包含关键字（留空=全局生效）"""
        filt = (self.cfg.get("win_filter") or "").strip()
        if not filt:
            return True
        return filt.lower() in foreground_title().lower()
    def _force_stop(self):
        self.running = False
        self._cap_closed.wait(timeout=3.0)
        if getattr(self, "_tp_boost", False):
            _timer_resolution(False)
            self._tp_boost = False
        self.state = "已停止"
        self.lock_flag = False
        self.log("[热键] 紧急停止已触发")
    def _preview_loop(self):
        # 纯cv2绘制（OpenCV C调用释放GIL，240fps重绘也不挤占检测线程；
        # PIL路径持GIL 3-5ms/帧，高速推理下会吃满GIL把检测线程饿死）
        win = "实时检测预览"
        colors = [(0, 170, 255), (0, 230, 120), (255, 170, 0), (230, 0, 255), (0, 255, 255),
                  (255, 80, 80), (160, 100, 255), (255, 255, 0)]
        state_en = {"运行中": "RUN", "搜索目标": "SEARCH", "已跟随": "LOCKED",
                    "跟随中": "TRACK", "跟随已关闭": "AUX OFF", "已停止": "STOP"}
        try:
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win, 720, 720)
            # 任务栏/Alt-Tab隐藏：窗口此时已创建但未显示（首次imshow才显示），
            # 先找到句柄改好样式再进入绘制循环——任务栏按钮/Alt-Tab项从头不出现
            hwnd = 0
            for _ in range(30):          # cv2窗口创建异步可见，重试至多300ms
                hwnd = capture_guard.find_window(win)
                if hwnd:
                    break
                time.sleep(0.01)
            if hwnd:
                self._pv_hwnd = hwnd
                capture_guard.hide_from_taskbar(hwnd, True)   # 默认行为：不进任务栏/Alt-Tab
            if self.cfg.get("anti_capture"):
                for _ in range(20):
                    hwnd = capture_guard.find_window(win)
                    if hwnd and capture_guard.apply(hwnd, True):
                        break
                    time.sleep(0.05)
            view = self.cfg["capture_size"]
            drawn_seq = -1
            last_draw = 0.0
            while self.preview_on and self.running:
                # 隐藏状态（Tab切换）下跳过imshow——HighGUI的imshow内部会
                # ShowWindow(SW_SHOW)把隐藏的窗口立刻顶回显示
                if getattr(self, "_preview_hidden", False):
                    if cv2.waitKey(15) == 27:
                        break
                    continue
                # 锁内先查帧版本号+绘制节流(120fps)：只有"真正新帧且距上次绘制
                # ≥8ms"才拷贝绘制。无新帧零拷贝不重绘（防WDA_EXCLUDE的DWM排除
                # 路径闪烁）。纯cv2路径下120fps重绘GIL占用约0，检测线程不受影响。
                now_t = time.perf_counter()
                with self.lock:
                    if (self.frame is None or self.frame_seq == drawn_seq
                            or now_t - last_draw < 0.008):
                        frame = None
                    else:
                        # 引用即可：发布数组每帧全新分配，绘制改动不会被复用
                        frame = self.frame
                        boxes = list(self.boxes)
                        fps, ms, n = self.fps, self.infer_ms, self.num_dets
                        state, mode = self.state, self.capture_mode
                        seq = self.frame_seq
                if frame is None:
                    if cv2.waitKey(5) == 27:
                        break
                    continue
                drawn_seq = seq
                last_draw = now_t
                h, w = frame.shape[:2]
                scale = max(1, round(view / 160))
                thin = max(1, scale)
                for b in boxes:
                    x1, y1, x2, y2 = int(b[0]), int(b[1]), int(b[2]), int(b[3])
                    color = colors[int(b[5]) % len(colors)]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thin)
                    cv2.putText(frame, f"cls{int(b[5])} {b[4]:.2f}",
                                (x1, max(14, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX,
                                0.45, color, 1, cv2.LINE_AA)
                cx, cy = w // 2, h // 2
                # FOV跟随范围圈：圆心=区域中心(=准星)，半径=跟随范围，0=不限不画
                fov_v = float(self.cfg.get("fov_radius", 0.0) or 0.0)
                if fov_v > 0:
                    cv2.circle(frame, (cx, cy), int(fov_v), (60, 255, 60), max(1, thin))
                cv2.line(frame, (cx - 7 * scale, cy), (cx + 7 * scale, cy), (60, 255, 60), thin)
                cv2.line(frame, (cx, cy - 7 * scale), (cx, cy + 7 * scale), (60, 255, 60), thin)
                cv2.putText(frame, f"FPS {fps:.0f} | {ms:.1f}ms | tgt {n} | {mode} | "
                            f"{state_en.get(state, state)}",
                            (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                            (240, 240, 240), 1, cv2.LINE_AA)
                seg = getattr(self.detector, "seg", None)
                if seg:
                    cv2.putText(frame, f"stage {seg['stage']:.2f}  run {seg['run']:.2f}  "
                                f"copy {seg['copy']:.3f}  dec {seg['dec']:.2f} ms",
                                (8, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                                (150, 220, 150), 1, cv2.LINE_AA)
                shown = cv2.resize(frame, (720, 720), interpolation=cv2.INTER_LINEAR)
                cv2.imshow(win, shown)
                if cv2.waitKey(1) == 27:
                    break
        except Exception as e:
            self.log(f"[预览] 预览线程异常：{e}")
        finally:
            try:
                cv2.destroyWindow(win)
            except cv2.error:
                pass
            self._pv_hwnd = 0
            self.preview_on = False
            self.log("[预览] 预览窗口已关闭")
    def get_status(self):
        with self.lock:
            return {
                "state": self.state, "fps": self.fps, "infer_ms": self.infer_ms,
                "num_dets": self.num_dets, "err": self.target_err,
                "locked": self.lock_flag, "provider": self.provider,
                "backend": self.backend.name if self.backend else "-",
                "capture_mode": self.capture_mode,
                "lock_time": self.lock_time_total,
                "aim_on": self.aim_enabled,
                "uptime": (time.perf_counter() - self.start_ts)
                          if self.running and self.start_ts else 0.0,
            }
    def update_cfg(self, key, value):
        if key == "capture_size" and self.detector is not None:
            # 保留FOV倍率语义：区域=模型输入×capture_scale（旧版强制1:1）
            size = int(getattr(self.detector, "input_size", 0) or 0)
            if size:
                scale = min(4.0, max(1.0, float(self.cfg.get("capture_scale", 1.0) or 1.0)))
                value = max(size, int(round(size * scale / 8.0)) * 8)
        elif key == "capture_scale":
            value = min(4.0, max(1.0, float(value or 1.0)))
        with self.lock:
            self.cfg[key] = value
            det = self.detector
        if key == "capture_scale" and det is not None:
            # scale变化→重算区域尺寸（capture worker按capture_size变化自动重建捕获）
            size = int(getattr(det, "input_size", 0) or 0)
            if size:
                region = max(size, int(round(size * value / 8.0)) * 8)
                if int(self.cfg.get("capture_size", 0)) != region:
                    with self.lock:
                        self.cfg["capture_size"] = region
                    self.log(f"[捕获] FOV倍率={value:.2f}，区域={region}×{region}"
                             f"（GPU缩放至{size}×{size}推理）")
        elif key == "conf" and det is not None:
            det.conf = float(value)
        elif key == "nms_iou" and det is not None:
            det.nms_iou = float(value)
        elif key == "monitor":
            if self.pipeline is not None and value and \
                    value not in self.pipeline.adapter_outputs:
                self.log("[GPU] 警告：新显示器由其他适配器输出——GPU直通绑定当前适配器，"
                         "需重启程序才能在该显示器上生效")
        elif key in ("crosshair_dx", "crosshair_dy") and self._cap is not None:
            try:
                self._cap.set_offset(int(self.cfg.get("crosshair_dx", 0)),
                                     int(self.cfg.get("crosshair_dy", 0)))
            except Exception:
                pass
        self._schedule_save()
