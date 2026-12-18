# -*- coding: utf-8 -*-
"""CCTools - 主程序入口"""
import os
import sys
import time
import ctypes
import traceback
import threading
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# TRT引擎预热子进程入口：主进程创建ORT会话持GIL冻结界面（实测命中缓存也冻结
# 主线程3秒，新模型现场编译1-3分钟）——引擎编译在本子进程进行，主进程UI流畅。
# 拦截必须先于main()（单实例互斥体/UAC提权都在main里，预热子进程不能受其约束）
if "--trt-build-worker" in sys.argv:
    from core.trt_build_worker import run_worker
    sys.exit(run_worker(sys.argv[1:]))
def _setup_frozen_logging():
    """打包版无控制台：stdout/stderr 同步写入 exe旁logs/startup.log，
    便于在其他设备上排查启动/运行问题（源码模式不启用）"""
    if not getattr(sys, "frozen", False):
        return
    try:
        app_dir = os.path.dirname(os.path.abspath(sys.executable))
        log_dir = os.path.join(app_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "startup.log")
        class _Tee:
            def __init__(self, *streams):
                self.streams = streams
            def write(self, s):
                for st in self.streams:
                    try:
                        st.write(s)
                    except Exception:
                        pass
                try:
                    with open(log_path, "a", encoding="utf-8", errors="replace") as f:
                        f.write(s)
                except Exception:
                    pass
            def flush(self):
                for st in self.streams:
                    try:
                        st.flush()
                    except Exception:
                        pass
        sys.stdout = _Tee(sys.stdout)
        sys.stderr = _Tee(sys.stderr)
        try:
            import faulthandler
            # 必须用真实文件句柄（fd）：faulthandler在原生崩溃时通过fd直写，
            # Tee无fileno会让enable静默失效——崩溃时拿不到Python调用栈
            global _crash_log_f
            _crash_log_f = open(log_path, "a", encoding="utf-8", errors="replace")
            faulthandler.enable(file=_crash_log_f)
        except Exception:
            pass
        def _hook(t, v, tb):
            print("[未处理异常]", t.__name__, v, "\n", "".join(traceback.format_tb(tb)))
        sys.excepthook = _hook
        def _thread_hook(args):
            print("[线程异常]", args.thread.name if args.thread else "?", args.exc_type.__name__, args.exc_value, "\n", "".join(traceback.format_tb(args.exc_traceback)))
        threading.excepthook = _thread_hook
    except Exception:
        pass

def _ensure_admin():
    """未以管理员运行时自动弹UAC重启自身（游戏内注入/驱动鼠标需要管理员权限）"""
    if os.environ.get("CCTOOLS_NO_ELEVATE") == "1":
        print("[启动] 调试模式：跳过UAC提权")
        return
    try:
        if ctypes.windll.shell32.IsUserAnAdmin():
            return
        params = " ".join(f'"{a}"' for a in sys.argv[1:]) or f'"{os.path.abspath(sys.argv[0])}"'
        if os.path.splitext(sys.executable)[1].lower() == ".exe" and "python" not in os.path.basename(sys.executable).lower():
            target, args = sys.executable, params
        else:
            target, args = sys.executable, f'"{os.path.abspath(sys.argv[0])}"'
        ret = ctypes.windll.shell32.ShellExecuteW(None, "runas", target, args, None, 1)
        if ret > 32:
            sys.exit(0)
        print("[启动] 未获得管理员权限，游戏内鼠标控制/热键可能失效")
    except Exception:
        pass
def _acquire_single_instance():
    """单实例守卫：进程存活期间持有命名互斥体（Windows在进程退出时自动释放，
    无需手动清理——含任务管理器杀进程/崩溃等异常退出）。返回True=成功持有可启动；
    False=已有实例在运行（典型场景：窗口被隐藏/最小化以为没开又双击了一次）"""
    try:
        import ctypes.wintypes as wt
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateMutexW.restype = wt.HANDLE
        kernel32.CreateMutexW.argtypes = [wt.LPCVOID, wt.BOOL, wt.LPCWSTR]
        kernel32.CloseHandle.argtypes = [wt.HANDLE]
        h = kernel32.CreateMutexW(None, False, "Local\\CCTools_YOLODetector_SingleInstance")
        err = kernel32.GetLastError()
        if h:
            if err == 183:          # ERROR_ALREADY_EXISTS：已有实例持有同名互斥体
                kernel32.CloseHandle(h)
                return False
            return True             # 新建成功：句柄不放，进程退出系统自动回收
        # 句柄拿不到且访问被拒 = 高完整性（管理员）实例已持有 → 视为已在运行
        return err != 5             # ERROR_ACCESS_DENIED=5
    except Exception:
        return True                 # 守卫机制自身故障不拦截正常启动
def _cleanup_old_logs():
    """日志治理：logs目录cctools_*.log保留最近14天，更早自动删除（防无限增长）"""
    try:
        base = (os.path.dirname(os.path.abspath(sys.executable))
                if getattr(sys, "frozen", False)
                else os.path.dirname(os.path.abspath(__file__)))
        log_dir = os.path.join(base, "logs")
        if not os.path.isdir(log_dir):
            return
        cutoff = time.time() - 14 * 86400
        for name in os.listdir(log_dir):
            if not (name.startswith("cctools_") and name.endswith(".log")):
                continue
            p = os.path.join(log_dir, name)
            try:
                if os.path.getmtime(p) < cutoff:
                    os.remove(p)
            except OSError:
                pass
    except Exception:
        pass

def main():
    _cleanup_old_logs()
    _setup_frozen_logging()
    # 进程级HIGH_PRIORITY_CLASS：线程优先级只是进程优先级类内的相对值，
    # 默认NORMAL类下即使线程设HIGHEST，系统繁忙时段依然会被降权调度
    # （延迟/帧率抖动的软件侧根源之一）。历史版本这里写的是
    # kernel32.CurrentProcess()——不存在的API名，AttributeError被except
    # 静默吞掉，提权从未生效（GetPriorityClass实测Normal实锤）
    try:
        _k32 = ctypes.windll.kernel32
        # GetCurrentProcess返回64位伪句柄0xFFFF...FFFF：不声明restype会被
        # 截成32位c_int，传回SetPriorityClass时高位补0=0x00000000FFFFFFFF
        # 无效句柄→err=6静默失败（startup.log实测实锤）
        _k32.GetCurrentProcess.restype = ctypes.c_void_p
        _h = ctypes.c_void_p(_k32.GetCurrentProcess())   # 按64位指针传参，避免c_int溢出
        if _k32.SetPriorityClass(_h, 0x00000080):  # HIGH_PRIORITY_CLASS
            print("[调度] 进程优先级 HIGH_PRIORITY_CLASS 已设置")
        else:
            print(f"[调度] SetPriorityClass 失败 err={_k32.GetLastError()}")
    except Exception as _e:
        print(f"[调度] 进程提权异常 {_e}")
    # 单实例检查必须先于UAC提权：否则重复启动会先弹UAC再提示，多一道无意义授权
    if not _acquire_single_instance():
        ctypes.windll.user32.MessageBoxW(
            None,
            "程序已在运行中（窗口可能被隐藏或最小化到任务栏）。\n请勿重复启动，请到任务栏找到已运行的窗口。",
            "CCTools", 0x40040)     # MB_ICONWARNING | MB_TOPMOST：确保能被注意到
        return
    _ensure_admin()
    # GIL切换间隔5ms→1ms：检测线程是CPU密集Python（预处理调度/解码/状态机），
    # 被500Hz控制线程、预览线程、GUI轮询抢走GIL后默认最长5ms才归还——
    # 这是推理延迟比C++版多出数毫秒的主因之一
    sys.setswitchinterval(0.001)
    # GC遍历本应用的原生互操作对象（ORT/TRT会话、CUDA管线、WinRT/D3D捕获
    # 包装）= 原生崩溃：faulthandler实测10+次 access violation 均发生在
    # GC遍历中（python313.dll+0x15ce2）。曾经"加载完freeze再enable"的方案
    # 仍崩溃（freeze只保护存量对象，推理中重建的捕获/会话对象会被遍历）——
    # 故GC在进程生命周期内永久禁用（engine侧不再enable）。引用计数覆盖
    # 绝大部分回收，成环垃圾极少；GC停顿对500Hz控制/240FPS推理也是延迟毛刺
    import gc
    gc.disable()
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    # 注：不设置 AppUserModelID——设置了AUMID却没有配套开始菜单快捷方式时，
    # 任务栏会回退显示 python.exe 图标；不设置则按窗口iconbitmap显示软件图标
    import tkinter as tk
    from core.engine import Engine
    from core.config import APP_NAME, ICON_PATH
    from ui.gui import App
    root = tk.Tk()
    root.title(APP_NAME)
    # 窗口尺寸自适应屏幕工作区：矮屏/系统DPI缩放下窗口完整显示在屏幕内，
    # 内容超出部分由 UI 内滚动条承接（ui/gui.py _setup_scroll）
    _w, _h = 680, 1010
    try:
        import ctypes.wintypes as _wt
        _wa = _wt.RECT()
        if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(_wa), 0):
            _avail_w, _avail_h = _wa.right - _wa.left, _wa.bottom - _wa.top
            _x0, _y0 = _wa.left, _wa.top
        else:
            _avail_w, _avail_h = root.winfo_screenwidth(), root.winfo_screenheight()
            _x0, _y0 = 0, 0
    except Exception:
        _avail_w, _avail_h = root.winfo_screenwidth(), root.winfo_screenheight()
        _x0, _y0 = 0, 0
    _w = min(_w, _avail_w - 16)
    _h = min(_h, _avail_h - 16)
    root.geometry(f"{_w}x{_h}+{_x0 + max(0, (_avail_w - _w) // 2)}+{_y0 + max(0, (_avail_h - _h) // 2)}")
    root.minsize(min(680, _w), min(900, _h))
    root.configure(bg="#14161a")
    if os.path.isfile(ICON_PATH):
        try:
            root.iconbitmap(ICON_PATH)
        except Exception:
            pass
    engine = Engine(log_fn=print)
    app = App(root, engine)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    # 窗口宽/高按界面实际内容自适应：固定尺寸在不同DPI缩放/字体度量下会裁掉内容
    root.update_idletasks()
    try:
        req_h = app.body.winfo_reqheight() + 90   # 90≈日志区与外边距余量
        nh = min(max(_h, req_h), _avail_h - 16)
        req_w = app.body.winfo_reqwidth() + 45    # 45≈纵向滚动条与左右边距余量
        nw = min(max(_w, req_w), _avail_w - 16)
        if nh != _h or nw != _w:
            root.geometry(f"{nw}x{nh}+{root.winfo_x()}+{root.winfo_y()}")
    except Exception:
        pass
    print("[启动] 系统就绪，点击「开始推理」运行实时检测")
    try:
        root.mainloop()
    except BaseException:
        traceback.print_exc()   # 经_Tee写入startup.log
        os._exit(1)
    # 解释器退出路径必须硬退出：Py_Finalize收尾时会无视gc.disable()强制做
    # 一次全量GC，遍历已关闭的WinRT/D3D捕获包装（GC毒对象）=访问违例
    # （15:20:34实测崩溃：faulthandler栈"Garbage-collecting"，
    #   python313.dll+0x62cf0；与既往运行期GC遍历崩溃python313.dll+0x15ce2同源）。
    # on_close已完成设置flush/管线释放，GPU资源由OS在进程退出时统一回收
    os._exit(0)
if __name__ == "__main__":
    main()
