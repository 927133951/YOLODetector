# -*- coding: utf-8 -*-
"""主界面：深色主题 tkinter 控制面板（CCTools），含防截屏开关、准星偏移、持久化参数"""
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
import os
import json
import time
import queue
import ctypes
import threading
import core.config as cfg
from core import capture_guard
from core.mouse_backend import key_pressed
from core.capture import list_monitors
HOTKEY_NAMES = list(cfg.HOTKEY_VK.keys()) + ["自定义"]


class ToolTip:
    """悬停说明气泡：鼠标悬停参数标签/控件后显示调参说明"""
    def __init__(self, widget, text, delay=350, font=None, wrap=440):
        self.widget, self.text, self.delay = widget, text, delay
        self.font = font or ("Microsoft YaHei UI", 9)
        self.wrap = wrap
        self._after = None
        self._tw = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _e=None):
        self._cancel()
        self._after = self.widget.after(self.delay, self._show)

    def _cancel(self):
        if self._after:
            try:
                self.widget.after_cancel(self._after)
            except Exception:
                pass
            self._after = None

    def _show(self):
        if self._tw is not None:
            return
        x = self.widget.winfo_rootx() + 8
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self._tw = tk.Toplevel(self.widget)
        self._tw.wm_overrideredirect(True)
        self._tw.attributes("-topmost", True)
        self._tw.wm_geometry(f"+{x}+{y}")
        frame = tk.Frame(self._tw, bg="#0c0e11", highlightthickness=1,
                         highlightbackground="#00b4ff")
        frame.pack(fill="both", expand=True)
        tk.Label(frame, text=self.text, bg="#0c0e11", fg="#dfe3ea",
                 justify="left", wraplength=max(220, int(self.wrap)), padx=9, pady=6,
                 font=self.font).pack()

    def _hide(self, _e=None):
        self._cancel()
        if self._tw is not None:
            self._tw.destroy()
            self._tw = None


# —— 滑条参数说明（key → 说明文案）——
PARAM_TIPS = {
    "nms_iou": "NMS IoU：重叠检测框的去重阈值。\n"
               "同一目标出现双重框→调低(0.4)；目标密集互相遮挡漏检→调高(0.5)。",
    "detect_fps": "检测帧率(60~240)：按设定值全速推理，不随屏幕刷新率降速。\n"
                  "设多少实际推理速率就是多少；GPU占用≈帧率×单帧耗时，\n"
                  "设得越高占用越高，显卡吃不住时游戏会掉帧，按画质表现取平衡。\n"
                  "状态栏'帧率'=实际推理速率，明显低于设定值=单帧耗时超预算\n"
                  "（调低帧率或减小捕获尺寸/换更快模型）。",
    "fov_radius": "跟随范围(FOV)：以准星为中心的圆形区域，仅范围内的目标可选。\n"
                  "0=不限（全检测区域都可跟随）。混战中被远处目标带偏→调小(80~150)。",
    "lock_radius": "跟随判定(px)：目标与准星距离小于该值时状态显示'已跟随(LOCKED)'。\n"
                   "仅状态提示用，不影响实际控制。",
    "aim_offset_y": "跟随点Y偏移：瞄准框内的位置。-0.5=框顶(爆头线)，0=框中心，+0.5=框底。\n"
                    "打头调负值，压枪扫射调正值。",
    "aim_speed": "鼠标速度：<1.0=每帧朝目标走剩余误差的百分比（平滑收敛）。XY轴震动/甩飞就调小，\n"
                 "吸得慢就调大：建议0.2~0.4；1.0=每帧直满（AimYolo原生，仅低灵敏度游戏稳）。\n"
                 "多目标/头身双框跳变已由目标锁定迟滞自动抑制，无需调参。",
    "deadzone": "收尾死区(px)：距离小于该值时不再移动鼠标。\n"
                "防止在目标附近来回抖动，一般2~3即可。",
    "curve_strength": "曲线强度：鼠标沿弧线接近目标的弯曲程度(0~0.4)。\n"
                      "0=直线；0.1~0.2=轻微拟人弧线；0.3以上明显弯。\n"
                      "只弯方向不改步长——收敛速率/增益K标定语义不变，\n"
                      "收尾阶段(<12px)自动切直线保证精确吸附。",
    "sens_k": "视角增益K：鼠标移动1像素时目标在屏幕上反向移动的像素数\n"
              "（由游戏灵敏度/FOV/分辨率共同决定）。步长=误差/K。\n"
              "调法：鼠标速度设1.0，从1.0逐步试——一步吸附不回弹即调准\n"
              "（此时K=游戏真实增益，一步到位零过冲）；\n"
              "反向过冲甩=K偏小→调大；吸附缓慢=K偏大→调小。\n"
              "K调不准时把鼠标速度调回0.3，平滑兜底。",
    "trigger_delay_ms": "触发点击间隔(ms)：准星在目标框内时自动开枪的连发间隔。\n"
                        "越小连发越快；配合武器射速调整。",
}
TIP_CONF = ("置信度阈值：检测结果的把握程度门槛(0.1~0.9)。\n"
            "越高→只选有把握的目标(误检少、可能漏检)；越低→检出更多(易误检、易跳目标)。\n"
            "误选背景/道具→调高；远处目标选不到→调低。建议0.45~0.55。")
TIP_CAP = ("检测区域：自动锁定为模型输入尺寸（模型按该尺度训练），不可手动修改。\n"
           "检测范围=游戏屏幕中心该尺寸的正方形区域。")
TIP_MON = "选择游戏所在显示器。多显示器必须选对，否则检测到的是另一块屏幕的画面。"
TIP_OFFSET = ("准星偏移：游戏准星不在屏幕正中心时的手动补偿。X右正左负、Y下正上负(像素)。\n"
              "判断：开启预览后，绿色十字与游戏准星不重合就调这两个值。")
TIP_ANTI = "防截屏：让本窗口对微信/QQ/OBS等截图、录屏软件不可见，不影响游戏。"
TIP_TRIGGER = ("触发辅助（自动开枪）：勾选启用后，按住触发键时准星进入\n"
               "所选类别目标框内即自动点击左键开枪。\n"
               "触发热键下拉与「触发间隔」滑条在本行内，关闭开关时自动隐藏；\n"
               "跟随辅助总开关关闭时，触发辅助一并停用。\n"
               "注意：不要与跟随/瞬狙热键设成同一个键。")
TIP_HOTKEY = ("触发热键：按住该键时启用跟随辅助。\n"
              "可选预设键，或选'自定义'输入VK码(十进制，可查虚拟键码表)。")
TIP_HOTKEY2 = ("触发热键2：与触发热键1任一按下即启用跟随辅助（双键绑定）。\n"
               "腰射（不开镜直接打）玩家可分别设为鼠标左键和右键，两种打法都能触发。\n"
               "选'未设置'停用该键。")
TIP_PANIC = "紧急停止：推理中按下立即停止全部鼠标控制。\n失控时的保底手段，建议保持End。"
TIP_AEN = "跟随辅助开关：按一下在'开启/关闭跟随辅助'之间切换。\n临时想手动操作时用，无需停止推理。"
TIP_STRATEGY = ("目标策略：'最近中心'=跟随离准星最近的目标（AimYolo原生）；\n"
                "'最高置信度'=跟随置信度最高的目标。\n"
                "多目标混战前者更跟手，后者不易被低质量框带偏。")
TIP_BACKEND = ("鼠标后端：'罗技驱动'=MouseControl.dll驱动级移动（推荐，游戏内更稳）；\n"
               "'SendInput'=系统级鼠标事件。罗技DLL缺失时自动回退SendInput。\n"
               "切换后下次开始推理生效。")
TIP_INVERT = "Y轴反向：跟随移动方向上下反转（仅平滑移动路径有效）。"
TIP_WIN = ("生效窗口：只在标题包含该关键字的窗口生效，留空=全局生效。\n"
           "建议填游戏窗口标题的一部分(如'Counter')，防止切到桌面/聊天窗口误触发。")
TIP_RESET = ("一键重置：将检测调参恢复为通用稳定值。\n"
             "不会改动：热键、显示器、防截屏、准星偏移、捕获区域、已选类别。")
class App:
    def __init__(self, root, engine):
        self.root = root
        self.engine = engine
        self.previewing = False
        self.class_widgets = {}
        self.class_built = False
        self._ui_scale = 1.0
        self._rsz_after = None
        self._logq = queue.Queue()
        engine.log = self._log
        self._pbar_on = False     # 模型加载进度条显示状态（_poll_status驱动）
        self._pbar_after = None   # 进度条流动动画after句柄
        self._apply_screen_scale()   # 按软件所在显示器分辨率自适应缩放（必须先于_build_ui）
        self._set_fonts(self._ui_scale)   # 生成当前缩放下的字体组（先于_build_ui）
        self._build_style()
        self._setup_scroll()
        self._build_ui()
        self.root.bind("<Configure>", self._on_root_resize)   # 拖角等比缩放内容
        self._sizing_edge = 0      # 最近一次WM_SIZING拖拽方向代号（见_install_sizing_hook）
        self._sizing_t = 0.0       # 该代号的时间戳（新鲜度窗口）
        self._sizing_seen = False  # 钩子首次截获WM_SIZING的标记（日志自证用）
        self._wm_proc = self._install_sizing_hook()
        self._apply_root_guard()
        self._apply_root_taskbar_hide()   # 主窗口默认不进任务栏/Alt-Tab
        self._home_prev = False
        self.root.after(50, self._poll_home_key)   # Home键显隐主界面
        self.root.after(200, self._poll_status)
    def _set_fonts(self, s):
        """生成缩放后的字体组（负值=像素字号，跨DPI精确）。_build_ui全部引用
        这些tuple，拖角缩放重建UI时字号自动跟随"""
        px = lambda b: -max(9, int(round(b * s)))
        self.f8 = ("Microsoft YaHei UI", px(11))     # 8pt基准
        self.f9 = ("Microsoft YaHei UI", px(12))    # 9pt基准
        self.f10 = ("Microsoft YaHei UI", px(13))   # 10pt基准
        self.f10b = ("Microsoft YaHei UI", px(13), "bold")
        self.f11b = ("Microsoft YaHei UI", px(15), "bold")
        self.f15b = ("Microsoft YaHei UI", px(20), "bold")
    def _apply_root_taskbar_hide(self):
        """主窗口默认不进任务栏/Alt-Tab（WS_EX_TOOLWINDOW，无勾选项）"""
        try:
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            if hwnd:
                capture_guard.hide_from_taskbar(hwnd, True)
        except Exception:
            pass
    def _poll_home_key(self):
        """Home键显示/隐藏主界面（边沿触发，50ms轮询）。
        焦点在输入框/下拉框内时不触发——Home也是文本编辑键，避免打字误触"""
        try:
            hp = key_pressed(0x24)   # VK_HOME
            if hp and not self._home_prev:
                w = self.root.focus_get()
                if not isinstance(w, (tk.Entry, ttk.Entry, ttk.Combobox, tk.Spinbox)):
                    self._toggle_main_visible()
            self._home_prev = hp
        except Exception:
            pass
        finally:
            self.root.after(50, self._poll_home_key)
    def _toggle_main_visible(self):
        if self.root.state() == "withdrawn":
            self.root.deiconify()
            self.root.lift()
            self.root.focus_force()
            # lift/focus_force只在本应用窗口间提层：无边框游戏窗口会盖住tk窗口，
            # 单屏用户主界面被游戏完全挡住时无法找回。系统级瞬时置顶再撤回，
            # 保证一定显示在最上层（之后恢复正常层级）
            try:
                user32 = ctypes.windll.user32
                hwnd = user32.GetParent(self.root.winfo_id())
                if hwnd:
                    SWP_NOMOVE, SWP_NOSIZE, SWP_SHOWWINDOW = 0x0002, 0x0001, 0x0040
                    user32.SetWindowPos(hwnd, -1, 0, 0, 0, 0,   # HWND_TOPMOST
                                        SWP_NOMOVE | SWP_NOSIZE | SWP_SHOWWINDOW)
                    user32.SetWindowPos(hwnd, -2, 0, 0, 0, 0,   # HWND_NOTOPMOST
                                        SWP_NOMOVE | SWP_NOSIZE)
                    user32.SetForegroundWindow(hwnd)
            except Exception:
                pass
            self._log("[窗口] 主界面已显示")
        else:
            self.root.withdraw()
            self._log("[窗口] 主界面已隐藏（按Home恢复显示）")
    def _build_style(self):
        self.bg, self.panel, self.fg = "#14161a", "#1d2026", "#e8eaed"
        self.accent, self.dim, self.green = "#00b4ff", "#8b93a1", "#2ecc71"
        self.root.configure(bg=self.bg)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox", fieldbackground="#22262e", background="#2a2f3a",
                        foreground=self.fg, arrowcolor=self.accent, bordercolor="#333944")
        style.map("TCombobox", fieldbackground=[("readonly", "#22262e")],
                  foreground=[("readonly", self.fg)])
    def _setup_scroll(self):
        """整窗滚动容器：矮屏/系统DPI缩放下窗口高度小于内容时，
        滚轮+右侧滚动条可查看全部内容（开始推理按钮不再被截断）"""
        self.canvas = tk.Canvas(self.root, bg=self.bg, highlightthickness=0, bd=0)
        self.scroll = ttk.Scrollbar(self.root, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scroll.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.body = tk.Frame(self.canvas, bg=self.bg)
        self._body_win = self.canvas.create_window((0, 0), window=self.body, anchor="nw")
        self.body.bind("<Configure>", self._sync_scroll)
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)
    def _sync_scroll(self, event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        need = self.body.winfo_height() > self.canvas.winfo_height()
        if need != getattr(self, "_scroll_shown", None):
            self._scroll_shown = need
            if need:
                self.scroll.pack(side="right", fill="y")
            else:
                self.scroll.pack_forget()
    def _on_canvas_resize(self, event):
        self.canvas.itemconfigure(self._body_win, width=event.width)
        self._sync_scroll()
    def _on_mousewheel(self, event):
        # Text/Listbox/Scale/Combobox 自带滚轮行为，不抢占
        try:
            cls = event.widget.winfo_class()
        except Exception:
            cls = ""
        if cls in ("Text", "Listbox", "Scale", "Combobox", "TCombobox", "Spinbox"):
            return
        if self.canvas.winfo_height() >= self.body.winfo_height():
            return  # 内容未超出视口
        self.canvas.yview_scroll(-1 * (event.delta // 120), "units")
    def _title_label(self, parent, text):
        return tk.Label(parent, text=text, bg=parent["bg"], fg=self.accent,
                        font=self.f10b, anchor="w")
    def _tip(self, widget, text):
        """给控件挂悬停说明（字号/换行宽随界面缩放）"""
        ToolTip(widget, text, font=self.f9, wrap=440 * self._ui_scale)
    def _panel(self):
        return tk.Frame(self.body, bg=self.panel, highlightthickness=1,
                        highlightbackground="#2a2f3a")
    def _set_model_label(self, text, fg=None):
        """模型行文本：超长截断显示，防止把「选择模型」按钮挤出可视区"""
        if len(text) > 80:
            text = text[:46] + "..." + text[-28:]
        kw = {"text": text}
        if fg:
            kw["fg"] = fg
        self.lbl_model.configure(**kw)
    def _show_pbar(self, on):
        """模型加载进度条显隐：贴模型标签正下方（不占grid行），加载时流动"""
        if on and not self._pbar_on:
            self._pbar_on = True
            self._pbar_t0 = time.perf_counter()
            self.pbar.place(in_=self.lbl_model, relx=0.0, rely=1.0, y=1,
                            relwidth=1.0, height=4)
            self._pbar_anim()
        elif not on and self._pbar_on:
            self._pbar_on = False
            self.pbar.place_forget()
            if self._pbar_after is not None:
                try:
                    self.root.after_cancel(self._pbar_after)
                except Exception:
                    pass
                self._pbar_after = None
    def _pbar_anim(self):
        """40ms流动光条：暗槽+蓝色亮块从左向右循环扫动（循环宽度略超窗宽防边缘闪断）"""
        if not self._pbar_on:
            return
        c = self.pbar
        w = max(1, c.winfo_width() or int(480 * self._ui_scale))
        bar_w = w * 0.28
        cyc = w + bar_w
        x = ((time.perf_counter() - self._pbar_t0) * 160 * self._ui_scale) % cyc - bar_w
        c.delete("all")
        c.create_rectangle(0, 0, w, 4, fill="#1d222b", outline="")
        c.create_rectangle(max(0, x), 0, min(w, x + bar_w), 4, fill="#0078d4", outline="")
        self._pbar_after = self.root.after(40, self._pbar_anim)
    def _build_ui(self):
        pad = {"padx": 14, "pady": 3}
        head = tk.Frame(self.body, bg=self.bg)
        head.pack(fill="x", padx=14, pady=(10, 4))
        tk.Label(head, text="⊙ CCTools", bg=self.bg, fg=self.accent,
                 font=self.f15b).pack(side="left")
        # —— 模型与检测参数 ——
        p1 = self._panel()
        p1.pack(fill="x", padx=14, pady=4)
        p1.columnconfigure(1, weight=1)  # 文本列弹性伸缩，保证右侧按钮不被挤出
        self.lbl_model = tk.Label(p1, text="模型：加载中...", bg=self.panel, fg=self.dim,
                                  font=self.f9, anchor="w")
        self.lbl_model.grid(row=0, column=0, columnspan=2, sticky="we", **pad)
        # 模型加载进度条：Canvas自画流动光条（ttk暗色主题不适配）。
        # 不占grid空间——place贴在模型标签正下方，加载时显示、完成即隐藏
        self.pbar = tk.Canvas(p1, height=4, bg=self.panel, highlightthickness=0, bd=0)
        self._pbar_t0 = 0.0
        self.btn_model = tk.Button(p1, text="⟳ 选择模型", bg="#2a2f3a", fg=self.fg,
                                   activebackground="#3a4150",
                  activeforeground=self.fg, relief="flat", bd=0, cursor="hand2", width=10,
                  font=self.f9, command=self._choose_model)
        self.btn_model.grid(
            row=0, column=2, sticky="e", **pad)
        conf_lbl = tk.Label(p1, text="置信度阈值", bg=self.panel, fg=self.fg,
                            font=self.f10)
        conf_lbl.grid(row=1, column=0, sticky="w", **pad)
        self._tip(conf_lbl, TIP_CONF)
        self.conf_var = tk.DoubleVar(value=self.engine.cfg["conf"])
        sc = tk.Scale(p1, variable=self.conf_var, from_=0.1, to=0.9, resolution=0.05,
                      orient="horizontal", length=300, bg=self.panel, fg=self.fg,
                      highlightthickness=0, troughcolor="#2a2f3a", bd=0, showvalue=True)
        sc.grid(row=1, column=1, columnspan=2, sticky="w", **pad)
        self._tip(sc, TIP_CONF)
        sc.config(command=lambda v: self.engine.update_cfg("conf", float(v)))
        cap_lbl = tk.Label(p1, text="捕获区域", bg=self.panel, fg=self.fg,
                           font=self.f10)
        cap_lbl.grid(row=2, column=0, sticky="w", **pad)
        self._tip(cap_lbl, TIP_CAP)
        size0 = int(self.engine.cfg.get("capture_size", 448))
        self.cap_text = tk.StringVar(value=f"屏幕中心 {size0}×{size0}")
        self.lbl_cap = tk.Label(p1, textvariable=self.cap_text,
                                bg=self.panel, fg=self.green,
                                font=self.f10b)
        self.lbl_cap.grid(row=2, column=1, columnspan=2, sticky="w", **pad)
        self._tip(self.lbl_cap, TIP_CAP)
        str_lbl = tk.Label(p1, text="目标策略", bg=self.panel, fg=self.fg,
                           font=self.f10)
        str_lbl.grid(row=3, column=0, sticky="w", **pad)
        self._tip(str_lbl, TIP_STRATEGY)
        self.strategy_var = tk.StringVar(
            value=str(self.engine.cfg.get("strategy", "最近中心")))
        self.str_cb = ttk.Combobox(p1, textvariable=self.strategy_var,
                                   values=["最近中心", "最高置信度"], state="readonly",
                                   width=30, font=self.f10)
        self.str_cb.grid(row=3, column=1, columnspan=2, sticky="w", **pad)
        self._tip(self.str_cb, TIP_STRATEGY)
        self.str_cb.bind("<<ComboboxSelected>>", self._strategy_changed)
        anti_lbl = tk.Label(p1, text="防截屏捕获", bg=self.panel, fg=self.fg,
                            font=self.f10)
        anti_lbl.grid(row=4, column=0, sticky="w", **pad)
        self._tip(anti_lbl, TIP_ANTI)
        self.anti_var = tk.BooleanVar(value=bool(self.engine.cfg.get("anti_capture", True)))
        tk.Checkbutton(p1, text="防止微信/QQ/OBS等截图录屏（本窗口对捕获软件不可见）",
                       variable=self.anti_var, bg=self.panel, fg=self.dim,
                       selectcolor="#22262e", activebackground=self.panel,
                       activeforeground=self.fg, highlightthickness=0, bd=0,
                       font=self.f9,
                       command=self._anti_capture_changed).grid(row=4, column=1, columnspan=2,
                                                                sticky="w", **pad)
        # —— 捕获方式（独立一行，避免右侧被裁切）——
        capm_lbl = tk.Label(p1, text="捕获方式", bg=self.panel, fg=self.fg,
                            font=self.f10)
        capm_lbl.grid(row=5, column=0, sticky="w", **pad)
        self._tip(capm_lbl, "捕获方式：WGC=Windows Graphics Capture（推荐）；\n"
                     "DXGI=桌面复制引擎。帧纹理均GPU直通进管线，无CPU拷贝。")
        mf = tk.Frame(p1, bg=self.panel)
        mf.grid(row=5, column=1, columnspan=2, sticky="w", **pad)
        self.capm_names = ["WGC (Windows Graphics Capture)", "DXGI桌面复制"]
        self.capm_keys = ["wgc", "dxgi"]
        cur_m = str(self.engine.cfg.get("capture_method", "wgc"))
        cur_m = cur_m if cur_m in self.capm_keys else "wgc"
        self.capm_var = tk.StringVar(value=self.capm_names[self.capm_keys.index(cur_m)])
        self.capm_cb = ttk.Combobox(mf, textvariable=self.capm_var, values=self.capm_names,
                               state="readonly", width=30, font=self.f10)
        self.capm_cb.pack(side="left")
        self.capm_cb.bind("<<ComboboxSelected>>", self._capture_method_changed)
        # —— 捕获微调 ——
        fine_lbl = tk.Label(p1, text="捕获微调", bg=self.panel, fg=self.fg,
                            font=self.f10)
        fine_lbl.grid(row=6, column=0, sticky="w", **pad)
        self._tip(fine_lbl, TIP_CAP + "\n" + TIP_MON)
        cf = tk.Frame(p1, bg=self.panel)
        cf.grid(row=6, column=1, columnspan=2, sticky="w", **pad)
        size_lbl = tk.Label(cf, text="区域大小", bg=self.panel, fg=self.dim,
                            font=self.f9)
        size_lbl.pack(side="left", padx=(0, 4))
        self._tip(size_lbl, TIP_CAP)
        self.capsize_var = tk.StringVar(value=f"{int(self.engine.cfg.get('capture_size', 640))}")
        self.capsize_lbl = tk.Label(cf, textvariable=self.capsize_var, bg=self.panel,
                                    fg=self.green, font=self.f9)
        self.capsize_lbl.pack(side="left")
        self._tip(self.capsize_lbl, TIP_CAP)
        # 显示器列表用Engine在TRT加载前缓存的快照——模型加载期间并发调用
        # EnumDisplayMonitors会触发0xC0000005原生崩溃，禁止在此枚举
        mons = getattr(self.engine, "monitors", None)
        if not mons:
            mons = list_monitors()
        self.mon_devs = [None] + [m[0] for m in mons]
        self.mon_names = ["主显示器"] + [f"显示器{i+1}" for i in range(len(self.mon_devs) - 1)]
        cur = self.engine.cfg.get("monitor")
        cur_idx = self.mon_devs.index(cur) if cur in self.mon_devs else 0
        self.mon_var = tk.StringVar(value=self.mon_names[cur_idx])
        self.mon_cb = ttk.Combobox(cf, textvariable=self.mon_var, values=self.mon_names,
                              state="readonly", width=10, font=self.f9)
        self.mon_cb.pack(side="left")
        self._tip(self.mon_cb, TIP_MON)
        self.mon_cb.bind("<<ComboboxSelected>>", self._monitor_changed)
        sc_lbl = tk.Label(cf, text="FOV倍率", bg=self.panel, fg=self.dim,
                          font=self.f9)
        sc_lbl.pack(side="left", padx=(14, 4))
        self._tip(sc_lbl, "FOV倍率：捕获区域=模型输入×倍率（GPU双线性缩放到\n"
                          "模型输入推理）。1.0=与旧版一致；>1视野更大、目标更小\n"
                          "（偏离训练尺度的精度自行权衡）。运行中切换自动重建，无需重启。")
        self.cap_scale_var = tk.StringVar(
            value=f"{float(self.engine.cfg.get('capture_scale', 1.0)):.1f}x")
        self.cap_scale_cb = ttk.Combobox(cf, textvariable=self.cap_scale_var,
                                         values=["1.0x", "1.5x", "2.0x", "3.0x", "4.0x"],
                                         state="readonly", width=6, font=self.f9)
        self.cap_scale_cb.pack(side="left")
        self._tip(self.cap_scale_cb, "FOV倍率：捕获区域=模型输入×倍率（GPU双线性\n"
                                     "缩放到模型输入推理）。1.0=与旧版一致；\n"
                                     ">1视野更大、目标更小。运行中切换自动重建。")
        self.cap_scale_cb.bind("<<ComboboxSelected>>", self._capture_scale_changed)
        off_lbl = tk.Label(cf, text="准星偏移", bg=self.panel, fg=self.dim,
                           font=self.f9)
        off_lbl.pack(side="left", padx=(14, 0))
        self._tip(off_lbl, TIP_OFFSET)
        self.dx_var = tk.IntVar(value=int(self.engine.cfg.get("crosshair_dx", 0)))
        self.dy_var = tk.IntVar(value=int(self.engine.cfg.get("crosshair_dy", 0)))
        for lab, var, key in (("X", self.dx_var, "crosshair_dx"), ("Y", self.dy_var, "crosshair_dy")):
            tk.Label(cf, text=lab, bg=self.panel, fg=self.dim,
                     font=self.f9).pack(side="left", padx=(10, 2))
            sp = tk.Spinbox(cf, from_=-300, to=300, width=5, textvariable=var,
                            bg="#22262e", fg=self.fg, buttonbackground="#2a2f3a",
                            relief="flat", insertbackground=self.fg,
                            font=self.f9)
            sp.pack(side="left")
            var.trace_add("write", lambda *a, k=key, v=var: self._spin_changed(k, v))
        # —— 识别类别 ——
        p2 = self._panel()
        p2.pack(fill="x", padx=14, pady=4)
        self._title_label(p2, "── 识别类别（勾选后只检测所选类别）").grid(
            row=0, column=0, columnspan=2, sticky="w", **pad)
        btns = tk.Frame(p2, bg=self.panel)
        btns.grid(row=0, column=2, sticky="e", **pad)
        tk.Button(btns, text="全选", bg="#2a2f3a", fg=self.fg, activebackground="#3a4150",
                  activeforeground=self.fg, relief="flat", bd=0, width=6, cursor="hand2",
                  font=self.f9,
                  command=lambda: self._set_all_classes(True)).pack(side="left", padx=2)
        tk.Button(btns, text="全不选", bg="#2a2f3a", fg=self.fg, activebackground="#3a4150",
                  activeforeground=self.fg, relief="flat", bd=0, width=6, cursor="hand2",
                  font=self.f9,
                  command=lambda: self._set_all_classes(False)).pack(side="left", padx=2)
        self.class_canvas = tk.Canvas(p2, bg=self.panel, highlightthickness=0, height=66)
        self.class_canvas.grid(row=1, column=0, columnspan=3, sticky="we", padx=10, pady=(0, 8))
        # —— 鼠标设置 ——
        p3 = self._panel()
        p3.pack(fill="x", padx=14, pady=4)
        self._title_label(p3, "── 鼠标设置").grid(row=0, column=0, columnspan=3, sticky="w", **pad)
        be_lbl = tk.Label(p3, text="鼠标后端", bg=self.panel, fg=self.fg,
                          font=self.f10)
        be_lbl.grid(row=1, column=0, sticky="w", **pad)
        self._tip(be_lbl, TIP_BACKEND)
        bf = tk.Frame(p3, bg=self.panel)
        bf.grid(row=1, column=1, columnspan=2, sticky="w", **pad)
        self.backend_var = tk.StringVar(value=str(self.engine.cfg.get("backend", "logitech")))
        for text, val in (("罗技驱动（MouseControl.dll）", "logitech"),
                          ("SendInput（系统事件）", "sendinput")):
            tk.Radiobutton(bf, text=text, value=val, variable=self.backend_var,
                           bg=self.panel, fg=self.dim, selectcolor="#22262e",
                           activebackground=self.panel, activeforeground=self.fg,
                           highlightthickness=0, bd=0, font=self.f9,
                           command=self._backend_changed).pack(side="left", padx=(0, 14))
        self.inv_var = tk.BooleanVar(value=bool(self.engine.cfg.get("invert_y", False)))
        inv_cb = tk.Checkbutton(p3, text="Y轴反向（仅平滑移动路径有效）",
                                variable=self.inv_var, bg=self.panel, fg=self.dim,
                                selectcolor="#22262e", activebackground=self.panel,
                                activeforeground=self.fg, highlightthickness=0, bd=0,
                                font=self.f9,
                                command=self._invert_changed)
        inv_cb.grid(row=2, column=1, columnspan=2, sticky="w", **pad)
        self._tip(inv_cb, TIP_INVERT)
        # —— 热键与控制参数 ——
        p4 = self._panel()
        p4.pack(fill="x", padx=14, pady=4)
        self._title_label(p4, "── 热键与控制参数").grid(row=0, column=0, columnspan=4, sticky="w", **pad)
        hk_lbl = tk.Label(p4, text="触发热键", bg=self.panel, fg=self.fg,
                          font=self.f10)
        hk_lbl.grid(row=1, column=0, sticky="w", **pad)
        self._tip(hk_lbl, TIP_HOTKEY)
        hf = tk.Frame(p4, bg=self.panel)
        hf.grid(row=1, column=1, columnspan=3, sticky="w", **pad)
        self.hotkey_var = tk.StringVar(value=self.engine.cfg.get("hotkey_name", "鼠标侧键X2"))
        hk_cb = ttk.Combobox(hf, textvariable=self.hotkey_var, values=HOTKEY_NAMES,
                             state="readonly", width=14, font=self.f10)
        hk_cb.pack(side="left")
        hk_cb.bind("<<ComboboxSelected>>", self._hotkey_changed)
        self.vk_entry = tk.Entry(hf, width=6, bg="#22262e", fg=self.fg,
                                 insertbackground=self.fg, relief="flat",
                                 font=self.f9)
        self.vk_entry.insert(0, str(int(self.engine.cfg.get("vk", 0x06))))
        self.vk_entry.pack(side="left", padx=(8, 0))
        self.vk_entry.bind("<KeyRelease>", self._vk_typed)
        tk.Label(hf, text="长按触发 · 选'自定义'后输入VK码(十进制)", bg=self.panel, fg=self.dim,
                 font=self.f9).pack(side="left", padx=(12, 0))
        hk2_lbl = tk.Label(p4, text="触发热键2", bg=self.panel, fg=self.fg,
                           font=self.f10)
        hk2_lbl.grid(row=2, column=0, sticky="w", **pad)
        self._tip(hk2_lbl, TIP_HOTKEY2)
        hf2 = tk.Frame(p4, bg=self.panel)
        hf2.grid(row=2, column=1, columnspan=3, sticky="w", **pad)
        self.hotkey2_var = tk.StringVar(value=str(self.engine.cfg.get("hotkey2_name", "未设置")))
        hk2_cb = ttk.Combobox(hf2, textvariable=self.hotkey2_var, values=HOTKEY_NAMES,
                              state="readonly", width=14, font=self.f10)
        hk2_cb.pack(side="left")
        hk2_cb.bind("<<ComboboxSelected>>", self._hotkey2_changed)
        self.vk2_entry = tk.Entry(hf2, width=6, bg="#22262e", fg=self.fg,
                                  insertbackground=self.fg, relief="flat",
                                  font=self.f9)
        self.vk2_entry.insert(0, str(int(self.engine.cfg.get("vk2", 0) or 0)))
        self.vk2_entry.pack(side="left", padx=(8, 0))
        self.vk2_entry.bind("<KeyRelease>", self._vk2_typed)
        tk.Label(hf2, text="双键绑定：与热键1任一按下即触发（腰射枪左右键都设），未设置=停用",
                 bg=self.panel, fg=self.dim, font=self.f9).pack(side="left", padx=(12, 0))
        pk_lbl = tk.Label(p4, text="紧急停止", bg=self.panel, fg=self.fg,
                          font=self.f10)
        pk_lbl.grid(row=3, column=0, sticky="w", **pad)
        self._tip(pk_lbl, TIP_PANIC)
        pf = tk.Frame(p4, bg=self.panel)
        pf.grid(row=3, column=1, columnspan=3, sticky="w", **pad)
        self.panic_var = tk.StringVar(value=self.engine.cfg.get("panic_name", "End"))
        pk_cb = ttk.Combobox(pf, textvariable=self.panic_var, values=list(cfg.HOTKEY_VK.keys()),
                             state="readonly", width=14, font=self.f10)
        pk_cb.pack(side="left")
        pk_cb.bind("<<ComboboxSelected>>", self._panic_changed)
        tk.Label(pf, text="推理中按下立即停止全部控制", bg=self.panel, fg=self.dim,
                 font=self.f9).pack(side="left", padx=(12, 0))
        ae_lbl = tk.Label(p4, text="跟随辅助", bg=self.panel, fg=self.fg,
                          font=self.f10)
        ae_lbl.grid(row=4, column=0, sticky="w", **pad)
        self._tip(ae_lbl, TIP_AEN)
        af = tk.Frame(p4, bg=self.panel)
        af.grid(row=4, column=1, columnspan=3, sticky="w", **pad)
        self.aen_var = tk.StringVar(value=self.engine.cfg.get("aim_enable_name", "F8"))
        ae_cb = ttk.Combobox(af, textvariable=self.aen_var,
                             values=list(cfg.HOTKEY_VK.keys()) + ["自定义"],
                             state="readonly", width=14, font=self.f10)
        ae_cb.pack(side="left")
        ae_cb.bind("<<ComboboxSelected>>", self._aim_enable_changed)
        self.aevk_entry = tk.Entry(af, width=6, bg="#22262e", fg=self.fg,
                                   insertbackground=self.fg, relief="flat",
                                   font=self.f9)
        self.aevk_entry.insert(0, str(int(self.engine.cfg.get("aim_enable_vk", 0x77))))
        self.aevk_entry.pack(side="left", padx=(8, 0))
        self.aevk_entry.bind("<KeyRelease>", self._aevk_typed)
        tk.Label(af, text="按下切换跟随辅助开/关（信息显示在日志与状态栏）", bg=self.panel, fg=self.dim,
                 font=self.f9).pack(side="left", padx=(12, 0))
        # —— 触发辅助（自动开枪）：开关+热键+间隔同模块，关闭时隐藏参数 ——
        tgf = tk.Frame(p4, bg=self.panel)
        tgf.grid(row=13, column=0, columnspan=4, sticky="w", padx=14, pady=2)
        self.trig_var = tk.BooleanVar(value=bool(self.engine.cfg.get("trigger_enabled", False)))
        tk.Checkbutton(tgf, text="触发辅助", variable=self.trig_var,
                       bg=self.panel, fg=self.fg, selectcolor="#22262e",
                       activebackground=self.panel, activeforeground=self.fg,
                       highlightthickness=0, bd=0, font=self.f9,
                       command=self._trigger_changed).pack(side="left")
        tk.Label(tgf, text="", bg=self.panel).pack(side="left")
        self.trig_hk_var = tk.StringVar(value=str(self.engine.cfg.get("trigger_name", "未设置")))
        self.trig_hk_pad = {"side": "left"}
        self.trig_cb = ttk.Combobox(tgf, textvariable=self.trig_hk_var,
                                    values=list(cfg.HOTKEY_VK.keys()),
                                    state="readonly", width=12,
                                    font=self.f9)
        self.trig_cb.pack(**self.trig_hk_pad)
        self._tip(self.trig_cb, "触发辅助按住键：按住时准星进入目标框自动开枪。\n"
                                "不要与跟随/瞬狙热键设成同一个键。")
        self.trig_cb.bind("<<ComboboxSelected>>", self._trigger_changed)
        self.ti_lbl = tk.Label(tgf, text="触发间隔", bg=self.panel, fg=self.fg,
                               font=self.f9)
        self.ti_pad = {"side": "left", "padx": (16, 6)}
        self.ti_lbl.pack(**self.ti_pad)
        self.ti_var = tk.DoubleVar(value=float(self.engine.cfg.get("trigger_delay_ms", 50.0)))
        self.ti_scale = tk.Scale(tgf, variable=self.ti_var, from_=10, to=300,
                                 resolution=10, orient="horizontal", length=130,
                                 bg=self.panel, fg=self.fg, highlightthickness=0,
                                 troughcolor="#2a2f3a", bd=0, showvalue=True,
                                 font=self.f8,
                                 command=lambda v: self.engine.update_cfg("trigger_delay_ms", float(v)))
        self.ti_scale.pack(side="left", padx=(0, 6))
        self._tip(self.ti_lbl, PARAM_TIPS["trigger_delay_ms"])
        self._tip(self.ti_scale, PARAM_TIPS["trigger_delay_ms"])
        self._trigger_toggle()
        win_lbl = tk.Label(p4, text="生效窗口", bg=self.panel, fg=self.fg,
                           font=self.f10)
        win_lbl.grid(row=4, column=0, sticky="w", **pad)
        self._tip(win_lbl, TIP_WIN)
        wf = tk.Frame(p4, bg=self.panel)
        wf.grid(row=4, column=1, columnspan=3, sticky="w", **pad)
        self.win_var = tk.StringVar(value=self.engine.cfg.get("win_filter", "") or "")
        we = tk.Entry(wf, textvariable=self.win_var, width=22, bg="#22262e", fg=self.fg,
                      insertbackground=self.fg, relief="flat", font=self.f9)
        we.pack(side="left")
        self.win_var.trace_add("write", self._win_changed)
        tk.Label(wf, text="仅游戏窗口生效（标题包含关键字），留空=全局", bg=self.panel, fg=self.dim,
                 font=self.f9).pack(side="left", padx=(10, 0))
        params = (
            ("NMS IoU", "nms_iou", 0.3, 0.7, 0.05, 0), ("检测帧率", "detect_fps", 60.0, 240.0, 10.0, 1),
            ("跟随范围(px)", "fov_radius", 0.0, 300.0, 5.0, 0), ("跟随判定(px)", "lock_radius", 5.0, 40.0, 1.0, 1),
            ("跟随点Y偏移", "aim_offset_y", -0.5, 0.5, 0.05, 0), ("鼠标速度", "aim_speed", 0.1, 1.0, 0.05, 1),
            ("收尾死区(px)", "deadzone", 1.0, 6.0, 0.5, 0),
            ("视角增益K", "sens_k", 0.5, 6.0, 0.05, 0),
        )
        self._param_vars = {}
        self._param_vars["trigger_delay_ms"] = self.ti_var   # 触发模块在循环前构建
        for i, (text, key, frm, to, res, col) in enumerate(params):
            self._param_scale(p4, 6 + i // 2, text, key, frm, to, res, col,
                              PARAM_TIPS.get(key, ""))
        # —— 曲线平滑：开关+强度滑条同模块，关闭时隐藏滑条 ——
        cuf = tk.Frame(p4, bg=self.panel)
        cuf.grid(row=11, column=0, columnspan=4, sticky="w", padx=14, pady=2)
        self.curve_var = tk.BooleanVar(value=bool(self.engine.cfg.get("curve_enabled", True)))
        ck = tk.Checkbutton(cuf, text="曲线平滑", variable=self.curve_var,
                            bg=self.panel, fg=self.fg, selectcolor="#22262e",
                            activebackground=self.panel, activeforeground=self.fg,
                            highlightthickness=0, bd=0, font=self.f9,
                            command=self._curve_changed)
        ck.pack(side="left")
        self._tip(ck, "曲线平滑：鼠标沿贝塞尔弧线接近目标（拟人轨迹），\n"
                      "方向弯曲、步长不变（收敛速率/增益K标定不受影响）。\n"
                      "开启后显示「曲线强度」滑条；关闭=直线收敛。")
        self.cu_lbl = tk.Label(cuf, text="曲线强度", bg=self.panel, fg=self.fg,
                               font=self.f9)
        self._cu_pad = {"side": "left", "padx": (16, 6)}
        self.cu_lbl.pack(**self._cu_pad)
        self.cu_var = tk.DoubleVar(value=float(self.engine.cfg.get("curve_strength", 0.18)))
        self.cu_scale = tk.Scale(cuf, variable=self.cu_var, from_=0.0, to=0.4,
                                 resolution=0.02, orient="horizontal", length=150,
                                 bg=self.panel, fg=self.fg, highlightthickness=0,
                                 troughcolor="#2a2f3a", bd=0, showvalue=True,
                                 font=self.f8,
                                 command=lambda v: self.engine.update_cfg("curve_strength", float(v)))
        self.cu_scale.pack(side="left", padx=(0, 6))
        self._tip(self.cu_lbl, PARAM_TIPS["curve_strength"])
        self._tip(self.cu_scale, PARAM_TIPS["curve_strength"])
        self._param_vars["curve_strength"] = self.cu_var
        self._curve_toggle()
        # —— 速度预测补偿：速度EMA外推抵消捕获→推理→移动的端到端延迟 ——
        prf = tk.Frame(p4, bg=self.panel)
        prf.grid(row=10, column=0, columnspan=4, sticky="w", padx=14, pady=2)
        self.aim_pred_var = tk.BooleanVar(value=bool(self.engine.cfg.get("aim_predict", True)))
        pk = tk.Checkbutton(prf, text="速度预测补偿", variable=self.aim_pred_var,
                            bg=self.panel, fg=self.fg, selectcolor="#22262e",
                            activebackground=self.panel, activeforeground=self.fg,
                            highlightthickness=0, bd=0, font=self.f9,
                            command=self._aim_predict_changed)
        pk.pack(side="left")
        self._tip(pk, "速度预测补偿：按目标速度外推「1帧间隔+推理耗时」的位移，\n"
                      "高速横移目标不再滞后。目标急停/急转时可能轻微过冲，\n"
                      "关闭=纯跟随当前帧位置。")
        self.pex_lbl = tk.Label(prf, text="预测补偿", bg=self.panel, fg=self.fg,
                                font=self.f9)
        self.pex_lbl.pack(side="left", padx=(16, 6))
        self.pex_var = tk.DoubleVar(value=float(self.engine.cfg.get("predict_extra_ms", 16.0)))
        self.pex_scale = tk.Scale(prf, variable=self.pex_var, from_=0, to=50,
                                  resolution=2, orient="horizontal", length=110,
                                  bg=self.panel, fg=self.fg, highlightthickness=0,
                                  troughcolor="#2a2f3a", bd=0, showvalue=True,
                                  font=self.f8,
                                  command=lambda v: self.engine.update_cfg("predict_extra_ms", float(v)))
        self.pex_scale.pack(side="left", padx=(0, 6))
        self._tip(self.pex_lbl, "预测补偿(ms)：额外补偿游戏渲染+显示器延迟。\n"
                                "60fps游戏/60Hz屏≈16-32；144fps≈7-14；240fps≈4-8。\n"
                                "调太大目标急停时会甩过头，调小滞后。")
        self._tip(self.pex_scale, "预测补偿(ms)：额外补偿游戏渲染+显示器延迟。\n"
                                  "60fps游戏/60Hz屏≈16-32；144fps≈7-14；240fps≈4-8。\n"
                                  "调太大目标急停时会甩过头，调小滞后。")
        self._param_vars["predict_extra_ms"] = self.pex_var
        # —— 瞬狙辅助：开关+热键+间隔+增益K同模块，关闭时隐藏参数 ——
        snf = tk.Frame(p4, bg=self.panel)
        snf.grid(row=12, column=0, columnspan=4, sticky="w", padx=14, pady=2)
        snr1 = tk.Frame(snf, bg=self.panel)
        snr1.pack(side="top", anchor="w")
        snr2 = tk.Frame(snf, bg=self.panel)
        snr2.pack(side="top", anchor="w")
        self.snap_var = tk.BooleanVar(value=bool(self.engine.cfg.get("snap_enabled", False)))
        sk = tk.Checkbutton(snr1, text="瞬狙辅助", variable=self.snap_var,
                            bg=self.panel, fg=self.fg, selectcolor="#22262e",
                            activebackground=self.panel, activeforeground=self.fg,
                            highlightthickness=0, bd=0, font=self.f9,
                            command=self._snap_changed)
        sk.pack(side="left")
        self._tip(sk, "瞬狙辅助（PK抓瞬）：按住瞬狙热键时，视口出现目标立即\n"
                      "吸附，确认吸上（误差<12px）才自动开一枪——闭环判定，\n"
                      "吸不上不会空枪。吸附点=「跟随点Y偏移」位置。\n"
                      "吸附不稳调「瞬狙增益K」，连狙调「狙击间隔」。优先级高于跟随。")
        self.snap_hk_var = tk.StringVar(value=str(self.engine.cfg.get("snap_name", "未设置")))
        self.sn_pad = {"side": "left"}
        self.sn_cb = ttk.Combobox(snr1, textvariable=self.snap_hk_var,
                                  values=HOTKEY_NAMES, width=10, state="readonly",
                                  font=self.f9)
        self.sn_cb.pack(**self.sn_pad)
        self._tip(self.sn_cb, "瞬狙热键：按住该键启用瞬狙辅助。\n"
                              "不要与跟随/触发键相同，也别用右键(开镜会变灵敏度)。")
        self.sn_cb.bind("<<ComboboxSelected>>", self._snap_changed)
        self.sn_lbl = tk.Label(snr1, text="狙击间隔", bg=self.panel, fg=self.fg,
                               font=self.f9)
        self.sn_pad2 = {"side": "left", "padx": (16, 6)}
        self.sn_lbl.pack(**self.sn_pad2)
        self.sn_var = tk.DoubleVar(value=float(self.engine.cfg.get("snap_interval_ms", 400.0)))
        self.sn_scale = tk.Scale(snr1, variable=self.sn_var, from_=0, to=1000,
                                 resolution=10, orient="horizontal", length=130,
                                 bg=self.panel, fg=self.fg, highlightthickness=0,
                                 troughcolor="#2a2f3a", bd=0, showvalue=True,
                                 font=self.f8,
                                 command=lambda v: self.engine.update_cfg("snap_interval_ms", float(v)))
        self.sn_scale.pack(side="left", padx=(0, 6))
        self._tip(self.sn_lbl, "狙击间隔(ms)：吸上开一枪后的冷却。\n"
                               "0=无间隔（吸上即开枪，可连狙）。")
        self._tip(self.sn_scale, "狙击间隔(ms)：吸上开一枪后的冷却。\n"
                                 "0=无间隔（吸上即开枪，可连狙）。")
        self._param_vars["snap_interval_ms"] = self.sn_var
        self.sk_lbl = tk.Label(snr2, text="瞬狙增益K", bg=self.panel, fg=self.fg,
                               font=self.f9)
        self.sk_pad = {"side": "left", "padx": (0, 6)}
        self.sk_lbl.pack(**self.sk_pad)
        self.sk_var = tk.DoubleVar(value=float(self.engine.cfg.get("snap_k", 1.0)))
        self.sk_scale = tk.Scale(snr2, variable=self.sk_var, from_=0.3, to=6.0,
                                 resolution=0.05, orient="horizontal", length=130,
                                 bg=self.panel, fg=self.fg, highlightthickness=0,
                                 troughcolor="#2a2f3a", bd=0, showvalue=True,
                                 font=self.f8,
                                 command=lambda v: self.engine.update_cfg("snap_k", float(v)))
        self.sk_scale.pack(side="left", padx=(0, 6))
        self._tip(self.sk_lbl, "瞬狙增益K：瞬狙吸附专用（与跟随「视角增益K」独立）。\n"
                               "调法：按住瞬狙键看吸附——过冲甩开=K偏小→调大；\n"
                               "吸不满/吸附慢=K偏大→调小。一步吸附不回弹即调准。")
        self._tip(self.sk_scale, "瞬狙增益K：瞬狙吸附专用（与跟随「视角增益K」独立）。\n"
                                 "调法：按住瞬狙键看吸附——过冲甩开=K偏小→调大；\n"
                                 "吸不满/吸附慢=K偏大→调小。一步吸附不回弹即调准。")
        self._param_vars["snap_k"] = self.sk_var
        self.sp_lbl = tk.Label(snr2, text="瞬狙速度", bg=self.panel, fg=self.fg,
                               font=self.f9)
        self.sp_pad = {"side": "left", "padx": (16, 6)}
        self.sp_lbl.pack(**self.sp_pad)
        self.sp_var = tk.DoubleVar(value=float(self.engine.cfg.get("snap_speed", 1.0)))
        self.sp_scale = tk.Scale(snr2, variable=self.sp_var, from_=0.2, to=1.0,
                                 resolution=0.05, orient="horizontal", length=110,
                                 bg=self.panel, fg=self.fg, highlightthickness=0,
                                 troughcolor="#2a2f3a", bd=0, showvalue=True,
                                 font=self.f8,
                                 command=lambda v: self.engine.update_cfg("snap_speed", float(v)))
        self.sp_scale.pack(side="left", padx=(0, 6))
        self._tip(self.sp_lbl, "瞬狙速度：吸附步长占剩余误差的比例上限（与增益K平衡）。\n"
                               "1.0=全速吸附（配合K标准=最快）；仍有点过冲就降到\n"
                               "0.7~0.8；吸附太肉调回1.0并检查增益K是否调准。")
        self._tip(self.sp_scale, "瞬狙速度：吸附步长占剩余误差的比例上限（与增益K平衡）。\n"
                                 "1.0=全速吸附（配合K标准=最快）；仍有点过冲就降到\n"
                                 "0.7~0.8；吸附太肉调回1.0并检查增益K是否调准。")
        self._param_vars["snap_speed"] = self.sp_var
        self.so_lbl = tk.Label(snr3 := tk.Frame(snf, bg=self.panel),
                               text="瞬狙瞄点", bg=self.panel, fg=self.fg,
                               font=self.f9)
        snr3.pack(side="top", anchor="w")
        self.so_lbl.pack(side="left", padx=(0, 6))
        self.so_var = tk.DoubleVar(value=float(self.engine.cfg.get("snap_offset_y", -0.5)))
        self.so_scale = tk.Scale(snr3, variable=self.so_var, from_=-0.5, to=0.5,
                                 resolution=0.05, orient="horizontal", length=110,
                                 bg=self.panel, fg=self.fg, highlightthickness=0,
                                 troughcolor="#2a2f3a", bd=0, showvalue=True,
                                 font=self.f8,
                                 command=lambda v: self.engine.update_cfg("snap_offset_y", float(v)))
        self.so_scale.pack(side="left", padx=(0, 6))
        self._tip(self.so_lbl, "瞬狙瞄点：吸附瞄准框内位置。\n"
                               "-0.5=框顶(爆头线，默认)，0=框中心，+0.5=框底。\n"
                               "独立于跟随的「跟随点Y偏移」。")
        self._tip(self.so_scale, "瞬狙瞄点：吸附瞄准框内位置。\n"
                                 "-0.5=框顶(爆头线，默认)，0=框中心，+0.5=框底。\n"
                                 "独立于跟随的「跟随点Y偏移」。")
        self._param_vars["snap_offset_y"] = self.so_var
        # —— 瞬狙独立检测/选择参数（与跟随完全隔离，改跟随不影响瞬狙）——
        snr4 = tk.Frame(snf, bg=self.panel)
        snr4.pack(side="top", anchor="w")
        self.sfl_lbl = tk.Label(snr4, text="瞬狙FOV", bg=self.panel, fg=self.fg,
                                font=self.f9)
        self.sfl_lbl.pack(side="left", padx=(0, 6))
        self.sfl_var = tk.DoubleVar(value=float(self.engine.cfg.get("snap_fov_radius", 0.0)))
        self.sfl_scale = tk.Scale(snr4, variable=self.sfl_var, from_=0, to=400,
                                  resolution=10, orient="horizontal", length=110,
                                  bg=self.panel, fg=self.fg, highlightthickness=0,
                                  troughcolor="#2a2f3a", bd=0, showvalue=True,
                                  font=self.f8,
                                  command=lambda v: self.engine.update_cfg("snap_fov_radius", float(v)))
        self.sfl_scale.pack(side="left", padx=(0, 6))
        self._tip(self.sfl_lbl, "瞬狙FOV(px)：瞬狙模式下仅准星该半径内目标可选。\n"
                                "0=不限。独立于跟随的「FOV范围」。")
        self._tip(self.sfl_scale, "瞬狙FOV(px)：瞬狙模式下仅准星该半径内目标可选。\n"
                                  "0=不限。独立于跟随的「FOV范围」。")
        self._param_vars["snap_fov_radius"] = self.sfl_var
        self.scp_lbl = tk.Label(snr4, text="瞬狙置信度", bg=self.panel, fg=self.fg,
                                font=self.f9)
        self.scp_lbl.pack(side="left", padx=(16, 6))
        self.scp_var = tk.DoubleVar(value=float(self.engine.cfg.get("snap_conf", 0.0)))
        self.scp_scale = tk.Scale(snr4, variable=self.scp_var, from_=0, to=0.95,
                                  resolution=0.05, orient="horizontal", length=110,
                                  bg=self.panel, fg=self.fg, highlightthickness=0,
                                  troughcolor="#2a2f3a", bd=0, showvalue=True,
                                  font=self.f8,
                                  command=lambda v: self.engine.update_cfg("snap_conf", float(v)))
        self.scp_scale.pack(side="left", padx=(0, 6))
        self._tip(self.scp_lbl, "瞬狙置信度：瞬狙模式下的最低检测置信度。\n"
                                "0=用全局置信度。设高可过滤误检（狙不能容忍空枪）。")
        self._tip(self.scp_scale, "瞬狙置信度：瞬狙模式下的最低检测置信度。\n"
                                  "0=用全局置信度。设高可过滤误检（狙不能容忍空枪）。")
        self._param_vars["snap_conf"] = self.scp_var
        snr5 = tk.Frame(snf, bg=self.panel)
        snr5.pack(side="top", anchor="w")
        self.sst_lbl = tk.Label(snr5, text="瞬狙策略", bg=self.panel, fg=self.fg,
                                font=self.f9)
        self.sst_lbl.pack(side="left", padx=(0, 6))
        self.sst_var = tk.StringVar(value=str(self.engine.cfg.get("snap_strategy", "最近中心")))
        self.sst_cb = ttk.Combobox(snr5, textvariable=self.sst_var,
                                   values=("最近中心", "最高置信度"), width=10,
                                   state="readonly", font=self.f9)
        self.sst_cb.pack(side="left", padx=(0, 6))
        self._tip(self.sst_cb, "瞬狙目标选择策略：独立于跟随策略。\n"
                               "最近中心=离准星最近的优先；最高置信度=检测框最实的优先。")
        self.sst_cb.bind("<<ComboboxSelected>>",
                         lambda e: self.engine.update_cfg("snap_strategy", self.sst_var.get()))
        self._param_vars["snap_strategy"] = self.sst_var
        self.sap_var = tk.BooleanVar(value=bool(self.engine.cfg.get("snap_aim_predict", True)))
        sap = tk.Checkbutton(snr5, text="瞬狙预测", variable=self.sap_var,
                             bg=self.panel, fg=self.fg, selectcolor="#22262e",
                             activebackground=self.panel, activeforeground=self.fg,
                             highlightthickness=0, bd=0, font=self.f9,
                             command=lambda: self.engine.update_cfg("snap_aim_predict", self.sap_var.get()))
        self._snap_predict_widget = sap
        sap.pack(side="left", padx=(10, 0))
        self._tip(sap, "瞬狙速度预测：独立于跟随的「速度预测补偿」。\n"
                       "瞬狙目标多为横移方向，预测可补偿吸附延迟。")
        self._param_vars["snap_aim_predict"] = self.sap_var
        self._snap_toggle()
        # —— 启动与状态 ——
        p5 = self._panel()
        p5.pack(fill="x", padx=14, pady=4)
        btnf = tk.Frame(p5, bg=self.panel)
        btnf.pack(fill="x", padx=14, pady=10)
        self.btn_start = tk.Button(btnf, text="▶ 开始推理", bg="#0078d4", fg="white",
                                   activebackground="#1084e8", activeforeground="white",
                                   relief="flat", width=14, bd=0, cursor="hand2",
                                   font=self.f11b, command=self._toggle_run)
        self.btn_start.pack(side="left", padx=(0, 10))
        self.btn_preview = tk.Button(btnf, text="⛶ 开启预览", bg="#2a2f3a", fg=self.fg,
                                     activebackground="#3a4150", activeforeground=self.fg,
                                     relief="flat", width=14, bd=0, cursor="hand2",
                                     font=self.f11b, command=self._toggle_preview)
        self.btn_preview.pack(side="left")
        self.btn_reset = tk.Button(btnf, text="⟲ 重置参数", bg="#2a2f3a", fg=self.fg,
                                   activebackground="#3a4150", activeforeground=self.fg,
                                   relief="flat", width=14, bd=0, cursor="hand2",
                                   font=self.f11b,
                                   command=self._reset_params)
        self.btn_reset.pack(side="left", padx=(10, 0))
        self._tip(self.btn_reset, TIP_RESET)
        self.btn_cal = tk.Button(btnf, text="K自动标定", bg="#2a2f3a", fg=self.fg,
                                 activebackground="#3a4150", activeforeground=self.fg,
                                 relief="flat", width=14, bd=0, cursor="hand2",
                                 font=self.f11b,
                                 command=self._calibrate_k)
        self.btn_cal.pack(side="left", padx=(10, 0))
        self._tip(self.btn_cal, "K自动标定：推理+预览运行中点击，程序自动小幅移动视角\n"
                                "并测量实际增益，直接算出「视角增益K」。\n"
                                "标定后把鼠标速度调回1.0体验一步吸附。\n"
                                "请在游戏内画面（非菜单/静止场景）执行。")
        # —— 配置档案 ——
        p_pf = self._panel()
        p_pf.pack(fill="x", padx=14, pady=4)
        self._title_label(p_pf, "── 配置档案（按游戏保存/一键切换整套参数）").grid(
            row=0, column=0, columnspan=4, sticky="w", **pad)
        prf = tk.Frame(p_pf, bg=self.panel)
        prf.grid(row=1, column=0, columnspan=4, sticky="w", **pad)
        self.prof_var = tk.StringVar(value="")
        self.prof_cb = ttk.Combobox(prf, textvariable=self.prof_var,
                                    values=cfg.list_profiles(), state="readonly",
                                    width=20, font=self.f10)
        self.prof_cb.pack(side="left")
        self._tip(self.prof_cb, "配置档案：保存当前全部参数（含热键/类别）为命名档案，\n"
                                "换游戏时一键载入。下拉框点击时自动刷新列表。")
        self.prof_cb.bind("<Button-1>", self._prof_refresh)
        for text, cmd in (("保存当前", self._prof_save), ("载入", self._prof_load),
                          ("删除", self._prof_delete)):
            tk.Button(prf, text=text, bg="#2a2f3a", fg=self.fg,
                      activebackground="#3a4150", activeforeground=self.fg,
                      relief="flat", bd=0, width=8, cursor="hand2",
                      font=self.f9, command=cmd).pack(side="left", padx=(8, 0))
        stat = tk.Frame(p5, bg=self.panel)
        stat.pack(fill="x", padx=14, pady=(0, 10))
        self.status_vars = {}
        self.status_labels = {}
        for i, name in enumerate(("状态", "设备", "帧率", "耗时", "检测", "捕获", "跟随", "持续", "运行")):
            box = tk.Frame(stat, bg=self.panel)
            box.grid(row=0, column=i, padx=(0, 10), sticky="w")
            tk.Label(box, text=name, bg=self.panel, fg=self.dim,
                     font=self.f9).pack(anchor="w")
            var = tk.StringVar(value="-")
            val_lbl = tk.Label(box, textvariable=var, bg=self.panel, fg=self.green,
                               font=self.f10b)
            val_lbl.pack(anchor="w")
            self.status_vars[name] = var
            self.status_labels[name] = val_lbl
        self.log_text = tk.Text(self.body, height=4, bg="#101216", fg="#9adfbf",
                                insertbackground=self.fg, relief="flat", bd=0,
                                font=self.f9, state="disabled")
        self.log_text.pack(fill="both", expand=True, padx=14, pady=(4, 10))
        self.log_text.tag_configure("dim", foreground="#5c6470")
        # 日志可复制：Ctrl+C 复制（无选中时复制全部），右键菜单含复制/清空
        self.log_menu = tk.Menu(self.log_text, tearoff=0)
        self.log_menu.add_command(label="复制选中", command=self._copy_log_sel)
        self.log_menu.add_command(label="复制全部", command=self._copy_log_all)
        self.log_menu.add_separator()
        self.log_menu.add_command(label="清空日志", command=self._clear_log)
        self.log_text.bind("<Button-1>", lambda e: self.log_text.focus_set())
        self.log_text.bind("<Control-c>", self._copy_log_sel)
        self.log_text.bind("<Control-C>", self._copy_log_sel)
        self.log_text.bind("<Button-3>", lambda e: self.log_menu.tk_popup(e.x_root, e.y_root))
        self._log("[提示] 日志可鼠标选中后 Ctrl+C 复制；右键菜单支持复制全部/清空")
        self._log("[启动] 系统就绪，模型加载中...")
    def _param_scale(self, parent, row, text, key, frm, to, res, col, tip=""):
        pad = {"padx": 14, "pady": 2}
        lbl = tk.Label(parent, text=text, bg=parent["bg"], fg=self.fg,
                       font=self.f9)
        lbl.grid(row=row, column=col * 2, sticky="w", **pad)
        var = tk.DoubleVar(value=float(self.engine.cfg.get(key, frm)))
        s = tk.Scale(parent, variable=var, from_=frm, to=to, resolution=res,
                     orient="horizontal", length=150, bg=parent["bg"], fg=self.fg,
                     highlightthickness=0, troughcolor="#2a2f3a", bd=0,
                     showvalue=True, font=self.f8)
        s.grid(row=row, column=col * 2 + 1, sticky="w", padx=(0, 6))
        s.config(command=lambda v, k=key: self.engine.update_cfg(k, float(v)))
        if tip:
            self._tip(lbl, tip)
            self._tip(s, tip)
        self._param_vars[key] = var
    def _copy_log_sel(self, event=None):
        """Ctrl+C：复制选中文本，未选中则复制全部日志"""
        try:
            text = self.log_text.get("sel.first", "sel.last")
        except tk.TclError:
            text = self.log_text.get("1.0", "end-1c")
        if text:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
        return "break"
    def _copy_log_all(self):
        text = self.log_text.get("1.0", "end-1c")
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self._log("[日志] 全部日志已复制到剪贴板")
    def _clear_log(self):
        self.log_text.configure(state="normal")
        self.log_text.delete("1.0", "end")
        self.log_text.configure(state="disabled")
    def _log(self, msg):
        self._logq.put(str(msg))
        try:
            os.makedirs(cfg.LOG_DIR, exist_ok=True)
            path = os.path.join(cfg.LOG_DIR, time.strftime("cctools_%Y%m%d.log"))
            try:
                # 简单轮转：单日日志超5MB改名留档，防止无限增长
                if os.path.isfile(path) and os.path.getsize(path) > 5 * 1024 * 1024:
                    os.replace(path, path + ".old")
            except Exception:
                pass
            with open(path, "a", encoding="utf-8") as f:
                f.write(time.strftime("[%H:%M:%S] ") + str(msg) + "\n")
        except Exception:
            pass
    def _append_log(self, msg):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", msg + "\n")
        self.log_text.see("end")
        self.log_text.configure(state="disabled")
        print(msg, flush=True)
    @staticmethod
    def _fmt_dur(t):
        t = int(t or 0)
        return f"{t // 60}分{t % 60}秒" if t >= 60 else f"{t}秒"
    def _int(self, var, default):
        try:
            return int(var.get())
        except Exception:
            return default
    def _build_class_panel(self):
        names = self.engine.model_info.get("names", {})
        if not names:
            return
        self.class_built = True
        family = self.engine.model_info.get("family", "未知")
        self._set_model_label(f"模型：{family}，共{len(names)}类", self.green)
        self._log(f"[类别] 模型版本：{family}")
        # 检测区域自动匹配模型输入尺寸（模型按该尺度训练）
        size = int(getattr(self.engine.detector, "input_size", 0) or 640)
        self.capsize_var.set(str(size))
        self.cap_text.set(f"屏幕中心 {size}×{size}")
        inner = tk.Frame(self.class_canvas, bg=self.panel)
        self.class_canvas.create_window((0, 0), window=inner, anchor="nw")
        ids = sorted(names.keys())
        saved = self.engine.get_selected_classes()   # 恢复上次保存的类别筛选（None=全选）
        # 列数按内容实际宽度自适应（字体放大后固定4列会把名称裁切）：
        # 测量最长项宽 → cols=画布宽÷项宽，行高按字体行距 → 画布高度自适应
        import tkinter.font as _f
        fontobj = _f.Font(family="Microsoft YaHei UI", size=self.f10[1])
        longest = max((f"{cid}. {names[cid]}" for cid in ids), key=len)
        item_w = fontobj.measure(longest) + 46   # +勾选框与内边距
        cw = self.class_canvas.winfo_width() or int(490 * self._ui_scale)
        cols = max(1, min(6, cw // max(120, item_w)))
        row_h = fontobj.metrics("linespace") + 10
        rows = (len(ids) + cols - 1) // cols
        self.class_canvas.configure(height=max(1, rows) * row_h + 6)
        for i, cid in enumerate(ids):
            var = tk.BooleanVar(value=(True if saved is None else cid in saved))
            var.trace_add("write", lambda *a: self._sync_classes())
            cbx = tk.Checkbutton(inner, text=f"{cid}. {names[cid]}", variable=var,
                                 bg=self.panel, fg=self.fg, selectcolor="#22262e",
                                 activebackground=self.panel, activeforeground=self.fg,
                                 highlightthickness=0, bd=0, font=self.f10)
            cbx.grid(row=i // cols, column=i % cols, padx=10, pady=2, sticky="w")
            self.class_widgets[cid] = var
        inner.update_idletasks()
        self.class_canvas.configure(scrollregion=self.class_canvas.bbox("all"))
        self.class_canvas.bind("<MouseWheel>", lambda e: self.class_canvas.yview_scroll(-1 * (e.delta // 120), "units"))
        self._sync_classes()
    def _sync_classes(self):
        sel = [cid for cid, var in self.class_widgets.items() if var.get()]
        self.engine.set_classes(sel)
    def _choose_model(self):
        if self.engine.running:
            self._log("[模型] 请先停止推理再切换模型")
            return
        init_dir = os.path.dirname(self.engine.cfg.get("model_path") or "") or None
        path = filedialog.askopenfilename(title="选择YOLO ONNX模型", initialdir=init_dir,
                                          filetypes=[("ONNX模型", "*.onnx"), ("全部文件", "*.*")])
        if not path:
            return
        self.class_built = False
        self.class_widgets = {}
        self.class_canvas.delete("all")
        self._set_model_label(f"模型：加载中 {os.path.basename(path)}...", self.dim)
        self._log(f"[模型] 正在加载：{path}")
        self.engine.load_model(path)
    def _set_all_classes(self, on):
        for var in self.class_widgets.values():
            var.set(on)
    def _apply_screen_scale(self):
        """按软件所在显示器动态自适应（先于_build_ui，否则控件不重排）。
        初始缩放=1.35×屏高/1080（1080p基准），上限2.2——用户可拖窗口角
        任意缩放（_on_root_resize防抖重建，内容等比跟随）。窗口初始高度
        =屏工作区92%。gui_scale.json {"scale":x} 手动覆盖优先"""
        try:
            from core.capture import monitor_resolution
            mon = self.engine.cfg.get("monitor") if hasattr(self.engine, "cfg") else None
            res = monitor_resolution(mon)
            if not res:
                for name, _ in list_monitors():
                    res = monitor_resolution(name)
                    if res:
                        break
            if not res:
                return
            w, h, work_h, dpi = res
            manual = 0.0
            try:
                with open(os.path.join(cfg.APP_DIR, "gui_scale.json"), encoding="utf-8") as f:
                    manual = float(json.load(f).get("scale", 0))
            except Exception:
                pass
            s = manual if manual > 0.1 else min(2.2, max(1.15, 1.35 * h / 1080.0))
            self._ui_scale = s
            self.root.tk.call("tk", "scaling", s)
            # 窗口初始尺寸：宽=内容自然宽(521px基准@1.0+边框)，高=工作区92%
            self.root.geometry(f"{int(521 * s + 24)}x{int(work_h * 0.92)}")
        except Exception:
            pass
    def _install_sizing_hook(self):
        """子类化窗口过程截获WM_SIZING(0x0214)取拖拽方向：wParam=
        WMSZ_LEFT(1)/RIGHT(2)/TOP(3)/TOPLEFT(4)/TOPRIGHT(5)/BOTTOM(6)/
        BOTTOMLEFT(7)/BOTTOMRIGHT(8)。tkinter的<Configure>只报新宽高不报
        方向，无法区分拖边还是拖角。另截WM_SIZE(0x0005)且wParam==2
        (SIZE_MAXIMIZED)按右下角(8)处理（最大化=内容等比铺满）。
        返回回调对象由调用方永久持有——ctypes回调对象被GC释放=窗口过程
        变悬空函数指针，下次任何消息都崩（与GC毒对象同理）"""
        try:
            u32 = ctypes.windll.user32
            u32.GetParent.argtypes = [ctypes.c_void_p]
            u32.GetParent.restype = ctypes.c_void_p
            hwnd = u32.GetParent(self.root.winfo_id())
            if not hwnd:
                self._log("[界面] WM_SIZING钩子未装：取不到顶层窗口句柄")
                return None
            # 64位要点：不显式声明argtypes/restype时ctypes默认按c_int传参，
            # 截断句柄/函数指针 → 崩溃或CallWindowProc失效。
            # 第三参数必须c_void_p：声明c_ssize_t时传FUNCTYPE实例=ArgumentError
            # （实测踩坑：曾被except吞掉=钩子从未装上，拖哪里都不缩放）
            u32.GetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int]
            u32.GetWindowLongPtrW.restype = ctypes.c_ssize_t
            u32.SetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
            u32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
            u32.CallWindowProcW.argtypes = [ctypes.c_ssize_t, ctypes.c_void_p,
                                            ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t]
            u32.CallWindowProcW.restype = ctypes.c_ssize_t
            old = u32.GetWindowLongPtrW(hwnd, -4)   # GWLP_WNDPROC

            def proc(h, msg, wp, lp):
                if msg == 0x0214:                 # WM_SIZING：wp=拖拽边/角代号
                    if not self._sizing_seen:     # 首次截获记日志=钩子确实生效
                        self._sizing_seen = True
                        self._log(f"[界面] WM_SIZING钩子生效（拖拽方向{wp}）")
                    self._sizing_edge, self._sizing_t = wp, time.perf_counter()
                elif msg == 0x0005 and wp == 2:   # WM_SIZE + SIZE_MAXIMIZED
                    self._sizing_edge, self._sizing_t = 8, time.perf_counter()
                return u32.CallWindowProcW(old, h, msg, wp, lp)

            WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_void_p,
                                         ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t)
            new = WNDPROC(proc)
            prev = u32.SetWindowLongPtrW(hwnd, -4, ctypes.cast(new, ctypes.c_void_p))
            if not prev:
                self._log("[界面] WM_SIZING钩子未装：SetWindowLongPtrW返回0")
                return None
            return new
        except Exception as e:
            self._log(f"[界面] WM_SIZING钩子未装：{e}")
            return None
    def _on_root_resize(self, e):
        """拖窗口四角等比缩放内容（宽度变化>7%防抖260ms重建UI）；
        拖上下左右边缘只改窗口尺寸、内容保持原缩放——拖边通常只想
        看更多日志行而非缩放内容。方向由WM_SIZING钩子提供（1.0s新鲜度
        窗口防过期代号误触发程序性改尺寸的缩放）"""
        if e.widget is not self.root or e.width < 220:
            return
        if self._sizing_edge not in (4, 5, 7, 8) \
                or time.perf_counter() - self._sizing_t > 1.0:
            return   # 拖边/程序性改尺寸：不缩放
        tgt = e.width / 545.0
        if abs(tgt - self._ui_scale) / max(self._ui_scale, 0.1) <= 0.07:
            return
        if self._rsz_after:
            try:
                self.root.after_cancel(self._rsz_after)
            except Exception:
                pass
        self._rsz_after = self.root.after(260, lambda: self._apply_ui_scale(tgt))
    def _apply_ui_scale(self, s):
        """应用新缩放：重建全部内容控件（字号/布局/类别列数全部随scale重排）。
        不反设窗口尺寸——用户拖出来多大就是多大"""
        self._rsz_after = None
        s = max(0.8, min(4.0, s))
        if abs(s - self._ui_scale) <= 0.02:
            return
        self._ui_scale = s
        self.root.tk.call("tk", "scaling", s)
        self._set_fonts(s)
        for w in self.body.winfo_children():
            w.destroy()
        self.class_built = False
        self.class_widgets = {}
        self._build_ui()
        self._log(f"[界面] 缩放 x{s:.2f}")
    def _apply_root_guard(self):
        """启动时按配置应用主窗口防截屏"""
        try:
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            mode = capture_guard.apply(hwnd, self.anti_var.get())
            if mode == "排除捕获":
                self._log("[防护] 防截屏已开启：主窗口对微信/QQ/OBS等截图录屏不可见")
            elif mode == "捕获时黑屏":
                self._log("[防护] 系统版本较旧，已降级为“捕获时黑屏”防护模式")
        except Exception:
            pass
    def _anti_capture_changed(self):
        on = self.anti_var.get()
        self.engine.update_cfg("anti_capture", on)
        try:
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            mode = capture_guard.apply(hwnd, on)
            ph = capture_guard.find_window("实时检测预览")
            if ph:
                capture_guard.apply(ph, on)
            if on:
                self._log(f"[防护] 防截屏已开启：{mode}" if mode
                          else "[防护] 防截屏开启失败（系统可能不支持）")
            else:
                self._log("[防护] 防截屏已关闭，截图/录屏可正常捕获本窗口")
        except Exception as e:
            self._log(f"[防护] 防截屏设置异常：{e}")
    def _monitor_changed(self, event=None):
        idx = self.mon_names.index(self.mon_var.get())
        self.engine.update_cfg("monitor", self.mon_devs[idx])
        self._log(f"[捕获] 显示器已切换：{self.mon_var.get()}（下次推理生效）")

    def _capture_method_changed(self, event=None):
        idx = self.capm_names.index(self.capm_var.get())
        self.engine.update_cfg("capture_method", self.capm_keys[idx])
        self._log(f"[捕获] 捕获方式已切换：{self.capm_var.get()}（下次推理生效）")
    def _strategy_changed(self, event=None):
        val = self.strategy_var.get()
        self.engine.update_cfg("strategy", val)
        self._log(f"[跟随] 目标策略已切换：{val}")
    def _backend_changed(self, event=None):
        val = self.backend_var.get()
        self.engine.update_cfg("backend", val)
        self._log(f"[鼠标] 后端已切换：{'罗技驱动' if val == 'logitech' else 'SendInput'}（下次推理生效）")
    def _invert_changed(self, event=None):
        self.engine.update_cfg("invert_y", bool(self.inv_var.get()))
        self._log(f"[鼠标] Y轴反向：{'开' if self.inv_var.get() else '关'}")
    def _spin_changed(self, key, var):
        try:
            val = int(var.get())
        except Exception:
            return
        self.engine.update_cfg(key, val)
    def _hotkey_changed(self, event=None):
        name = self.hotkey_var.get()
        self.engine.update_cfg("hotkey_name", name)
        if name == "自定义":
            vk = self._int(self.vk_entry, 0x06) & 0xFF
        else:
            vk = cfg.HOTKEY_VK.get(name, 0x06)
            self.vk_entry.delete(0, "end")
            self.vk_entry.insert(0, str(vk))
        self.engine.update_cfg("vk", vk)
        self._log(f"[热键] 触发键已设置为：{name} (VK {vk})")
    def _vk_typed(self, event=None):
        if self.hotkey_var.get() != "自定义":
            return
        vk = self._int(self.vk_entry, 0x06) & 0xFF
        self.engine.update_cfg("vk", vk)
    def _hotkey2_changed(self, event=None):
        name = self.hotkey2_var.get()
        self.engine.update_cfg("hotkey2_name", name)
        if name == "自定义":
            vk = self._int(self.vk2_entry, 0) & 0xFF
        else:
            vk = cfg.HOTKEY_VK.get(name, 0)
            self.vk2_entry.delete(0, "end")
            self.vk2_entry.insert(0, str(vk))
        self.engine.update_cfg("vk2", vk)
        self._log("[热键] 触发键2已设置为：{} (VK {})".format(name, vk)
                  + ("" if vk else "（未启用）"))
    def _vk2_typed(self, event=None):
        if self.hotkey2_var.get() != "自定义":
            return
        vk = self._int(self.vk2_entry, 0) & 0xFF
        self.engine.update_cfg("vk2", vk)
    def _panic_changed(self, event=None):
        name = self.panic_var.get()
        vk = cfg.HOTKEY_VK.get(name, 0x23)
        self.engine.update_cfg("panic_name", name)
        self.engine.update_cfg("panic_vk", vk)
        self._log(f"[热键] 紧急停止键已设置为：{name}")
    def _aim_enable_changed(self, event=None):
        name = self.aen_var.get()
        self.engine.update_cfg("aim_enable_name", name)
        if name == "自定义":
            vk = self._int(self.aevk_entry, 0x77) & 0xFF
        else:
            vk = cfg.HOTKEY_VK.get(name, 0x77)
            self.aevk_entry.delete(0, "end")
            self.aevk_entry.insert(0, str(vk))
        self.engine.update_cfg("aim_enable_vk", vk)
        self._log(f"[开关] 跟随辅助键已设置为：{name}" + ("" if vk else "（未启用）"))
    def _aevk_typed(self, event=None):
        if self.aen_var.get() != "自定义":
            return
        vk = self._int(self.aevk_entry, 0x77) & 0xFF
        self.engine.update_cfg("aim_enable_vk", vk)
    def _win_changed(self, *a):
        self.engine.update_cfg("win_filter", self.win_var.get())
    def _calibrate_k(self):
        if not self.engine.running:
            self._log("[标定] 请先开始推理并开启预览，进入游戏画面后再标定")
            return
        self.btn_cal.configure(state="disabled")
        def done(k):
            try:
                self.btn_cal.configure(state="normal")
                if k is not None:
                    self._param_vars["sens_k"].set(float(k))
            except Exception:
                pass
        threading.Thread(target=lambda: self.engine.calibrate_sens_k(on_done=done),
                         daemon=True).start()
    def _trigger_changed(self, *a):
        name = self.trig_hk_var.get()
        vk = int(cfg.HOTKEY_VK.get(name, 0) or 0)
        self.engine.update_cfg("trigger_enabled", bool(self.trig_var.get()))
        self.engine.update_cfg("trigger_name", name)
        self.engine.update_cfg("trigger_vk", vk)
        self._trigger_toggle()
        self._log("[触发] 自动开枪{} · 触发键={}".format(
            "启用" if self.trig_var.get() else "停用", name))
    def _trigger_toggle(self):
        """触发关闭时隐藏热键下拉与间隔滑条（开关与参数同模块联动）"""
        if self.trig_var.get():
            self.trig_cb.pack(**self.trig_hk_pad)
            self.ti_lbl.pack(**self.ti_pad)
            self.ti_scale.pack(side="left", padx=(0, 6))
        else:
            self.trig_cb.pack_forget()
            self.ti_lbl.pack_forget()
            self.ti_scale.pack_forget()
    def _curve_changed(self):
        on = bool(self.curve_var.get())
        self.engine.update_cfg("curve_enabled", on)
        self._log("[跟随] 曲线平滑{}".format("开启" if on else "关闭"))
        self._curve_toggle()
    def _curve_toggle(self):
        """曲线关闭时隐藏强度滑条（开关与滑条同模块联动）"""
        if self.curve_var.get():
            self.cu_lbl.pack(**self._cu_pad)
            self.cu_scale.pack(side="left", padx=(0, 6))
        else:
            self.cu_lbl.pack_forget()
            self.cu_scale.pack_forget()
    def _aim_predict_changed(self):
        on = bool(self.aim_pred_var.get())
        self.engine.update_cfg("aim_predict", on)
        self._log("[跟随] 速度预测补偿{}".format("开启" if on else "关闭"))
    def _capture_scale_changed(self, *a):
        try:
            v = float(self.cap_scale_var.get().rstrip("x"))
        except (ValueError, AttributeError):
            return
        self.engine.update_cfg("capture_scale", v)
        # update_cfg内部已按scale重算capture_size：读回真实区域刷新标签
        size0 = int(self.engine.cfg.get("capture_size", 640))
        self.capsize_var.set(str(size0))
        self.cap_text.set(f"屏幕中心 {size0}×{size0}")
        self._log(f"[捕获] FOV倍率={v:.1f}，区域={size0}×{size0}")
    def _snap_changed(self, *a):
        name = self.snap_hk_var.get()
        vk = int(cfg.HOTKEY_VK.get(name, 0) or 0)
        self.engine.update_cfg("snap_enabled", bool(self.snap_var.get()))
        self.engine.update_cfg("snap_name", name)
        self.engine.update_cfg("snap_vk", vk)
        self._snap_toggle()
        conflict = self.engine.cfg.get("trigger_enabled") and vk == int(
            self.engine.cfg.get("trigger_vk", 0) or 0)
        if vk in (int(self.engine.cfg.get("vk", 0) or 0),
                  int(self.engine.cfg.get("vk2", 0) or 0)) or conflict:
            self._log("[瞬狙] 警告：瞬狙热键与跟随键/已启用的触发键相同，瞬狙不会生效，请换键")
        self._log("[瞬狙] {} · 热键={}".format(
            "启用" if self.snap_var.get() else "停用", name))
    def _snap_toggle(self):
        """瞬狙关闭时隐藏热键/间隔/增益/速度参数（开关与参数同模块联动）"""
        if self.snap_var.get():
            self.sn_cb.pack(**self.sn_pad)
            self.sn_lbl.pack(**self.sn_pad2)
            self.sn_scale.pack(side="left", padx=(0, 6))
            self.sk_lbl.pack(**self.sk_pad)
            self.sk_scale.pack(side="left", padx=(0, 6))
            self.sp_lbl.pack(**self.sp_pad)
            self.sp_scale.pack(side="left", padx=(0, 6))
            self.so_lbl.pack(side="left", padx=(0, 6))
            self.so_scale.pack(side="left", padx=(0, 6))
            if hasattr(self, "sfl_lbl"):
                self.sfl_lbl.pack(side="left", padx=(0, 6))
                self.sfl_scale.pack(side="left", padx=(0, 6))
                self.scp_lbl.pack(side="left", padx=(16, 6))
                self.scp_scale.pack(side="left", padx=(0, 6))
                self.sst_lbl.pack(side="left", padx=(0, 6))
                self.sst_cb.pack(side="left", padx=(0, 6))
                sap_widget = self._snap_predict_widget
                sap_widget.pack(side="left", padx=(10, 0))
        else:
            self.sn_cb.pack_forget()
            self.sn_lbl.pack_forget()
            self.sn_scale.pack_forget()
            self.sk_lbl.pack_forget()
            self.sk_scale.pack_forget()
            self.sp_lbl.pack_forget()
            self.sp_scale.pack_forget()
            self.so_lbl.pack_forget()
            self.so_scale.pack_forget()
            if hasattr(self, "sfl_lbl"):
                self.sfl_lbl.pack_forget()
                self.sfl_scale.pack_forget()
                self.scp_lbl.pack_forget()
                self.scp_scale.pack_forget()
                self.sst_lbl.pack_forget()
                self.sst_cb.pack_forget()
                sap_widget = self._snap_predict_widget
                sap_widget.pack_forget()
    def _prof_refresh(self, *a):
        self.prof_cb.configure(values=cfg.list_profiles())
    def _prof_save(self):
        name = simpledialog.askstring("保存档案", "档案名称：",
                                      initialvalue=self.prof_var.get() or "",
                                      parent=self.root)
        if not name or not name.strip():
            return
        name = name.strip()
        try:
            self.engine.save_profile(name)
            self.prof_var.set(name)
            self._prof_refresh()
        except Exception as e:
            messagebox.showerror("保存档案", f"保存失败：{e}")
    def _prof_load(self):
        name = self.prof_var.get()
        if not name:
            self._log("[档案] 请先在下拉框选择档案")
            return
        if self.engine.apply_profile(name):
            self._sync_ui_from_cfg()
    def _prof_delete(self):
        name = self.prof_var.get()
        if not name:
            self._log("[档案] 请先在下拉框选择档案")
            return
        if messagebox.askyesno("删除档案", f"确定删除档案「{name}」？"):
            self.engine.delete_profile(name)
            self.prof_var.set("")
            self._prof_refresh()
    def _sync_ui_from_cfg(self):
        """档案载入后把全部控件同步为engine.cfg当前值"""
        c = self.engine.cfg
        try:
            self.conf_var.set(float(c.get("conf", 0.45)))
            if hasattr(self, "strategy_var"):
                self.strategy_var.set(str(c.get("strategy", "最近中心")))
            self.backend_var.set(str(c.get("backend", "logitech")))
            self.inv_var.set(bool(c.get("invert_y", False)))
            self.anti_var.set(bool(c.get("anti_capture", True)))
            self.win_var.set(str(c.get("win_filter", "") or ""))
            self.hotkey_var.set(str(c.get("hotkey_name", "鼠标侧键X2")))
            self.vk_entry.delete(0, "end")
            self.vk_entry.insert(0, str(int(c.get("vk", 6))))
            self.hotkey2_var.set(str(c.get("hotkey2_name", "未设置")))
            self.vk2_entry.delete(0, "end")
            self.vk2_entry.insert(0, str(int(c.get("vk2", 0))))
            self.panic_var.set(str(c.get("panic_name", "End")))
            self.aen_var.set(str(c.get("aim_enable_name", "F8")))
            self.aevk_entry.delete(0, "end")
            self.aevk_entry.insert(0, str(int(c.get("aim_enable_vk", 0x77))))
            self.trig_var.set(bool(c.get("trigger_enabled", False)))
            self.trig_hk_var.set(str(c.get("trigger_name", "未设置")))
            self._trigger_toggle()
            self.curve_var.set(bool(c.get("curve_enabled", True)))
            self._curve_toggle()
            self.snap_var.set(bool(c.get("snap_enabled", False)))
            self.snap_hk_var.set(str(c.get("snap_name", "未设置")))
            self._snap_toggle()
            if hasattr(self, "sst_var"):
                self.sst_var.set(str(c.get("snap_strategy", "最近中心")))
            if hasattr(self, "sap_var"):
                self.sap_var.set(bool(c.get("snap_aim_predict", True)))
            self.aim_pred_var.set(bool(c.get("aim_predict", True)))
            self.cap_scale_var.set(f"{float(c.get('capture_scale', 1.0)):.1f}x")
            self.dx_var.set(int(c.get("crosshair_dx", 0)))
            self.dy_var.set(int(c.get("crosshair_dy", 0)))
            size0 = int(c.get("capture_size", 640))
            self.capsize_var.set(str(size0))
            self.cap_text.set(f"屏幕中心 {size0}×{size0}")
            cur = c.get("monitor")
            if cur in self.mon_devs:
                self.mon_var.set(self.mon_names[self.mon_devs.index(cur)])
            else:
                self.mon_var.set(self.mon_names[0])
            for key, val in c.items():
                if key in self._param_vars:
                    try:
                        self._param_vars[key].set(float(val))
                    except Exception:
                        pass
        except Exception:
            pass
    def _reset_params(self):
        """一键重置：恢复通用检测参数（不动热键/显示器/类别等个人设置）"""
        if not messagebox.askyesno(
                "重置参数",
                "将检测调参重置为通用稳定值。\n\n"
                "不会改动：热键、显示器、防截屏、准星偏移、\n"
                "捕获区域、已选类别。\n\n继续？"):
            return
        for key, val in cfg.RESET_PARAMS.items():
            self.engine.update_cfg(key, val)
        # 同步UI控件显示（捕获区域不属于重置范围——它与模型训练尺度绑定）
        self.conf_var.set(float(cfg.RESET_PARAMS["conf"]))
        if hasattr(self, "strategy_var"):
            self.strategy_var.set(cfg.RESET_PARAMS["strategy"])
        for key, val in cfg.RESET_PARAMS.items():
            if key in self._param_vars and isinstance(val, (int, float)) \
                    and not isinstance(val, bool):
                self._param_vars[key].set(float(val))
        self._log("[参数] 已重置为通用稳定参数：conf=0.5 nms_iou=0.45 detect_fps=240 "
                  "策略=最近中心 FOV=0 判定=15 Y偏移=0 速度=1.0 死区=2（捕获区域保持不变）")
    def _toggle_run(self):
        if not self.engine.running:
            self.btn_start.configure(text="■ 停止推理", bg="#c0392b", activebackground="#d64535")
            self.engine.start()
        else:
            self.btn_start.configure(text="▶ 开始推理", bg="#0078d4", activebackground="#1084e8")
            self.engine.stop()
    def _toggle_preview(self):
        self.previewing = not self.previewing
        if self.previewing:
            self.btn_preview.configure(text="⛶ 关闭预览", bg="#b9770e", activebackground="#cb8a1a")
            if not self.engine.running:
                self._log("[预览] 提示：预览需在开始推理后才有画面")
            self.engine.toggle_preview(True)
        else:
            self.btn_preview.configure(text="⛶ 开启预览", bg="#2a2f3a", activebackground="#3a4150")
            self.engine.toggle_preview(False)
    def _sync_locks(self):
        """推理运行中锁定：选择模型/显示器/捕获方式——这三项涉及捕获与
        TRT会话生命周期，运行中改动有竞态风险，须停止推理后才能操作"""
        run = bool(getattr(self.engine, "running", False))
        for w in (self.btn_model, self.capm_cb, self.mon_cb):
            want = "disabled" if run else ("normal" if w is self.btn_model else "readonly")
            if str(w.cget("state")) != want:
                w.configure(state=want)
    def _status_color(self, name, warn):
        """状态栏单项着色：warn=True 标红，否则恢复绿色"""
        lbl = self.status_labels.get(name)
        if lbl is not None and lbl.winfo_exists():
            lbl.configure(fg="#e74c3c" if warn else self.green)
    def _poll_status(self):
        try:
            # 后台线程日志入队显示
            while True:
                try:
                    msg = self._logq.get_nowait()
                except queue.Empty:
                    break
                self._append_log(msg)
            # 紧急停止/引擎异常退出时同步按钮状态
            if not self.engine.running and self.btn_start.cget("text") == "■ 停止推理":
                self.btn_start.configure(text="▶ 开始推理", bg="#0078d4", activebackground="#1084e8")
                self._log("[引擎] 推理已停止")
            self._sync_locks()
            # 模型未就绪时置灰开始按钮（start改为立即返回，不再阻塞界面等待）
            if not self.engine.running:
                if not self.engine.detector_ready:
                    if str(self.btn_start.cget("state")) != "disabled":
                        self.btn_start.configure(state="disabled", text="模型加载中...")
                    # 加载期间每200ms动态刷新模型标签：旋转符+已等待秒数，
                    # TRT首次编译1-3分钟内界面持续"在动"，避免被误认为卡死
                    p = getattr(self.engine, "model_loading_path", None)
                    if p:
                        ts = self.engine.model_load_ts or time.perf_counter()
                        el = int(time.perf_counter() - ts)
                        spin = "/—\\|"[int(time.perf_counter() * 4) % 4]
                        self._set_model_label(
                            f"{spin} 加载中：{os.path.basename(p)}，已等待{el}秒"
                            f"（TensorRT首次编译需1-3分钟，请耐心等待）", self.dim)
                        self._show_pbar(True)
                    else:
                        self._show_pbar(False)
                elif str(self.btn_start.cget("state")) == "disabled":
                    self.btn_start.configure(state="normal", text="▶ 开始推理",
                                             bg="#0078d4", activebackground="#1084e8")
            if not self.class_built and self.engine.detector_ready:
                if self.engine.model_error:
                    self._set_model_label(f"模型加载失败：{self.engine.model_error}", "#e74c3c")
                else:
                    self._build_class_panel()
            s = self.engine.get_status()
            p = s["provider"]
            dev = ("GPU (TensorRT FP16)" if "Tensorrt" in p else
                   "GPU (CUDA)" if "CUDA" in p else "-" if p == "-" else p)
            self.status_vars["状态"].set(s["state"] + (" ✓已跟随" if s["locked"] else ""))
            self.status_vars["设备"].set(dev)
            self.status_vars["帧率"].set(
                f"{s['fps']:.0f} FPS" if s["fps"] > 0 else "-")
            self.status_vars["耗时"].set(f"{s['infer_ms']:.1f} ms" if s["infer_ms"] > 0 else "-")
            # 异常醒目：运行中实际帧率不足设定值一半，或 单帧耗时>10ms 标红
            run = self.engine.running
            set_fps = max(30.0, float(self.engine.cfg.get("detect_fps", 240)))
            self._status_color("帧率", run and 0 < s["fps"] < set_fps * 0.5)
            self._status_color("耗时", run and s["infer_ms"] > 10.0)
            self.status_vars["检测"].set(str(s["num_dets"]) if self.engine.running else "-")
            self.status_vars["捕获"].set(s["capture_mode"])
            if self.engine.running:
                self.status_vars["跟随"].set("开启" if s.get("aim_on") else "已关闭")
            else:
                self.status_vars["跟随"].set("-")
            self.status_vars["持续"].set(self._fmt_dur(s.get("lock_time", 0)) if self.engine.running else "-")
            self.status_vars["运行"].set(self._fmt_dur(s.get("uptime", 0)) if self.engine.running else "-")
        finally:
            self.root.after(200, self._poll_status)
    def on_close(self):
        self.engine.toggle_preview(False)
        self.engine.stop()
        self.engine.flush_settings()
        if self.engine.pipeline:
            self.engine.pipeline.close()
        self.engine._exit.set()
        self.root.destroy()
