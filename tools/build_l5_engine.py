# -*- coding: utf-8 -*-
"""L5优化引擎一键编译工具：
  前提：关闭游戏/MuMu模拟器等GPU大户（GPU高负载下编译TRT引擎会原生崩溃，
  实测0xC0000005——编译器与游戏渲染争用GPU资源）
  用法：双击 build_l5_engine.bat，或 python tools/build_l5_engine.py
  完成：L5引擎自动写入软件缓存，下次启动软件即生效（run段更快）
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def log(m):
    print(m, flush=True)


def main():
    import time
    import shutil
    import onnxruntime as ort
    import numpy as np
    from core.detector import preload_cuda_dlls, _ascii_safe_path, _safe_cache_dir
    from core.config import MODEL_PATH

    preload_cuda_dlls()
    # 优先编译用户当前使用的模型
    model_user = None
    try:
        from core.config import load_settings
        model_user = load_settings().get("model_path")
    except Exception:
        pass
    target = model_user if (model_user and os.path.isfile(model_user)) else MODEL_PATH
    if not os.path.isfile(target):
        log(f"[错误] 模型文件不存在: {target}")
        return 1
    model = _ascii_safe_path(target)
    dst_cache = _safe_cache_dir()
    src_cache = os.path.join(os.path.dirname(dst_cache), "l5_build")
    os.makedirs(src_cache, exist_ok=True)

    log(f"[L5] 编译目标: {os.path.basename(target)}")
    log("[L5] builder_optimization_level=5，预计10-30分钟（期间请勿启动游戏/大负载程序）")
    log("[L5] 完成后引擎自动写入软件缓存，下次启动软件生效")
    t0 = time.perf_counter()

    import onnxruntime as ort
    trt_opts = {"trt_fp16_enable": "True",
                "trt_engine_cache_enable": "True",
                "trt_engine_cache_path": src_cache,
                "trt_timing_cache_enable": "True",
                "trt_timing_cache_path": src_cache,
                "trt_builder_optimization_level": "5",
                "device_id": "0"}
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(model, so,
                                providers=[("TensorrtExecutionProvider", trt_opts),
                                           "CUDAExecutionProvider"])
    if sess.get_providers()[0] != "TensorrtExecutionProvider":
        log(f"[错误] TRT未生效（实际{sess.get_providers()[0]}）")
        return 1
    log(f"[L5] 编译完成（用时{int(time.perf_counter() - t0)}秒）")

    inp = sess.get_inputs()[0].name
    dummy = np.zeros((1, 3, 640, 640), np.float32)
    if "640" not in model.lower():
        try:
            sz = int(sess.get_inputs()[0].shape[-1])
            dummy = np.zeros((1, 3, sz, sz), np.float32)
        except Exception:
            pass
    for _ in range(15):
        sess.run(None, {inp: dummy})
    ts = []
    for _ in range(120):
        t1 = time.perf_counter()
        sess.run(None, {inp: dummy})
        ts.append((time.perf_counter() - t1) * 1000)
    ts.sort()
    log(f"[L5] 推理基准: 中位={ts[len(ts)//2]:.2f}ms 平均={sum(ts)/len(ts):.2f}ms")

    engines = [f for f in os.listdir(src_cache) if f.endswith(".engine")]
    if not engines:
        log("[错误] 未生成engine文件")
        return 1
    for f in engines:
        shutil.copyfile(os.path.join(src_cache, f), os.path.join(dst_cache, f))
        log(f"[L5] 已写入软件缓存: {f[:64]}...")
    log("=== 完成！重启软件即使用L5优化引擎 ===")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("[中断] 已取消")
        sys.exit(130)
