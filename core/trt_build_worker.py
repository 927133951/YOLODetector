# -*- coding: utf-8 -*-
"""TRT引擎缓存预热子进程（由 main.py 顶部拦截 --trt-build-worker 参数启动）：
python main.py --trt-build-worker --model <onnx路径> --device <GPU序号>

为什么需要子进程：实测主进程创建ORT推理会话期间持有GIL——命中引擎缓存也要
冻结Tk主线程约3秒，新模型首次现场编译TRT引擎需1-3分钟=界面整死几分钟，
日志/进度/动态标签全部无法刷新（用户误以为软件卡死）。编译放在本子进程：
独立GIL+进程隔离，主进程界面全程流畅、日志实时滚动；编译结果写入引擎缓存
目录后，主进程创建会话直接命中缓存（仅数秒定格）。
stdout逐行输出进度（PYTHONIOENCODING=utf-8），主进程转发到GUI日志面板。
退出码：0=缓存就绪 1=未成功（主进程按原路径加载，Detector自愈链兜底）"""
import sys
import time


def run_worker(argv):
    args = {}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a in ("--model", "--device") and i + 1 < len(argv):
            args[a[2:]] = argv[i + 1]
            i += 2
        else:
            i += 1
    model = args.get("model", "")
    device = str(int(args.get("device") or 0))
    t0 = time.perf_counter()
    print("[预热] TRT引擎编译子进程已启动", flush=True)
    try:
        import onnxruntime as ort
        from core.detector import preload_cuda_dlls, _ascii_safe_path, _safe_cache_dir
        print("[预热] 预加载CUDA/TensorRT运行库DLL...", flush=True)
        preload_cuda_dlls()
        avail = ort.get_available_providers()
        if "TensorrtExecutionProvider" not in avail:
            print("[预热] 本环境无TensorRT provider——无需预热，主进程将按原路径加载", flush=True)
            return 1
        model = _ascii_safe_path(model)   # 与主进程同一ASCII副本路径，保证缓存命中
        cache_dir = _safe_cache_dir()
        trt_opts = {"trt_fp16_enable": "True",
                    "trt_engine_cache_enable": "True",
                    "trt_engine_cache_path": cache_dir,
                    "trt_timing_cache_enable": "True",
                    "trt_timing_cache_path": cache_dir,
                    "trt_builder_optimization_level": "5",   # 与主进程Detector一致
                    "device_id": device}
        # 严禁加trt_cuda_graph_enable：与本软件零拷贝管线不兼容（blob地址
        # 变化后图重放读失效地址→0xC0000005原生崩溃，实测实锤）
        print("[预热] 开始编译TensorRT FP16引擎（首次1-3分钟，无细粒度进度属正常）...", flush=True)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        sess = ort.InferenceSession(model, so,
                                    providers=[("TensorrtExecutionProvider", trt_opts),
                                               ("CUDAExecutionProvider",
                                                {"do_copy_in_default_stream": "1",
                                                 "device_id": device}),
                                               "CPUExecutionProvider"])
        el = int(time.perf_counter() - t0)
        if sess.get_providers()[0] == "TensorrtExecutionProvider":
            print(f"[预热] TRT引擎编译完成，缓存已写入（用时{el}秒）", flush=True)
            return 0
        print(f"[预热] TRT未生效（实际{sess.get_providers()[0]}）——主进程将按原路径回退CUDA", flush=True)
        return 1
    except SystemExit:
        raise
    except Exception as e:
        el = int(time.perf_counter() - t0)
        print(f"[预热] 预热失败（{el}秒）：{e}——主进程将按原路径加载（自愈链兜底）", flush=True)
        return 1
