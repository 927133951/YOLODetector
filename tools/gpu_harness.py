# -*- coding: utf-8 -*-
"""GPUPipeline内核真机验证工具：合成BGRA帧 -> stage() -> D2H读回blob -> CPU参考对照

覆盖三条内核路径：
  1:1复制(uint4向量化)  python tools/gpu_harness.py 640
  标量回退(奇数尺寸)    python tools/gpu_harness.py 641
  双线性重采样(FOV)     python tools/gpu_harness.py 1280 640
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main(region=640, blob_n=None):
    import numpy as np
    import cv2
    from core.gpu_pipeline import GPUPipeline
    from cuda.bindings import runtime as rt

    p = GPUPipeline()
    p.prewarm(None)
    if blob_n:
        p.blob_n = blob_n
    p.attach(region, region)
    n = p._blob_n
    rng = np.random.default_rng(0)
    bgra = rng.integers(0, 256, (region, region, 4), dtype=np.uint8)
    bgra[:, :, 3] = 255
    p.update_frame(bgra)
    ptr = p.stage()
    out = np.empty(3 * n * n, np.float32)
    rc = rt.cudaMemcpy(out.ctypes.data, int(ptr), out.nbytes,
                       rt.cudaMemcpyKind.cudaMemcpyDeviceToHost)
    rc = rc[0] if isinstance(rc, tuple) else rc
    assert rc == 0, f"D2H失败 cudaError {rc}"
    blob = out.reshape(3, n, n)
    if n == region:
        ref = np.stack([bgra[:, :, 2], bgra[:, :, 1], bgra[:, :, 0]], 0).astype(np.float32) / 255.0
        tag = f"1:1 copy {region}x{region}"
        limit = 1e-4
    else:
        rgb = bgra[:, :, :3][:, :, ::-1]
        ref = cv2.resize(rgb, (n, n), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        ref = ref.transpose(2, 0, 1)
        tag = f"bilinear {region}->{n}"
        limit = 2.0 / 255.0 + 1e-5   # cv2输出量化到uint8，允许±1量化级
    err = np.abs(blob - ref).max()
    assert err <= limit, f"{tag} 内核偏差 {err:.6f} > {limit}"
    print(f"PASS {tag}: max_err={err:.6f}")


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:]]
    main(*a) if a else main(640)
