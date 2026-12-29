
"""GPU 偵測與 CUDA 函式庫載入。"""
import os
import sys

def torch_cuda_info():
    """PyTorch（YOLO 用）看得到 GPU 嗎 → (可用, 說明)"""
    try:
        import torch
        if torch.cuda.is_available():
            return True, torch.cuda.get_device_name(0)
        return False, "PyTorch 看不到 CUDA（CPU 版 PyTorch 或沒有 NVIDIA GPU）"
    except Exception as e:  # noqa: BLE001
        return False, f"無法匯入 torch：{e}"


def preload_cuda_libs_for_whisper():
    """
    faster-whisper（CTranslate2）需要 CUDA 12 的 cuBLAS 與 cuDNN 9。
    用 pip 安裝的 nvidia-cublas-cu12 / nvidia-cudnn-cu12 放在 site-packages/nvidia/*/lib，
    系統預設找不到 → 這裡先用 ctypes 以 RTLD_GLOBAL 載入，CTranslate2 之後就能找到。
    回傳 (已載入的檔名清單, 找不到的項目清單)
    """
    if not sys.platform.startswith("linux"):
        return [], [] 
    import ctypes
    import glob
    import site
    roots = [p for p in sys.path if p and os.path.isdir(p)]
    try:
        roots += site.getsitepackages() + [site.getusersitepackages()]
    except Exception:  # noqa: BLE001
        pass
    wanted = [("cublas", ["libcublasLt.so.12", "libcublas.so.12"]),
              ("cudnn", ["libcudnn.so.9", "libcudnn_ops.so.9", "libcudnn_cnn.so.9"])]
    loaded, missing = [], []
    for pkg, libs in wanted:
        for lib in libs:
            hits = []
            for r in dict.fromkeys(roots):
                hits += glob.glob(os.path.join(r, "nvidia", pkg, "lib", lib))
            if not hits:
                missing.append(lib)
                continue
            try:
                ctypes.CDLL(hits[0], mode=ctypes.RTLD_GLOBAL)
                loaded.append(lib)
            except OSError as e:
                missing.append(f"{lib}（{e}）")
    return loaded, missing


def ct2_cuda_count():
    """faster-whisper 底層的 CTranslate2 看得到幾張 GPU"""
    try:
        import ctranslate2
        return int(ctranslate2.get_cuda_device_count())
    except Exception:  # noqa: BLE001
        return 0