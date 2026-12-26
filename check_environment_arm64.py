# -*- coding: utf-8 -*-
"""ARM64 inference environment checker.

This is the ARM64 counterpart of check_environment.py. It validates the
inference stack without downloading example slides or model checkpoints and
without importing training-only modules.
"""
import subprocess
import sys
import time
from pathlib import Path


def log_message(message, level="INFO"):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [{level}] {message}")


def check_module(module_name):
    try:
        __import__(module_name)
    except Exception as exc:
        log_message(f"Error importing {module_name}: {exc}", "ERROR")
        return False
    log_message(f"{module_name} is installed.")
    return True


def run_ray_test():
    repo_root = Path(__file__).resolve().parent
    script = repo_root / "cellvit" / "inference" / "ray_test.py"
    log_message("Executing 'cellvit/inference/ray_test.py'...")
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(repo_root),
        check=False,
        capture_output=True,
        text=True,
    )
    if result.stdout:
        log_message(f"Script output:\n{result.stdout}")
    if result.returncode != 0 or (result.stdout and result.stdout.strip().endswith("0")):
        log_message(f"Ray worker test failed:\n{result.stderr}", "ERROR")
        raise RuntimeError("Ray worker import test failed.")
    log_message("Ray worker import test succeeded.", "SUCCESS")


def main():
    log_message("Checking ARM64 inference libraries...")
    required_modules = [
        "torch",
        "torchvision",
        "cupy",
        "cucim",
        "ray",
        "cv2",
        "openslide",
        "shapely",
        "rasterio",
        "pathopatch",
        "pandas",
        "numpy",
        "scipy",
        "skimage",
        "numba",
        "timm",
        "einops",
        "ujson",
        "snappy",
        "yaml",
        "PIL",
        "pydantic",
    ]
    missing = [name for name in required_modules if not check_module(name)]
    if missing:
        raise ImportError(f"Missing modules: {', '.join(missing)}")

    local_modules = [
        "cellvit.inference.cli",
        "cellvit.inference.inference_memory",
        "cellvit.inference.inference_disk",
        "cellvit.inference.postprocessing_cupy",
        "cellvit.inference.overlap_cell_cleaner",
        "cellvit.models.cell_segmentation.cellvit_sam",
        "pathopatch.patch_extraction.dataset",
    ]
    missing_local = [name for name in local_modules if not check_module(name)]
    if missing_local:
        raise ImportError(f"Missing local modules: {', '.join(missing_local)}")

    import numpy as np
    import shapely
    from shapely import strtree
    from shapely.geometry import Polygon

    log_message(f"NumPy {np.__version__}")
    log_message(f"Shapely {shapely.__version__}")
    if np.__version__.startswith("2"):
        raise RuntimeError("NumPy 2.x is incompatible with Shapely 1.8 and the overlap cleaner.")
    if not shapely.__version__.startswith("1.8"):
        raise RuntimeError("This ARM64 inference stack expects Shapely 1.8.x.")

    poly = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    poly.uid = 7
    hits = strtree.STRtree([poly]).query(poly)
    if not hits or getattr(hits[0], "uid", None) != 7:
        raise RuntimeError("Shapely STRtree.query did not return geometry objects with uid.")
    log_message("Shapely 1.8 STRtree overlap-cleaner API is available.", "SUCCESS")

    import torch

    log_message("Checking GPU availability...")
    if not torch.cuda.is_available():
        raise SystemError("No CUDA-capable GPU detected.")
    device_name = torch.cuda.get_device_name(0)
    capability = torch.cuda.get_device_capability(0)
    log_message("CUDA-capable GPU detected.", "SUCCESS")
    log_message(f"PyTorch {torch.__version__} CUDA {torch.version.cuda}")
    log_message(f"CUDNN Version: {torch.backends.cudnn.version()}")
    log_message(f"Number of CUDA Devices: {torch.cuda.device_count()}")
    log_message(f"CUDA Device Name: {device_name}")
    log_message(f"CUDA Device Capability: {capability[0]}.{capability[1]}")
    log_message(
        f"CUDA Device Total Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB"
    )

    x = torch.randn(1024, 1024, device="cuda")
    y = x @ x
    torch.cuda.synchronize()
    if not torch.isfinite(y).all():
        raise RuntimeError("PyTorch GPU matmul produced non-finite values.")
    with torch.autocast("cuda", dtype=torch.float16):
        z = x @ x
    torch.cuda.synchronize()
    if z.dtype != torch.float16 or not torch.isfinite(z).all():
        raise RuntimeError("PyTorch FP16 autocast GPU matmul failed.")
    conv = torch.nn.Conv2d(3, 8, kernel_size=3, padding=1).cuda()
    out = conv(torch.randn(2, 3, 64, 64, device="cuda"))
    torch.cuda.synchronize()
    if out.shape != (2, 8, 64, 64) or not torch.isfinite(out).all():
        raise RuntimeError("PyTorch GPU convolution failed.")
    log_message("PyTorch GPU matmul, FP16 autocast, and convolution succeeded.", "SUCCESS")

    import cupy as cp

    log_message("Checking CuPy availability...")
    a = cp.array([1, 2, 3])
    b = cp.array([4, 5, 6])
    c = a + b
    if not cp.allclose(c, [5, 7, 9]):
        raise RuntimeError("CuPy operation validation failed.")
    device_count = cp.cuda.runtime.getDeviceCount()
    if device_count == 0:
        raise SystemError("No CUDA-capable GPU detected by CuPy.")
    log_message(f"CuPy {cp.__version__} detected {device_count} CUDA device(s).", "SUCCESS")
    for device_id in range(device_count):
        cp.cuda.Device(device_id).use()
        props = cp.cuda.runtime.getDeviceProperties(device_id)
        name = props["name"]
        if isinstance(name, bytes):
            name = name.decode()
        log_message(f"Device ID: {device_id}")
        log_message(f"  Name: {name}")
        log_message(f"  Total Global Memory: {props['totalGlobalMem']} bytes")
        log_message(f"  Multiprocessor Count: {props['multiProcessorCount']}")
        log_message(f"  Compute Capability: {props['major']}.{props['minor']}")
    log_message("CuPy is able to access the GPU and perform operations.", "SUCCESS")

    from cucim import CuImage
    from cucim.skimage.filters import gaussian

    log_message(f"CuCIM imported CuImage: {CuImage}")
    gpu_image = cp.random.random((64, 64)).astype(cp.float32)
    filtered = gaussian(gpu_image, sigma=1.0)
    cp.cuda.Stream.null.synchronize()
    if filtered.shape != gpu_image.shape:
        raise RuntimeError("CuCIM GPU filter returned an unexpected shape.")
    log_message("CuCIM GPU filter completed without example slides.", "SUCCESS")

    run_ray_test()

    log_message("")
    log_message(f"{60 * '*'}")
    log_message("Everything checked", "SUCCESS")
    log_message(f"{60 * '*'}")


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    main()
