"""Measure model Params/FLOPs (PyTorch) and ONNX Runtime CPU latency for ablation tables.

Usage:
    # Check a YAML architecture before training (verify shape + FLOPs budget)
    python3 scripts/benchmark.py --cfg models/yolov5n.yaml --img-size 640

    # Benchmark an exported ONNX model on CPU
    python3 scripts/benchmark.py --onnx weights/yolov5n-face.onnx --img-size 640 --runs 50
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def bench_pytorch(cfg_path, img_size):
    import torch
    from thop import profile
    from models.yolo import Model

    model = Model(cfg_path, ch=3, nc=1).eval()
    x = torch.randn(1, 3, img_size, img_size)
    with torch.no_grad():
        macs, params = profile(model, inputs=(x,), verbose=False)
        out = model(x)
    flops_g = macs * 2 / 1e9  # 1 MAC = 2 FLOPs
    params_m = params / 1e6
    print(f"[PyTorch] cfg={cfg_path} | img={img_size} | Params={params_m:.3f}M | MACs={macs/1e9:.3f}G | FLOPs={flops_g:.3f}G")
    if isinstance(out, tuple):
        print(f"          pred shape={tuple(out[0].shape)}")


def bench_onnx(onnx_path, img_size, warmup, runs, threads):
    import numpy as np
    import onnxruntime as ort

    opts = ort.SessionOptions()
    if threads > 0:
        opts.intra_op_num_threads = threads
    session = ort.InferenceSession(onnx_path, sess_options=opts, providers=['CPUExecutionProvider'])
    inp_name = session.get_inputs()[0].name
    x = np.random.randn(1, 3, img_size, img_size).astype(np.float32)

    for _ in range(warmup):
        session.run(None, {inp_name: x})

    t0 = time.perf_counter()
    for _ in range(runs):
        out = session.run(None, {inp_name: x})
    dt_ms = (time.perf_counter() - t0) * 1000.0 / runs
    print(f"[ONNX-CPU] model={onnx_path} | img={img_size} | threads={threads or 'auto'} | latency={dt_ms:.2f} ms | out={out[0].shape}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, default='', help='model yaml to profile Params/FLOPs')
    parser.add_argument('--onnx', type=str, default='', help='onnx file to benchmark latency')
    parser.add_argument('--img-size', type=int, default=640)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--runs', type=int, default=50)
    parser.add_argument('--threads', type=int, default=4, help='ORT CPU intra-op threads (0=auto)')
    args = parser.parse_args()

    if not args.cfg and not args.onnx:
        parser.error('Provide at least --cfg or --onnx')
    if args.cfg:
        bench_pytorch(args.cfg, args.img_size)
    if args.onnx:
        bench_onnx(args.onnx, args.img_size, args.warmup, args.runs, args.threads)
