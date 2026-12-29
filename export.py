"""Export a YOLOv5-Face *.pt model to ONNX (with optional onnxsim simplification and ORT verification).

Usage:
    python3 export.py --weights weights/yolov5n-face.pt --img_size 640 640 --batch_size 1 --simplify
"""

import argparse
import sys
import time

sys.path.append('./')

import onnx
import torch
import torch.nn as nn

import models
from models.experimental import attempt_load
from utils.activations import Hardswish, SiLU
from utils.general import check_img_size, set_logging


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='weights/yolov5n-face.pt', help='weights path')
    parser.add_argument('--img_size', nargs='+', type=int, default=[640, 640], help='image size [h, w]')
    parser.add_argument('--batch_size', type=int, default=1, help='batch size')
    parser.add_argument('--opset', type=int, default=12, help='ONNX opset version')
    parser.add_argument('--dynamic', action='store_true', default=False, help='enable dynamic batch axis')
    parser.add_argument('--simplify', action='store_true', default=False, help='simplify ONNX with onnxsim')
    parser.add_argument('--no_onnx_infer', action='store_true', default=False, help='skip ORT consistency check')
    opt = parser.parse_args()
    opt.img_size *= 2 if len(opt.img_size) == 1 else 1
    print(opt)
    set_logging()
    t = time.time()

    # Load PyTorch model
    model = attempt_load(opt.weights, map_location=torch.device('cpu'))
    nl = model.model[-1].nl
    if hasattr(model.model[-1], 'anchor_grid'):
        delattr(model.model[-1], 'anchor_grid')
    model.model[-1].anchor_grid = [torch.zeros(1)] * nl
    model.model[-1].export_cat = True
    model.eval()

    gs = int(max(model.stride))
    opt.img_size = [check_img_size(x, gs) for x in opt.img_size]
    img = torch.zeros(opt.batch_size, 3, *opt.img_size)

    for _, m in model.named_modules():
        m._non_persistent_buffers_set = set()
        if isinstance(m, models.common.Conv):
            if isinstance(m.act, nn.Hardswish):
                m.act = Hardswish()
            elif isinstance(m.act, nn.SiLU):
                m.act = SiLU()
        if isinstance(m, models.common.ShuffleV2Block):
            for i in range(len(m.branch1)):
                if isinstance(m.branch1[i], nn.SiLU):
                    m.branch1[i] = SiLU()
            for i in range(len(m.branch2)):
                if isinstance(m.branch2[i], nn.SiLU):
                    m.branch2[i] = SiLU()

    with torch.no_grad():
        y = model(img)  # dry run before fuse

    f = opt.weights.replace('.pt', '.onnx')
    model.fuse()
    print(f'\nStarting ONNX export with onnx {onnx.__version__} (opset {opt.opset})...')
    torch.onnx.export(
        model,
        img,
        f,
        verbose=False,
        opset_version=opt.opset,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}} if opt.dynamic else None,
    )

    onnx_model = onnx.load(f)
    onnx.checker.check_model(onnx_model)

    if opt.simplify:
        import onnxsim
        onnx_model, ok = onnxsim.simplify(onnx_model)
        assert ok, 'onnxsim simplification failed'
        onnx.save(onnx_model, f)
        print(f'Simplified ONNX saved to {f}')

    print(f'ONNX export success: {f} ({time.time() - t:.2f}s)')

    if not opt.no_onnx_infer:
        import numpy as np
        import onnxruntime as ort
        session = ort.InferenceSession(f, providers=['CPUExecutionProvider'])
        im = img.cpu().numpy().astype(np.float32)
        y_onnx = session.run([session.get_outputs()[0].name], {session.get_inputs()[0].name: im})[0]
        print('ONNX output shape:', y_onnx.shape)
        print('max(|torch_pred - onnx_pred|) =', np.abs(y.cpu().numpy() - y_onnx).max())
