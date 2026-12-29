# YOLOv5-Face（平台 A：人脸检测与卷积块消融实验仓库）

基于 `deepcam-cn/yolov5-face` 精简重构，专注于 **端侧人脸检测 + 5 点关键点回归** 及 **A1–A7 卷积块消融实验**。

---

## 目录结构

```text
/Volumes/HaifengSSD/conv/
├── datasets/widerface/
│   ├── raw/                  # WIDER_train.zip, WIDER_val.zip（原始压缩包）
│   ├── original/             # 解压后的 train/ val/ + 5点 label.txt
│   └── yolo/                 # train2yolo.py / val2yolo.py 生成的训练集与验证集
└── yolov5-face/              # 本代码仓库
    ├── data/                 # widerface.yaml, hyp.*.yaml, train2yolo.py, val2yolo.py, images/test.jpg
    ├── models/               # common.py, yolo.py, experimental.py, yolov5n-0.5/n/s.yaml, ablations/
    ├── scripts/              # prepare_data.sh, benchmark.py, run_a1.sh
    ├── utils/                # face_datasets.py, datasets.py, loss.py, general.py, metrics.py ...
    ├── widerface_evaluate/   # WIDER FACE 官方 Easy/Medium/Hard 评测脚本与 .mat 标注
    ├── weights/              # 存放下载的预训练权重（已 gitignore）
    ├── train.py              # 训练入口
    ├── test_widerface.py     # 验证集推理生成评测 txt
    ├── detect_face.py        # 单图/视频推理可视化
    └── export.py             # 导出 ONNX（含 onnxsim 与 ORT 精度核对）
```

---

## 1. 环境安装

```bash
pip install -r requirements.txt
# 可选：编译 Cython 版 IoU 加速评测（不编译也会自动回退到纯 NumPy 版）
cd widerface_evaluate && python3 setup.py build_ext --inplace && cd ..
```

---

## 2. 数据准备（WIDER FACE + 5 点关键点标注）

原始压缩包已在 `../datasets/widerface/raw/`。
请从原作者链接下载带 5 点关键点的 `label.txt`（[Google Drive](https://drive.google.com/file/d/1tU_IjyOwGQfGNUvZGwWWM4SwxKp2PUQ8/view?usp=sharing)），将 `train/label.txt` 和 `val/label.txt` 放到 `../datasets/widerface/original/` 对应目录后运行：

```bash
bash scripts/prepare_data.sh
```

---

## 3. 官方预训练权重（用于快速跑通闭环）

| 模型 | Backbone | Easy | Medium | Hard | FLOPs(G) | Params(M) | 下载链接 |
|---|---|---|---|---|---|---|---|
| `yolov5n-0.5` | ShuffleNetV2 | 90.76 | 88.12 | 73.82 | 0.571 | 0.447 | [百度网盘(s5ow)](https://pan.baidu.com/s/1UgiKwzFq5NXI2y-Zui1kiA) / [GDrive](https://drive.google.com/file/d/1XJ8w55Y9Po7Y5WP4X1Kg1a77ok2tL_KY/view?usp=sharing) |
| `yolov5n` | ShuffleNetV2 | 93.61 | 91.52 | 80.53 | 2.111 | 1.726 | [百度网盘(lw9j)](https://pan.baidu.com/s/1xsYns6cyB84aPDgXB7sNDQ) / [GDrive](https://drive.google.com/file/d/18oenL6tjFkdR1f5IgpYeQfDFqU4w3jEr/view?usp=sharing) |
| `yolov5s` | CSPNet (C3) | 94.33 | 92.61 | 83.15 | 5.751 | 7.075 | [百度网盘(eq0q)](https://pan.baidu.com/s/1fyzLxZYx7Ja1_PCIWRhxbw) / [GDrive](https://drive.google.com/file/d/1zxaHeLDyID9YU4-hqK7KNepXIwbTkRIO/view?usp=sharing) |

下载后放入 `weights/` 即可做单图推理和导出测试：

```bash
python3 detect_face.py --weights weights/yolov5n-face.pt --source data/images/test.jpg --save-img
python3 export.py --weights weights/yolov5n-face.pt --img_size 640 640 --batch_size 1 --simplify
python3 scripts/benchmark.py --cfg models/yolov5n.yaml --onnx weights/yolov5n-face.onnx --img-size 640
```

---

## 4. 云 RTX 3090 训练与评测（实验 A1）

```bash
# 在 tmux 中串行跑完 yolov5n + yolov5s 的训练、WIDER FACE 评测、导出与测速
bash scripts/run_a1.sh
```

---

## 5. 后续消融实验（A2–A7）改法

1. 在 `models/common.py` 新增模块（`C2f`、`ELAN`、`RepVGGBlock`、`CA`、`SPPF` 等）
2. 在 `models/yolo.py` 的 `parse_model()` 注册模块名
3. 在 `models/ablations/` 下新建 `.yaml`，先用 `python3 scripts/benchmark.py --cfg models/ablations/xxx.yaml` 校验前向和 FLOPs
4. 参照 `scripts/run_a1.sh` 加入训练队列并记录到统一实验表
