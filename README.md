# 钢管缺陷检测（YOLOv26s）

基于 YOLOv26s 的钢管/焊缝缺陷目标检测项目，包含原始标注数据、YOLO 格式划分数据集、训练脚本与两次完整训练的产出（含权重与指标曲线）。

## 类别

| ID | 名称 |
|----|------|
| 0  | 缺陷 |
| 1  | 未融合 |

## 目录结构

```
.
├── data1/
│   └── dataset/
│       ├── *.json / *.png        # 原始标注数据，330 组（json 与 png 同名配对）
│       └── YOLODataset/          # 已划分好的 YOLO 数据集
│           ├── dataset.yaml
│           ├── images/train      # 267 张
│           ├── images/val        # 63 张
│           └── labels/{train,val}
└── yolo26/
    ├── yolo26s.pt                # 预训练基础权重
    ├── tains.py                  # 基础训练脚本（SGD, 640, box=9.0）
    ├── tains_improved.py         # 改进训练脚本（AdamW, 768, AMP, label_smoothing 等）
    ├── detect.py                 # 推理脚本（图片/视频/摄像头）
    └── runs/detect/steel-tube-defect/
        ├── yolov26s_final_ultimate/   # 基础版训练结果
        └── yolov26s_improved_v2-2/    # 改进版训练结果
            ├── weights/{best,last}.pt
            ├── results.csv / results.png
            ├── BoxPR_curve.png / BoxF1_curve.png / BoxP_curve.png / BoxR_curve.png
            ├── confusion_matrix.png / confusion_matrix_normalized.png
            └── (val/train batch 可视化)
```

数据集规模：330 张图、2 类，train/val 划分 267/63。

## 训练

```bash
pip install ultralytics
cd yolo26
python tains.py            # 基础版
python tains_improved.py   # 改进版：AdamW + AMP + imgsz 768
```

## 推理

```bash
cd yolo26
python detect.py --source 图片或文件夹或视频路径
python detect.py --source 0        # 摄像头
```

默认使用 `best.pt`，也可通过 `--model` 指定其他权重：

```bash
python detect.py --model runs/detect/steel-tube-defect/yolov26s_improved_v2-2/weights/best.pt --source demo.jpg
```

## 注意

- `data1/dataset/YOLODataset/dataset.yaml` 中的 `path` 与两个训练脚本里的 `data=` 均为作者本机绝对路径（`E:\Deep Learning\...`），克隆后请改为本仓库内的相对路径，例如 `data1/dataset/YOLODataset/dataset.yaml`。
- 仓库已包含训练好的 `best.pt` / `last.pt`，可直接跳过训练做推理。
