from pathlib import Path

from ultralytics import YOLO
import torch

# 数据集配置文件：基于脚本位置自动定位（yolo26/ 的上级目录），跨机器可移植
DATA_YAML = Path(__file__).resolve().parents[1] / "data1" / "dataset" / "YOLODataset" / "dataset.yaml"

# 加载模型
model = YOLO("yolo26s.pt")

# 开始训练（最终微调版）
if __name__ == "__main__":
    model.train(
        data=DATA_YAML,
        epochs=300,
        batch=6,
        imgsz=640,
        patience=60,      # 再延长早停
        device=0,
        amp=False,
        
        # 优化器 & 学习率
        optimizer="SGD",
        lr0=0.002,        # 进一步降低学习率，精细调整
        lrf=0.05,
        momentum=0.937,
        
        # 损失函数权重（重点提升定位精度）
        box=9.0,          # 增加box损失权重，提升定位精度
        cls=1.5,
        dfl=1.5,
        
        # 数据增强（针对小缺陷优化）
        mosaic=0.4,       # 略微降低mosaic，避免破坏小缺陷
        mixup=0.03,
        degrees=2,
        shear=1.5,
        translate=0.08,
        scale=0.15,
        fliplr=0.5,
        flipud=0.2,
        hsv_h=0.01,
        hsv_s=0.4,
        hsv_v=0.25,
        erasing=0.1,      # 进一步降低随机擦除
        
        # 其他
        workers=2,
        seed=42,
        deterministic=True,
        project="steel-tube-defect",
        name="yolov26s_final_ultimate",
        resume=False,
    )