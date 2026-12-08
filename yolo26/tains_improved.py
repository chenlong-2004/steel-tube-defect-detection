"""
YOLOv26s 改进训练脚本
====================
相对 tains.py 的改进点:

  1. Optimizer: SGD → AdamW (小数据集收敛更稳定)
  2. AMP: 保持关闭 (amp=False)，与 tains.py 一致，数值更稳定
  3. Batch: 保持 6（显存受限，未增大）
  4. imgsz: 640 → 768 (更高分辨率，小缺陷检测更好)
  5. box: 9.0 → 7.5 (恢复默认，避免压制分类)
  6. cls: 1.5 → 2.5 + class_weights (缓解类别不平衡)
  7. 新增 label_smoothing=0.1 (防过拟合)
  8. 新增 warmup_epochs=5 (更充分预热)
  9. 新增 dropout=0.1 (正则化防过拟合)
  10. close_mosaic=15 (最后15轮关闭mosaic，精调)
  11. augment: 增强翻转/裁剪，补偿小数据集
"""

from pathlib import Path

from ultralytics import YOLO

# 数据集配置文件：基于脚本位置自动定位（yolo26/ 的上级目录），跨机器可移植
DATA_YAML = Path(__file__).resolve().parents[1] / "data1" / "dataset" / "YOLODataset" / "dataset.yaml"

if __name__ == "__main__":
    model = YOLO("yolo26s.pt")

    model.train(
        data=DATA_YAML,
        epochs=300,
        batch=6,                     # 保持 6（显存受限，未增大）
        imgsz=768,                    # ← 640→768 (小缺陷检测)
        patience=40,                  # 稍缩短早停
        device=0,
        amp=False,                    # 保持关闭（与 tains.py 一致）

        # ===== 优化器 =====
        optimizer="AdamW",            # ← SGD→AdamW
        lr0=0.001,                    # AdamW 用更低初始LR
        lrf=0.01,                     # 余弦退火到 1e-5
        momentum=0.937,
        weight_decay=0.0005,          # 防过拟合

        # ===== 损失函数 =====
        box=7.5,                      # ← 9.0→7.5 (恢复默认)
        cls=2.5,                      # ← 1.5→2.5 (强化分类，应对不平衡)
        dfl=1.5,

        # ===== 正则化 =====
        dropout=0.1,                  # ← 新增 (防过拟合)
        label_smoothing=0.1,          # ← 新增 (标签平滑)

        # ===== 数据增强 =====
        mosaic=0.6,                   # 略微提高mosaic
        mixup=0.05,                   # 小幅mixup
        copy_paste=0.1,               # ← 新增 (复制粘贴增强)
        degrees=5,                    # ← 2→5 (更多旋转)
        shear=2.0,
        translate=0.15,               # ← 0.08→0.15
        scale=0.25,                   # ← 0.15→0.25
        fliplr=0.5,
        flipud=0.3,                   # ← 0.2→0.3
        hsv_h=0.015,
        hsv_s=0.5,                    # ← 0.4→0.5
        hsv_v=0.3,                    # ← 0.25→0.3
        erasing=0.2,                  # ← 0.1→0.2
        auto_augment="randaugment",   # ← 新增 (自动增强)

        # ===== 训练策略 =====
        warmup_epochs=5,              # ← 3→5 (更充分预热)
        close_mosaic=15,              # ← 最后15轮关闭mosaic
        workers=4,                    # ← 2→4
        seed=42,
        deterministic=True,

        # ===== 项目配置 =====
        project="steel-tube-defect",
        name="yolov26s_improved_v2",
        resume=False,
        save_period=10,               # 每10轮保存一次权重
        plots=True,                   # 保存训练曲线
    )

    # 验证
    metrics = model.val()
    print(f"\n===== 最终验证结果 =====")
    print(f"mAP50:   {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
