"""
YOLOv26 焊接缺陷检测脚本
=========================
使用训练好的 YOLOv26s 模型对图像/视频/摄像头进行实时检测

用法:
    python detect.py                          # 使用默认配置检测图片
    python detect.py --source 图片路径          # 检测单张图片
    python detect.py --source 视频路径          # 检测视频
    python detect.py --source 文件夹路径         # 批量检测文件夹内所有图片
    python detect.py --source 0                # 使用摄像头实时检测
    python detect.py --webcam                   # 快捷启动摄像头检测

支持的模型（按质量排序）:
    - best.pt           (20MB, 最佳综合模型) ✅ 默认x
    - yolo26s.pt        (20MB, 原始预训练权重)
    - runs/.../weights/best.pt  (其他实验的checkpoint)
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

# ======================== 默认配置 ========================
# 项目根目录（自动获取）
PROJECT_DIR = Path(__file__).resolve().parent

# 模型路径（按优先级从高到低）
MODEL_CANDIDATES = [
    PROJECT_DIR / "runs/detect/steel-tube-defect/"
                 "yolov26s_improved_v2-2/weights/best.pt",  # 🏆 mAP50≈60.2%, data1训练
    PROJECT_DIR / "best.pt",                          # 其他实验权重
    PROJECT_DIR / "yolo26s.pt",                       # 原始预训练权重
]

# 类别名称（与 data1 的 dataset.yaml 一致）
CLASS_NAMES = ['缺陷', '未融合']

# 每个类别的可视化颜色 (BGR格式)
CLASS_COLORS = {
    '缺陷':   (0, 0, 255),     # 红色
    '未融合':  (0, 165, 255),   # 橙色
}

# 置信度阈值
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45

# 检测结果输出目录
OUTPUT_DIR = PROJECT_DIR / "runs/detect"
# ==========================================================


def find_best_model():
    """自动寻找可用的最佳模型"""
    for model_path in MODEL_CANDIDATES:
        resolved = model_path.resolve()
        if resolved.exists():
            print(f"✅ 使用模型: {resolved}")
            return str(resolved)
    # 回退：在 runs 目录中搜索
    runs_dir = PROJECT_DIR / "runs/detect"
    if runs_dir.exists():
        bests = list(runs_dir.rglob("weights/best.pt"))
        if bests:
            # 按修改时间排序，取最新的
            bests.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            print(f"✅ 使用模型（搜索模式）: {bests[0]}")
            return str(bests[0])
    print("❌ 未找到任何模型文件！请先训练模型。")
    sys.exit(1)


def get_chinese_font(size=20):
    """获取支持中文的字体（跨平台候选，逐个探测存在性，均无则回退默认字体）"""
    font_paths = [
        # Windows 系统字体（系统标准位置，仅作候选探测）
        "C:/Windows/Fonts/msyh.ttc",      # 微软雅黑
        "C:/Windows/Fonts/simhei.ttf",    # 黑体
        "C:/Windows/Fonts/simsun.ttc",    # 宋体
        # Linux / macOS 常见中文字体
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
    ]
    for path in font_paths:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def put_chinese_text(img, text, pos, color, font_size=16):
    """在 OpenCV 图像上绘制中文文字（通过 PIL 中转）"""
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)
    font = get_chinese_font(font_size)
    draw.text(pos, text, font=font, fill=(color[2], color[1], color[0]))
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def get_text_size(text, font_size=16):
    """获取中文文字的实际像素尺寸"""
    font = get_chinese_font(font_size)
    dummy = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    bbox = dummy.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def draw_detection_info(img, boxes, names, fps=None):
    """
    在图像上绘制检测结果

    参数:
        img: 输入图像 (numpy array)
        boxes: 检测框结果
        names: 类别名称列表
        fps: 帧率（可选）
    返回:
        标注后的图像
    """
    overlay = img.copy()

    for box in boxes:
        # 获取检测信息
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls_id = int(box.cls[0])
        cls_name = names[cls_id] if cls_id < len(names) else f"class_{cls_id}"
        color = CLASS_COLORS.get(cls_name, (255, 255, 255))

        # 绘制检测框（带圆角效果）
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)

        # 绘制标签背景 + 中文文字
        label = f"{cls_name} {conf:.2f}"
        label_w, label_h = get_text_size(label, 16)
        label_h += 4
        cv2.rectangle(
            img,
            (x1, y1 - label_h - 6),
            (x1 + label_w + 12, y1),
            color,
            -1,
        )
        img = put_chinese_text(
            img, label, (x1 + 6, y1 - label_h - 2),
            (255, 255, 255), font_size=16,
        )

    # 半透明覆盖层增强视觉效果
    alpha = 0.1
    img = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)

    # 左上角信息面板
    info_lines = []
    if fps is not None:
        info_lines.append(f"FPS: {fps:.1f}")

    # 按类别统计检测数量
    cls_counts = {}
    for box in boxes:
        cls_id = int(box.cls[0])
        cls_name = names[cls_id] if cls_id < len(names) else f"class_{cls_id}"
        cls_counts[cls_name] = cls_counts.get(cls_name, 0) + 1

    info_lines.append(f"检测目标: {len(boxes)} 个")
    for name, count in cls_counts.items():
        info_lines.append(f"  {name}: {count}")

    # 绘制信息文字（无背景框）
    for i, line in enumerate(info_lines):
        img = put_chinese_text(
            img, line, (15, 25 + i * 25),
            (255, 255, 255), font_size=14,
        )

    return img


def detect_single_image(model, image_path, output_dir, conf, iou):
    """检测单张图片"""
    print(f"\n📷 检测图片: {image_path}")
    start_time = time.time()

    results = model.predict(
        source=image_path,
        conf=conf,
        iou=iou,
        save=False,
        save_txt=False,
        verbose=False,
    )

    elapsed = time.time() - start_time
    result = results[0]

    # 获取原图
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ 无法读取图片: {image_path}")
        return None

    # 绘制检测结果
    if result.boxes is not None and len(result.boxes) > 0:
        img = draw_detection_info(img, result.boxes, result.names)

    # 保存结果
    os.makedirs(output_dir, exist_ok=True)
    stem = Path(image_path).stem
    output_path = os.path.join(output_dir, f"{stem}_result.jpg")
    cv2.imwrite(output_path, img)

    # 打印统计
    n_detections = len(result.boxes) if result.boxes is not None else 0
    print(f"  检测框: {n_detections} 个 | 耗时: {elapsed:.2f}s")
    print(f"  结果保存: {output_path}")

    return {
        "image": image_path,
        "detections": n_detections,
        "time": elapsed,
        "output": output_path,
        "result": result,
    }


def detect_batch(model, source_dir, output_dir, conf, iou):
    """批量检测文件夹内所有图片"""
    # 支持的图片格式
    extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")
    image_files = [
        p for p in Path(source_dir).iterdir()
        if p.suffix.lower() in extensions
    ]

    if not image_files:
        print(f"❌ 目录中没有图片文件: {source_dir}")
        return []

    print(f"\n📁 批量检测: {len(image_files)} 张图片")
    print(f"   来源: {source_dir}")

    # 创建输出目录（按时间戳）
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    batch_output_dir = os.path.join(output_dir, f"batch_{timestamp}")
    os.makedirs(batch_output_dir, exist_ok=True)

    all_results = []
    total_start = time.time()

    for i, img_path in enumerate(image_files, 1):
        print(f"\r  进度: [{i}/{len(image_files)}] {img_path.name}", end="")
        result = detect_single_image(
            model, str(img_path), batch_output_dir, conf, iou
        )
        if result:
            all_results.append(result)

    total_elapsed = time.time() - total_start
    total_detections = sum(r["detections"] for r in all_results if r)

    print(f"\n\n📊 批量检测完成!")
    print(f"   总图片: {len(image_files)}")
    print(f"   检测到目标: {total_detections} 个")
    print(f"   总耗时: {total_elapsed:.2f}s")
    print(f"   平均每张: {total_elapsed/len(image_files):.2f}s")
    print(f"   结果目录: {batch_output_dir}")

    return all_results


def detect_video(model, video_path, output_dir, conf, iou, display=True):
    """检测视频文件"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ 无法打开视频: {video_path}")
        return

    # 获取视频信息
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"\n🎬 检测视频: {Path(video_path).name}")
    print(f"   分辨率: {width}x{height} | 帧率: {fps:.1f} | 总帧数: {total_frames}")

    # 输出视频
    os.makedirs(output_dir, exist_ok=True)
    stem = Path(video_path).stem
    output_path = os.path.join(output_dir, f"{stem}_result.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # 显示窗口名称
    window_name = "YOLOv26 - 焊接缺陷检测"
    if display:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 1280, 720)

    frame_count = 0
    total_detections = 0
    start_time = time.time()
    fps_display = 0
    fps_timer = time.time()

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # 推理
            results = model.predict(
                source=frame,
                conf=conf,
                iou=iou,
                save=False,
                verbose=False,
                imgsz=640,
            )

            result = results[0]
            n_detections = len(result.boxes) if result.boxes is not None else 0
            total_detections += n_detections

            # 计算实时 FPS
            now = time.time()
            if now - fps_timer >= 0.5:
                fps_display = frame_count / (now - start_time)
                fps_timer = now

            # 绘制检测结果
            if result.boxes is not None:
                frame = draw_detection_info(
                    frame, result.boxes, result.names, fps_display
                )
            else:
                # 即使没有检测也显示FPS
                cv2.rectangle(frame, (5, 5), (160, 30), (0, 0, 0), -1)
                cv2.putText(
                    frame,
                    f"FPS: {fps_display:.1f}",
                    (15, 23),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    1,
                )

            # 写入输出视频
            out.write(frame)

            # 显示
            if display:
                cv2.imshow(window_name, frame)
                # 按 q 退出
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("  用户中断检测")
                    break

            # 进度
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                progress = frame_count / total_frames * 100
                eta = elapsed / frame_count * (total_frames - frame_count)
                print(
                    f"\r  进度: {frame_count}/{total_frames} "
                    f"({progress:.1f}%) | "
                    f"检测: {total_detections} | "
                    f"ETA: {eta:.1f}s",
                    end="",
                )

    finally:
        cap.release()
        out.release()
        if display:
            cv2.destroyWindow(window_name)

    elapsed = time.time() - start_time
    print(f"\n\n📊 视频检测完成!")
    print(f"   处理帧数: {frame_count}")
    print(f"   总检测数: {total_detections}")
    print(f"   总耗时: {elapsed:.2f}s")
    print(f"   平均 FPS: {frame_count/elapsed:.1f}")
    print(f"   结果视频: {output_path}")


def detect_webcam(model, output_dir, conf, iou, camera_id=0):
    """使用摄像头实时检测"""
    print(f"\n📷 启动摄像头 #{camera_id} 实时检测...")
    print("   按 'q' 退出 | 按 's' 保存当前帧")

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"❌ 无法打开摄像头 #{camera_id}")
        return

    # 设置更高分辨率（如果支持）
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"   摄像头分辨率: {width}x{height}")

    # 输出目录
    os.makedirs(output_dir, exist_ok=True)
    screenshot_dir = os.path.join(output_dir, "webcam_captures")
    os.makedirs(screenshot_dir, exist_ok=True)

    window_name = "YOLOv26 - 焊接缺陷检测 (摄像头)"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)

    frame_count = 0
    start_time = time.time()
    fps_display = 0
    fps_timer = time.time()
    screenshot_count = 0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("❌ 摄像头读取失败")
                break

            frame_count += 1

            # 推理
            results = model.predict(
                source=frame,
                conf=conf,
                iou=iou,
                save=False,
                verbose=False,
                imgsz=640,
            )

            result = results[0]
            n_detections = len(result.boxes) if result.boxes is not None else 0

            # 计算实时FPS
            now = time.time()
            if now - fps_timer >= 0.5:
                fps_display = frame_count / (now - start_time)
                fps_timer = now

            # 绘制
            if result.boxes is not None:
                frame = draw_detection_info(
                    frame, result.boxes, result.names, fps_display
                )

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                print("  用户退出")
                break
            elif key == ord("s"):
                screenshot_count += 1
                ss_path = os.path.join(
                    screenshot_dir, f"capture_{screenshot_count:04d}.jpg"
                )
                cv2.imwrite(ss_path, frame)
                print(f"  📸 截图保存: {ss_path}")

    finally:
        cap.release()
        cv2.destroyWindow(window_name)

    elapsed = time.time() - start_time
    print(f"\n📊 摄像头检测结束")
    print(f"   处理帧数: {frame_count}")
    print(f"   平均 FPS: {frame_count/elapsed:.1f}" if elapsed > 0 else "")


def detect_image_folder(model, source, output_dir, conf, iou):
    """检测图片或目录（自动识别类型）"""
    source = str(source)

    if os.path.isdir(source):
        return detect_batch(model, source, output_dir, conf, iou)
    else:
        ext = Path(source).suffix.lower()
        video_exts = (".mp4", ".avi", ".mov", ".mkv", ".wmv", ".flv")

        if ext in video_exts:
            return detect_video(model, source, output_dir, conf, iou)
        else:
            result = detect_single_image(model, source, output_dir, conf, iou)
            return [result] if result else []


def export_results(results, output_dir, model):
    """导出检测结果为 JSON 格式"""
    import json

    export_data = []
    for r in results:
        if r is None or r.get("result") is None:
            continue
        result = r["result"]
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                detections.append({
                    "class": result.names[cls_id],
                    "class_id": cls_id,
                    "confidence": round(float(box.conf[0]), 4),
                    "bbox": [round(float(x), 2) for x in box.xyxy[0].tolist()],
                })
        export_data.append({
            "image": r["image"],
            "detections": detections,
            "time_seconds": round(r["time"], 3),
        })

    if export_data:
        json_path = os.path.join(output_dir, "detection_results.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        print(f"\n📄 检测结果已导出: {json_path}")


def main():
    parser = argparse.ArgumentParser(
        description="YOLOv26 焊接缺陷检测",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python detect.py                          # 检测默认 test 目录
  python detect.py --source test.jpg         # 检测单张图片
  python detect.py --source video.mp4        # 检测视频
  python detect.py --source ./images/        # 批量检测文件夹
  python detect.py --webcam                  # 摄像头检测
  python detect.py --source 0                # 摄像头检测 (设备ID=0)
  python detect.py --conf 0.5                # 提高置信度阈值
  python detect.py --model best.pt           # 指定模型
  python detect.py --no-display              # 不显示窗口（服务器模式）
  python detect.py --export-json             # 导出JSON结果
        """,
    )

    # 检测源
    parser.add_argument(
        "--source", "-s",
        type=str,
        default=None,
        help="检测源：图片路径/视频路径/文件夹路径/摄像头ID(0,1...)",
    )
    parser.add_argument(
        "--webcam", "-w",
        action="store_true",
        help="启动摄像头实时检测",
    )

    # 模型参数
    parser.add_argument(
        "--model", "-m",
        type=str,
        default=None,
        help="模型权重路径 (默认自动选择 best.pt)",
    )

    # 检测参数
    parser.add_argument(
        "--conf", "-c",
        type=float,
        default=CONF_THRESHOLD,
        help=f"置信度阈值 (默认: {CONF_THRESHOLD})",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=IOU_THRESHOLD,
        help=f"NMS IoU 阈值 (默认: {IOU_THRESHOLD})",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="输入图像大小 (默认: 640)",
    )
    parser.add_argument(
        "--device", "-d",
        type=str,
        default="0",
        help="设备: '0'(GPU) 或 'cpu' (默认: 0)",
    )

    # 输出控制
    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="结果保存目录",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="不显示检测窗口（后台/服务器模式）",
    )
    parser.add_argument(
        "--export-json",
        action="store_true",
        help="导出检测结果为 JSON 格式",
    )

    # 版本信息
    parser.add_argument(
        "--version", "-v",
        action="store_true",
        help="显示版本信息",
    )

    args = parser.parse_args()

    # ---------- 版本信息 ----------
    if args.version:
        print("YOLOv26 焊接缺陷检测系统")
        print(f"  Ultralytics: {__import__('ultralytics').__version__}")
        print(f"  PyTorch: {__import__('torch').__version__}")
        cuda = __import__('torch').cuda
        print(f"  CUDA: {cuda.is_available()}")
        if cuda.is_available():
            print(f"  GPU: {cuda.get_device_name(0)}")
        return

    # ---------- 加载模型 ----------
    model_path = args.model or find_best_model()
    print(f"\n{'='*50}")
    print(f"  YOLOv26 焊接缺陷检测系统")
    print(f"  Ultralytics: {__import__('ultralytics').__version__}")
    print(f"  PyTorch: {__import__('torch').__version__}")
    print(f"{'='*50}")

    print(f"\n🔧 加载模型中...")
    model = YOLO(model_path)

    # 显示模型信息
    model_info = model.model.named_parameters()
    n_params = sum(p.numel() for _, p in model_info)
    print(f"   模型参数量: {n_params/1e6:.2f}M")

    # 推断类别名称
    if hasattr(model, "names"):
        class_names = model.names
        print(f"   检测类别 ({len(class_names)}): {', '.join(class_names.values())}")

    # ---------- 设置输出目录 ----------
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    output_dir = args.output or str(PROJECT_DIR / f"runs/detect/detect_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    # ---------- 确定检测源 ----------
    source = args.source

    # 如果没指定 source，查找默认测试集
    if source is None and not args.webcam:
        # 尝试找到测试图片
        test_candidates = [
            PROJECT_DIR / "The Welding Defect Dataset - v2"
                       / "The Welding Defect Dataset - v2" / "test" / "images",
            PROJECT_DIR / "data" / "test" / "images",
        ]
        for candidate in test_candidates:
            if candidate.exists():
                source = str(candidate)
                print(f"\n📂 使用默认测试集: {source}")
                break

        if source is None:
            print(
                "\n⚠️  未指定检测源。请使用 --source 指定：\n"
                "   python detect.py --source 图片路径/视频路径/文件夹\n"
                "   python detect.py --webcam     # 摄像头检测"
            )
            return

    # ---------- 执行检测 ----------
    display = not args.no_display

    if args.webcam or (source is not None and source.isdigit()):
        # 摄像头检测
        cam_id = int(source) if source and source.isdigit() else 0
        detect_webcam(model, output_dir, args.conf, args.iou, cam_id)
    elif source is not None:
        # 图片/视频/目录检测
        results = detect_image_folder(model, source, output_dir, args.conf, args.iou)
        # 导出 JSON
        if args.export_json and results:
            export_results(results, output_dir, model)
    else:
        print("请指定检测源！使用 --help 查看帮助。")

    print(f"\n✨ 检测完成！结果保存至: {output_dir}")


if __name__ == "__main__":
    main()
